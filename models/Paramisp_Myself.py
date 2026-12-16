from typing import Callable
import argparse
from pathlib import Path
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
import torch.optim
from torchvision.utils import make_grid
import kornia.color
import kornia.filters
import kornia.losses
from kornia.geometry.transform import rescale
import matplotlib.pyplot as plt

import sys

sys.path.append('./')
import json
import utils.metrics
import utils.io
import utils.misc
import data.utils
import data.modules
import layers.bayer
import layers.color
import layers.misc
import layers.nn.v2
import models.utils.arg as arg
import models.utils.cli as cli
from models.algorithm import AlgorithmOnlyModel
import torchvision.models as models
import numpy as np
class CommonArgs(
    arg.ProcessArgs,
    arg.RunsPath,
    arg.BayerPattern,
    arg.NumWorkers,
    arg.Profiler,
    arg.Mode,
):
    inverse: bool

    @classmethod
    def add_to(cls, parser: argparse.ArgumentParser):
        arg.RunsPath.add_to(parser)
        parser.add_argument("--inverse", action="store_true", help="Inverse the tone curve")
        arg.BayerPattern.add_to(parser)
        arg.NumWorkers.add_to(parser)
        arg.Profiler.add_to(parser)


class TrainArgs(
    CommonArgs,
    arg.CameraModels,
    arg.CropSize,
    arg.NumSamples,
    arg.BatchSize,
    arg.DDPMode,
    arg.Seed,
    arg.MaxEpochs,
    arg.AdamConfig,
    arg.StepLRConfig,
    arg.ResumePath,
    arg.PretrainedPath,
    arg.PreviousStageWeightPath,
    arg.SaveConfig,
):
    @classmethod
    def add_to(cls, parser: argparse.ArgumentParser):
        arg.CameraModels.add_to(parser)
        arg.CropSize.add_to(parser, 448)
        arg.NumSamples.add_to(parser)
        arg.BatchSize.add_to(parser, 2)
        arg.DDPMode.add_to(parser)
        arg.Seed.add_to(parser)
        arg.MaxEpochs.add_to(parser)
        arg.AdamConfig.add_to(parser, lr=2e-4)
        arg.StepLRConfig.add_to(parser, gamma=0.8, step=10)
        arg.ResumePath.add_to(parser)
        arg.PretrainedPath.add_to(parser)
        arg.PreviousStageWeightPath.add_to(parser)
        arg.SaveConfig.add_to(parser)


class TestArgs(
    CommonArgs,
    arg.CameraModels,
    arg.CheckpointPaths,
    arg.BatchSize,
):
    @classmethod
    def add_to(cls, parser: argparse.ArgumentParser):
        arg.CameraModels.add_to(parser)
        arg.CheckpointPaths.add_to(parser)
        arg.BatchSize.add_to(parser, 0)


class PredictArgs(
    CommonArgs,
    arg.CameraModel,
    arg.CheckpointPaths,
):
    index_file: str

    @classmethod
    def add_to(cls, parser: argparse.ArgumentParser):
        arg.CameraModel.add_to(parser)
        arg.CheckpointPaths.add_to(parser)



class OpticalParameterPredictor1(nn.Module):
    def __init__(self, num_params=4, feature_dim=4):
        super(OpticalParameterPredictor1, self).__init__()
        # 使用预训练的ResNet50作为特征提取器
        self.feature_extractor = models.resnet50(pretrained=True)

        # 冻结特征提取器的权重
        for param in self.feature_extractor.parameters():
            param.requires_grad = False

        # 替换ResNet50的最后一层
        num_ftrs = self.feature_extractor.fc.in_features
        self.feature_extractor.fc = nn.Identity()
        #num_ftrs=2047
        # 回归模块
        self.regressor = nn.Sequential(
            nn.Linear(num_ftrs + feature_dim, 128),  # 添加额外的特征维度
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, 4)
        )

    def forward(self, x, features):
        #print(x.shape)
        img_features = self.feature_extractor(x)
       # print(img_features.shape)
      #  print(features.shape)
        combined_features = torch.cat((img_features, features), dim=1)
       # print(combined_features.shape)
        params = self.regressor(combined_features)
        return params



class OpticalParameterPredictor(nn.Module):
    def __init__(self, num_params=4, feature_dim=4):
        super(OpticalParameterPredictor, self).__init__()
        # 使用预训练的ResNet50作为特征提取器
        self.feature_extractor = models.resnet50(pretrained=True)

        # 冻结特征提取器的权重
        for param in self.feature_extractor.parameters():
            param.requires_grad = False

        # 替换ResNet50的最后一层
        num_ftrs = self.feature_extractor.fc.in_features
        self.feature_extractor.fc = nn.Identity()
        #num_ftrs=2047
        # 回归模块
        self.regressor = nn.Sequential(
            nn.Linear(num_ftrs + feature_dim, 128),  # 添加额外的特征维度
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, 4)
        )

    def forward(self, x, features):
        #print(x.shape)
        img_features = self.feature_extractor(x)
       # print(img_features.shape)
      #  print(features.shape)
        combined_features = torch.cat((img_features, features), dim=1)
       # print(combined_features.shape)
        params = self.regressor(combined_features)
        return params



def extract_features(image: torch.Tensor):
    """
    提取图像的亮度、对比度和边缘信息。
    输入: image (C, H, W) - 归一化的图像张量
    输出: features (torch.Tensor) - 提取的特征向量
    """
    #image = image.cpu().permute(1, 2, 0).numpy()  # 转换为 (H, W, C)
    image = image.cpu().detach().permute(1, 2, 0).numpy()
    # 亮度特征
    brightness = np.mean(image)

    # 对比度特征
    contrast = np.std(image)

    # 边缘特征（使用Sobel算子）
    gray_image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    sobel_x = cv2.Sobel(gray_image, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray_image, cv2.CV_64F, 0, 1, ksize=3)
    edge_strength = np.mean(np.sqrt(sobel_x ** 2 + sobel_y ** 2))

    #饱和度
    hsv_image=cv2.cvtColor(image,cv2.COLOR_RGB2HSV)
    saturation=np.mean(hsv_image[:,:,1])
    # 返回特征向量
    features = torch.tensor([brightness, contrast, edge_strength,saturation], dtype=torch.float32)
    return features

def parse_args():
    parser = arg.Parser(description=ParamISP.__doc__,
                        namespaces=[CommonArgs, TrainArgs, TestArgs, PredictArgs])
    CommonArgs.add_to(parser)
    subparsers = arg.Mode.add_subparsers(parser)
    TrainArgs.add_to(subparsers.add_parser("train"))
    TestArgs.add_to(subparsers.add_parser("test"))
    PredictArgs.add_to(subparsers.add_parser("predict"))
    return parser.parse_args()


def main():
    cli.init_env()
    args = CommonArgs(parse_args())

    model = ParamISP(args)

    if args.mode == "train":
        args = TrainArgs(args)

        datamodule = data.modules.CameraTrainingData(
            camera_models=args.camera_models, num_samples=args.num_samples,
            crop_size=args.crop_size, bayer_pattern=args.bayer_pattern, use_extra=True,
            batch_size=args.batch_size, num_workers=args.num_workers, ddp_mode=args.ddp)

        cli.train(args, model, datamodule)

    elif args.mode == "test":
        args = TestArgs(args)

        def get_datamodule(camera_model):
            return data.modules.CameraTestingData(
                camera_model, crop_type="5", bayer_pattern=args.bayer_pattern, use_extra=True,
                crop_size=1024, batch_size=5, num_workers=args.num_workers)

        cli.test(args, model, get_datamodule)

    elif args.mode == "predict":
        args = PredictArgs(args)

        index_list = [0, 1, 2, 3, 4]  # index list

        datamodule = data.modules.CameraTestingData(
            args.camera_model, crop_type="full", bayer_pattern=args.bayer_pattern, use_extra=True,
            select_index=index_list, num_workers=args.num_workers)

        cli.predict(args, model, datamodule)

    else:
        raise ValueError(f"Unknown mode: {args.mode}")


class ParamISP(AlgorithmOnlyModel):

    def set_attributes(self):
        super().set_attributes()
        args = CommonArgs(self.args)
        self.automatic_optimization = False

        self.ms_ssim_loss = kornia.losses.MS_SSIMLoss()  # do not use

        self.optics_dropout_probability = 0.2

        self.id_channels = 16  # camera id variant
        self.feat_channels = (3 * (1 + 2 + 4 + 8 + 16) + 3)  # pixel, gradient, soft histogram, over-exposed mask

        self.main_channels = 64
        self.hyper_channels = 64

        self.tonenet = layers.nn.v2.GlobalNet(self.feat_channels, self.main_channels)
        self.localnet = layers.nn.v2.LocalNet(self.feat_channels, self.main_channels, num_block=2, num_scale=2)

        self.embed_id = layers.nn.v2.Linear(self.id_channels, self.hyper_channels)  # place holder; do not use
        self.embed_color = layers.nn.v2.Linear(24, self.hyper_channels)  # white balance, color matrix
        self.embed_focallen = layers.nn.v2.Linear(14, self.hyper_channels)  # focal length
        self.embed_aperture = layers.nn.v2.Linear(14, self.hyper_channels)  # f-number
        self.embed_expstime = layers.nn.v2.Linear(14, self.hyper_channels)  # exposure time
        self.embed_senstvty = layers.nn.v2.Linear(14, self.hyper_channels)  # sensitivity

        self.embednet = nn.Sequential(
            nn.ELU(inplace=True), layers.nn.v2.Linear(self.hyper_channels, self.hyper_channels),
            nn.ELU(inplace=True), layers.nn.v2.Linear(self.hyper_channels, self.hyper_channels),
            nn.ELU(inplace=True), layers.nn.v2.Linear(self.hyper_channels,
                                                      self.hyper_channels,
                                                      init_weights=lambda x: init.xavier_normal_(x, 0.1)),
        )

        self.hypertonenet = layers.nn.v2.HyperGlobalNet(self.tonenet, self.hyper_channels)
        self.hyperlocalnet = layers.nn.v2.SynHyperLocalNet(self.localnet, self.hyper_channels)
        self.optical_param_net=OpticalParameterPredictor(3, 4)
    def configure_optimizers(self):
        args = TrainArgs(self.args)

        optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, self.parameters()),
                                      lr=args.lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, args.lr_step, args.lr_gamma)
        return [optimizer], [scheduler]

    def get_embedding1(self, batch: data.utils.ImageDataBatch, training_mode: bool = False):
        args = CommonArgs(self.args)

        embed: torch.Tensor
        embed = 0 * self.embed_id(data.utils.embed_camera_id(data.utils.get_camera_id_batch(batch), self.id_channels))

        embed = embed + self.embed_color(
            torch.cat([data.utils.embed_white_balance(batch["white_balance"]),
                       data.utils.embed_color_matrix(batch["color_matrix"])], dim=-1))

        optics_mask = torch.ones(4, device=embed.device)
        optics_mask = torch.bernoulli(optics_mask * (1 - self.optics_dropout_probability))
        # 提取图像特征
        if args.inverse:  # inverse
            rgb_images = batch["rgb"]
        else:  # forward
            x = batch["raw"]
            # x = self.demosaic(x, batch["bayer_pattern"])
            x = layers.bayer.apply_white_balance(x, batch["bayer_pattern"], batch["white_balance"], mosaic_flag=False)
            x = x.clip(0, 1)
            rgb_images = layers.color.apply_color_matrix(x, batch["color_matrix"])

            # 确保rgb_images的像素值在[0, 1]范围内
            rgb_images = rgb_images.clip(0, 1)

        # rgb_images = batch["rgb"]  # 假设 "rgb" 是输入图像的键
        batch_size = rgb_images.size(0)
        features_list = [extract_features(rgb_images[i]) for i in range(batch_size)]
        features = torch.stack(features_list).to(rgb_images.device)
        # 使用CNN学习光学参数
        # optical_params_pred = self.optical_param_net(batch["rgb"], features)  # 假设"images"是输入图像的键
        # 使用CNN学习光学参数
        optical_params_pred = self.optical_param_net(rgb_images)

        # 设置默认参数值
        default_values = torch.tensor([38.0/200.0, 10.0/32.0, 1 / 6000.0, 6400.0/8000.0],
                                      device=optical_params_pred.device)  # [focal_length, f_number, exposure_time, ISO]

        # 检查是否有NaN值，并替换为默认值
        mask = torch.isnan(optical_params_pred)
        optical_params_pred = torch.where(mask, default_values.unsqueeze(0).expand_as(optical_params_pred),
                                          optical_params_pred)

        # 检查是否有负数，并替换为0.01
        negative_mask = optical_params_pred < 0
        optical_params_pred = torch.where(negative_mask, torch.tensor(0.01, device=optical_params_pred.device),optical_params_pred)

        # 打印输入的focallen大小
        # print(f"输入的focallen大小为{optical_params_pred}")

        embed = embed + self.embed_focallen(data.utils.embed_focal_length1(optical_params_pred[:, 0]))
        embed = embed + self.embed_aperture(data.utils.embed_aperture1(optical_params_pred[:, 1]))
        embed = embed + self.embed_expstime(data.utils.embed_exposure_time1(optical_params_pred[:, 2]))
        embed = embed + self.embed_senstvty(data.utils.embed_sensitivity1(optical_params_pred[:, 3]))

        embed = self.embednet(embed)
        # print(f"embed的值为{embed}")
        return embed, optical_params_pred
    def get_embedding(self, batch: data.utils.ImageDataBatch, training_mode: bool = False):
        args = CommonArgs(self.args)

        embed: torch.Tensor
        embed = 0 * self.embed_id(data.utils.embed_camera_id(data.utils.get_camera_id_batch(batch), self.id_channels))

        embed = embed + self.embed_color(
            torch.cat([data.utils.embed_white_balance(batch["white_balance"]),
                       data.utils.embed_color_matrix(batch["color_matrix"])], dim=-1))

        optics_mask = torch.ones(4, device=embed.device)
        optics_mask = torch.bernoulli(optics_mask * (1 - self.optics_dropout_probability))
        # 提取图像特征
        if args.inverse:  # inverse
            rgb_images = batch["rgb"]
        else:  # forward
            x = batch["raw"]
            x = self.demosaic(x, batch["bayer_pattern"])
            x = layers.bayer.apply_white_balance(x, batch["bayer_pattern"], batch["white_balance"], mosaic_flag=False)
            x = x.clip(0, 1)
            rgb_images = layers.color.apply_color_matrix(x, batch["color_matrix"])
        #rgb_images = batch["rgb"]  # 假设 "rgb" 是输入图像的键
        batch_size = rgb_images.size(0)
        features_list = [extract_features(rgb_images[i]) for i in range(batch_size)]
        features = torch.stack(features_list).to(rgb_images.device)
        # 使用CNN学习光学参数
        #optical_params_pred = self.optical_param_net(batch["rgb"])  # 假设"images"是输入图像的键
        # 使用CNN学习光学参数
        optical_params_pred = self.optical_param_net(rgb_images, features)
        #print(optical_params_pred.shape)
        # 将预测的光学参数与真实参数一起输入网络
        # print(f"输入的focallen大小为{optical_params_pred[:, 0]}")
        embed = embed + self.embed_focallen(data.utils.embed_focal_length1(optical_params_pred[:, 0]))
        embed = embed + self.embed_aperture(data.utils.embed_aperture1(optical_params_pred[:, 1]))
        embed = embed + self.embed_expstime(data.utils.embed_exposure_time1(optical_params_pred[:, 2]))
        embed = embed + self.embed_senstvty(data.utils.embed_sensitivity1(optical_params_pred[:, 3]))

        embed = self.embednet(embed)
        # print(f"embed的值为{embed}")
        return embed, optical_params_pred
    def get_common_features(self, x: torch.Tensor, batch: data.utils.ImageDataBatch):
        args = CommonArgs(self.args)

        common_features = layers.nn.v2.over_exposed_mask(x)

        return common_features

    def get_input_features(self, x: torch.Tensor, z: torch.Tensor):
        args = CommonArgs(self.args)

        return torch.cat([x, layers.nn.v2.content_features(
            x, use_gradient=True, histogram_bins=[4, 8, 16]), z], dim=-3)

    def normalize_optical_params(self,params):
        # 定义参考值
        reference_values = torch.tensor([200.0, 32.0, 30.0, 8000.0]).to(params.device)

        # 将参数除以参考值
        normalized_params = params / reference_values

        return normalized_params

    def forward(self, batch: data.utils.ImageDataBatch, training_mode: bool = False, extra: bool = False):
        args = TrainArgs(self.args)

        embed, optical_params_pred = self.get_embedding(batch, training_mode)

        if args.inverse:  # inverse
            x: torch.Tensor = batch["rgb"]
            if training_mode:
                x = x + torch.randn_like(x) * 0.4 / 255.  # add dequantization noise

            common_features = self.get_common_features(x, batch)

            z = self.get_input_features(x, common_features)
            x = self.hypertonenet(x, z, embed)

            z = self.get_input_features(x, common_features)
            x = self.hyperlocalnet(x, z, embed)

            x = layers.color.apply_color_matrix(x, batch["color_matrix"].inverse())
            x = layers.bayer.apply_white_balance(x, batch["bayer_pattern"], 1 / batch["white_balance"],mosaic_flag=False)
            x = layers.bayer.mosaic(x, batch["bayer_pattern"])
            x = x.clip(0, 1)  # 0~1, float
        else:  # forward
            x = batch["raw"]

            if training_mode:  # add dequantization noise
                # print(x.shape)
                # print(batch["quantized_level"])
                x = x + torch.randn_like(x) * 0.4 / batch["quantized_level"][:, :3].unsqueeze(-1).unsqueeze(-1)
                x = layers.bayer.gather(x, batch["bayer_pattern"])

            x = self.demosaic(x, batch["bayer_pattern"])
            x = layers.bayer.apply_white_balance(x, batch["bayer_pattern"], batch["white_balance"], mosaic_flag=False)
            x = x.clip(0, 1)
            x = layers.color.apply_color_matrix(x, batch["color_matrix"])

            common_features = self.get_common_features(x, batch)

            z = self.get_input_features(x, common_features)
            x = self.hyperlocalnet(x, z, embed)

            z = self.get_input_features(x, common_features)
            x = self.hypertonenet(x, z, embed)
            x = x.clip(0, 1)  # 0~1, float
        if training_mode:
            #print("output_loss")
            # 返回不仅返回输出图像还要返回学习到的参数，计算loss需要与输出的参数计算loss
            # 获取光学参数的真实值
            device = optical_params_pred.device
            #print("Type:",type(batch["focal_length"]))
            true_optical_params = torch.stack(
                [batch["focal_length"], batch["f_number"], batch["exposure_time"], batch["iso_sensitivity"]],dim=1
                ).to(device)
            normalized_optical_params = self.normalize_optical_params(true_optical_params)
            # print(f"optical_params_pred={optical_params_pred}, malized_optical_params={normalized_optical_params}")
            # 计算预测光学参数和真实光学参数之间的损失
            optical_params_loss = F.mse_loss(optical_params_pred, normalized_optical_params)

            y = batch["raw" if args.inverse else "rgb"]
            xy_loss = F.l1_loss(self.crop(x), self.crop(y))
            # 总损失可以是这两个损失的加权和

            loss = xy_loss + optical_params_loss * 0.1  # 假设光学参数损失的权重为0.1
            # print(f"optical_params_loss={optical_params_loss}，xy_loss={xy_loss},loss={loss}")
            return x, loss
        else:
            return x,optical_params_pred

    def training_step(self, batch: data.utils.ImageDataBatch, batch_idx: int):
        args = TrainArgs(self.args)

        x, loss = self(batch, training_mode=True)

        optimizer = self.optimizers()
        optimizer.zero_grad()

        if self.current_epoch > 10:
            torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
        self.manual_backward(loss)

        optimizer.step()

        self.log_on_training({"loss": loss}, batch_size=batch["raw"].size(0))

        return loss

    def validation_step(self, batch: data.utils.ImageDataBatch, batch_idx: int):
        args = TrainArgs(self.args)

        x = self(batch)
        #print("x:",type(x))
        #print("x length",len(x))
        #for i,item in enumerate(x):
         #   print(f"x{i}shape",item.shape)
        x, optical_params = x

        y = batch["raw" if args.inverse else "rgb"]
        #print(f"x={x.shape}")
        metrics = self.compute_metrics(x, y)

        self.log_on_validation(metrics, batch_size=batch["raw"].size(0))
        if batch_idx == 0:
            self.log_images_on_validation({"val/raw": batch["raw"]}, batch, raw=True)
            self.log_images_on_validation({"val/rgb": batch["rgb"]}, batch, raw=False)
            self.log_images_on_validation({"val/est": x}, batch, raw=args.inverse)

        return metrics

    def test_step(self, batch: data.utils.ImageDataBatch, batch_idx: int):
        args = TestArgs(self.args)

        y = batch["raw" if args.inverse else "rgb"]
        x = self(batch).clip(0, 1)

        metrics = self.compute_metrics(x, y)

        self.log_on_test(metrics, batch, batch_idx)

        return metrics




    def predict_step(self, batch: data.utils.ImageDataBatch, batch_idx: int):
        args = PredictArgs(self.args)

        h, w = batch["raw"].shape[-2:]
        max_h = 2400
        max_w = 3600

        if h > max_h:
            cut_h = (((h - max_h) // 2) // 2) * 2
            batch["raw"] = batch["raw"][..., cut_h:cut_h + max_h, :]
            batch["rgb"] = batch["rgb"][..., cut_h:cut_h + max_h, :]

        if w > max_w:
            cut_w = (((w - max_w) // 2) // 2) * 2
            batch["raw"] = batch["raw"][..., :, cut_w:cut_w + max_w]
            batch["rgb"] = batch["rgb"][..., :, cut_w:cut_w + max_w]

        # Ensure dimensions are divisible by 4 for inference
        h, w = batch["raw"].shape[-2:]
        batch["raw"] = batch["raw"][..., :(h // 4) * 4, :(w // 4) * 4]
        batch["rgb"] = batch["rgb"][..., :(h // 4) * 4, :(w // 4) * 4]

        inst_id = batch["inst_id"][0]
        index = batch["index"][0].item()

        if "weights" in args.ckpt_names[0]:  # using official weights
            out_path = Path(self.args.runs_root, self.args.runs_name, self.args.mode, "official_weights",
                            args.camera_model, str(index).zfill(3))
        else:
            out_path = Path(self.args.runs_root, self.args.runs_name, self.args.mode, args.ckpt_names[0],
                            args.camera_model, str(index).zfill(3))
        out_path.mkdir(parents=True, exist_ok=True)
        out_path = out_path.as_posix()

        # Get the prediction
        x, optical_params_pred = self(batch, training_mode=False)  # Ensure training_mode is False
        x = x.clip(0, 1)

        # Save images
        if args.inverse:
            utils.io.savetiff(batch["raw"], out_path, f"{index}-{inst_id}-raw_gt.tiff", u16=True)
            utils.io.savetiff(x, out_path, f"{index}-{inst_id}-raw_est.tiff", u16=True)
        else:
            utils.io.saveimg(batch["rgb"], out_path, f"{index}-{inst_id}-rgb_gt.png")
            utils.io.saveimg(x, out_path, f"{index}-{inst_id}-rgb_est.png")

        # Save predicted metadata (optical parameters)
        metadata_path = Path(out_path, f"{index}-{inst_id}-metadata.json")
        metadata = {
            "focal_length": optical_params_pred[0].item(),
            "f_number": optical_params_pred[1].item(),
            "exposure_time": optical_params_pred[2].item(),
            "iso_sensitivity": optical_params_pred[3].item()
        }
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=4)

        print(f"Saved metadata to {metadata_path}")

if __name__ == "__main__":
    main()

# python models/paramisp.py -o demo --inverse predict --ckpt weights/weights/fine_tuning/inverse/D7000.ckpt --camera D7000
    # python models/paramisp.py -o demo --inverse predict --ckpt weights/weights/fine_tuning/inverse/D7000 --camera D7000
    # python models/paramisp.py -o demo --inverse test --ckpt weights/fine_tuning/inverse/D7000 --camera D7000
    #-o Mosaic --inverse predict --ckpt D90.ckpt --camera D90
    # -o D90 --inverse train --camera D90
# -o D40_MY --inverse train --camera D40
#     -o D90 --inverse predict --ckpt D90 --camera D90
#     -o D40 --inverse test --ckpt best-48.1720-047 --camera D40
#     D90的CFA有问题
# -o D90 --inverse test --ckpt best_rgb-45.0716-261 --camera D90
# -o ALL --inverse train
# -o ALL --inverse train --camera D7000
#微调
# -o ALL --inverse train --camera D7000 --pretrained best-37.6044-214.ckpt
# 继续训练
# -o ALL --inverse train --camera D7000 --resume best-36.3923-074
# best-48.1720-047
# 自己的总体训练
# -o ALL2_Myself --inverse train
#使用官方的训练模型测试
# -o D7000 --inverse test --ckpt D7000_GF --camera D7000
# -o D90 --inverse test --ckpt D90_GF --camera D90
# -o D40 --inverse test --ckpt D40_GF --camera D40
# -o S7 --inverse test --ckpt S7_GF --camera S7

# 推理 内存不足那就裁减为1024

# python models/paramisp.py -o demo --inverse predict --ckpt /home/xiamu/下载/ParamISP-main（RAISE）（复件）/ParamISP/runs/D7000/checkpoints/best_rgb-31.9766-232.ckpt --camera D7000







