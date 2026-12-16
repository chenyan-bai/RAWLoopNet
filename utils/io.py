import os
from typing import Literal, Callable
import functools
import sys
import json
import yaml
import csv
from time import sleep
from PIL import Image
import torch
import numpy as np
import numpy.typing as npt
import scipy.io
import PIL.Image as pil
import rawpy
import tifffile
import exifread

from .path import purify
from .convert import as_numpy_image, as_torch_tensor, as_u8image, quantize, dequantize, is_integer_dtype
from .plot import rawgrid
from ._typing.rawpy import RawPy


def _loader(fn):
    @functools.wraps(fn)
    def wrapper(*path, **kwargs):
        try:
            return fn(*path, **kwargs)
        except Exception as e:
            print(f"Failed to load {purify(*path)}:", e, file=sys.stderr)
            raise e
    return wrapper


def _saver(fn):
    @functools.wraps(fn)
    def wrapper(img, *path, **kwargs):
        try:
            return fn(img, *path, **kwargs)
        except Exception as e:
            print(f"Failed to save {purify(*path)}:", e, file=sys.stderr)
            raise e
    return wrapper


def _debatch(img) -> torch.Tensor:
    img = as_torch_tensor(img)

    if img.ndim == 4 and img.shape[0] == 1:
        img = img[0]
    elif img.ndim == 5 and img.shape[0] == 1 and img.shape[1] == 1:
        img = img[0, 0]

    if img.ndim == 4:
        img = rawgrid([img], padding=0)
    elif img.ndim == 5:
        img = rawgrid(img, padding=0)

    return img


@_loader
def loadimg(*path) -> npt.NDArray[np.uint8 | np.uint16]:
    """ Load an image from a path.
    The return array shape is `H W` for grayscale images and `H W C` for RGB or RGBA images.
    See `PIL.Image.open` for more details. """
    path = purify(*path)
    for i in range(3):
        try:
            with pil.open(path) as im:
                return np.asarray(im)
        except OSError:
            sleep(i + 1)
    with pil.open(path) as im:
        return np.asarray(im)


@_saver
def saveimg(img: npt.ArrayLike, *path, **kwargs):
    """ Save an image to a path.
    See `PIL.Image.save` for more details. """
    path = purify(*path)
    img = _debatch(img)
    img = as_u8image(img)
    img = as_numpy_image(img)
    if img.shape[-1] == 1:
        img = np.repeat(img, 3, axis=-1)
    pil.fromarray(img).save(path, **kwargs)


@_loader
def loadraw(*path) -> RawPy:
    """ Load a raw image from a path.
    See `rawpy.imread` for more details. """
    path = purify(*path)
    return rawpy.imread(path)


@_loader
def loadexif(*path) -> dict[str, str]:
    """ Load EXIF data from a path.
    See `exifread.process_file` for more details. """
    path = purify(*path)
    with open(path, "rb") as f:
        return exifread.process_file(f)

@_loader
def loaddng(directory_path: str) -> npt.NDArray[np.uint16 | np.float32]:
    """ Load a single DNG image from a directory. """
    directory_path = purify(directory_path)  # 清理并拼接路径
    # print(f"Reading DNG image from directory: {directory_path}")

    # 查找目录中的第一个 .dng 文件
    for filename in os.listdir(directory_path):
        if filename.lower().endswith(".dng"):
            file_path = os.path.join(directory_path, filename)
            try:
                with rawpy.imread(file_path) as raw:
                    # 将 DNG 图像解码为 16 位浮点数数组
                    image = raw.raw_image_visible.astype(np.uint16)
                    # print(f"Loaded {filename}")
                    # print(image.shape)
                    return image
            except rawpy._rawpy.LibRawIOError as e:
                print(f"Failed to load {filename}: {e}")
                raise  # 继续抛出异常，供外部处理

    # 若未找到任何 DNG 文件，则抛出错误
    raise FileNotFoundError(f"No DNG file found in directory: {directory_path}")
@_loader
def loadjpg(directory_path: str) -> npt.NDArray[np.uint8]:
    """ Load the JPEG image from the specified directory, assuming only one JPEG file exists. """
    directory_path = purify(directory_path)  # 清理并规范路径
    # print(f"Reading JPEG image from directory: {directory_path}")

    # 获取目录中的所有文件
    files = os.listdir(directory_path)
    # 过滤出所有的 .jpg 和 .jpeg 文件
    jpg_files = [f for f in files if f.lower().endswith((".jpg", ".jpeg"))]

    # 确保只存在一个 JPEG 文件
    if len(jpg_files) != 1:
        raise FileNotFoundError(f"Expected exactly one JPEG file in directory: {directory_path}")

    # 获取唯一的 JPEG 文件路径
    jpg_file_path = os.path.join(directory_path, jpg_files[0])

    try:
        # 读取 JPEG 图像
        with Image.open(jpg_file_path) as img:
            image = np.array(img)  # 将 PIL 图像转换为 numpy 数组
            return image  # 返回图像数据
    except Exception as e:
        print(f"Failed to load {jpg_files[0]}: {e}")
        raise  # 抛出异常供外部处理
def loadtiff(directory_path: str,name) -> npt.NDArray[np.uint16 | np.float32]:
    """ Load the TIFF image from the specified directory, assuming only one TIFF file exists. """
    directory_path = purify(directory_path)  # 清理并规范路径
    # print(f"Reading TIFF image from directory: {directory_path}")

    # 获取目录中的所有文件
    files = os.listdir(directory_path)
    # 过滤出所有的 .tiff 和 .tif 文件
    tiff_files = [f for f in files if f.lower().endswith((".tiff", ".tif"))]

    # 确保只存在一个 TIFF 文件
    if len(tiff_files) != 1:
        raise FileNotFoundError(f"Expected exactly one TIFF file in directory: {directory_path}")

    # 获取唯一的 TIFF 文件路径
    tiff_file_path = os.path.join(directory_path, tiff_files[0])

    try:
        # 读取 TIFF 图像
        image = tifffile.imread(tiff_file_path)
        # print(f"Loaded {tiff_file_path}")
        # print(f"TIF{image.shape}")

        # 检查图像的高度和宽度，如果高度大于宽度，则顺时针旋转90度
        if image.shape[0] > image.shape[1]:
            image = np.rot90(image, -1)  # 顺时针旋转90度
        if name.startswith("D90"):
            image = image[:, 1:-1]  #D90
        if name.startswith("D40"):
            image = image[1:-1, :]  #D40
        return image  # 返回图像数据
    except Exception as e:
        print(f"Failed to load {tiff_files[0]}: {e}")
        raise  # 抛出异常供外部处理
def loadpng(directory_path: str) -> npt.NDArray[np.uint8]:
    """ Load the PNG image from the specified directory, assuming only one PNG file exists. """
    directory_path = purify(directory_path)  # 清理并规范路径
    print(f"Reading PNG image from directory: {directory_path}")

    # 获取目录中的所有文件
    files = os.listdir(directory_path)
    # 过滤出所有的 .png 文件
    png_files = [f for f in files if f.lower().endswith(".png")]

    # 确保只存在一个 PNG 文件
    if len(png_files) != 1:
        raise FileNotFoundError(f"Expected exactly one PNG file in directory: {directory_path}")

    # 获取唯一的 PNG 文件路径
    png_file_path = os.path.join(directory_path, png_files[0])

    try:
        # 读取 PNG 图像
        with Image.open(png_file_path) as img:
            image = np.array(img)
            print(f"Loaded {png_file_path}")
            return image  # 返回图像数据
    except Exception as e:
        print(f"Failed to load {png_files[0]}: {e}")
        raise  # 抛出异常供外部处理
def loadarw(directory_path: str) -> npt.NDArray[np.uint16 | np.float32]:
    """ Load a single ARW image from a directory. """
    directory_path = purify(directory_path)  # 清理并拼接路径
    # print(f"Reading ARW image from directory: {directory_path}")

    # 查找目录中的第一个 .ARW 文件
    for filename in os.listdir(directory_path):
        if filename.lower().endswith(".arw"):  # 支持 .arw 文件
            file_path = os.path.join(directory_path, filename)
            try:
                with rawpy.imread(file_path) as raw:
                    # 将 ARW 图像解码为 16 位数组
                    image = raw.raw_image_visible.astype(np.uint16)
                    # print(f"Loaded {filename}")
                    print(f"ARW{image.shape}")
                    return image
            except rawpy._rawpy.LibRawIOError as e:
                print(f"Failed to load {filename}: {e}")
                raise  # 继续抛出异常，供外部处理

    # 若未找到任何 ARW 文件，则抛出错误
    raise FileNotFoundError(f"No ARW file found in directory: {directory_path}")
def loadcr2(directory_path: str) -> npt.NDArray[np.uint16| np.float32]:
    """
    Load a single CR2 image from a directory.
    """
    directory_path = os.path.abspath(directory_path)  # 获取绝对路径

    # 遍历目录中的文件，寻找第一个CR2文件
    for filename in os.listdir(directory_path):
        if filename.lower().endswith(".cr2"):  # 判断是否为CR2文件
            file_path = os.path.join(directory_path, filename)
            try:
                with rawpy.imread(file_path) as raw:
                    # 将CR2图像解码为16位数组
                    image = raw.raw_image_visible.astype(np.uint16)
                    # 根据相机型号进行裁剪

                    image = image[6:-6, 6:-6]  # 示例裁剪逻辑
                    # 可以根据具体相机模型添加更多裁剪逻辑
                    return image
            except rawpy.LibRawIOError as e:
                print(f"Failed to load CR2 {filename}: {e}")
                raise  # 继续抛出异常，供外部处理

    # 如果没有找到任何CR2文件，抛出错误
    raise FileNotFoundError(f"No CR2 file found in directory: {directory_path}")
@_loader
def loadnef(directory_path: str,name) -> npt.NDArray[np.uint16 | np.float32]:
    """ Load a single NEF image from a directory. """
    directory_path = purify(directory_path)  # 清理并拼接路径
    # print(f"Reading NEF image from directory: {directory_path}")

    # 查找目录中的第一个 .NEF 文件
    for filename in os.listdir(directory_path):
        if filename.lower().endswith(".nef"):
            file_path = os.path.join(directory_path, filename)
            try:
                with rawpy.imread(file_path) as raw:
                    # 将 NEF 图像解码为 16 位浮点数数组
                    image = raw.raw_image_visible.astype(np.uint16)
                    # print(f"Loaded {filename}")
                    # print(f"NEF{image.shape}")   32太大了
                    # print(name)
                    if name=="NIKON CORPORATION/NIKON D90":
                        # print("加载D90")
                        image = image[10:-10, 12:-54]   # D90
                    if name=="NIKON CORPORATION/NIKON D40":
                        # print("加载D40")
                        image = image[8:-8, 16:-16]  # D40
                    if name=="NIKON CORPORATION/NIKON D7000":
                        # print("加载D7000")
                        image = image[8:-8, 10:-54]  # D7000
                    return image
            except rawpy._rawpy.LibRawIOError as e:
                print(f"Failed to load {filename}: {e}")
                raise  # 继续抛出异常，供外部处理

    # 若未找到任何 NEF 文件，则抛出错误
    raise FileNotFoundError(f"No NEF file found in directory: {directory_path}")
@_saver
def savetiff(img: npt.ArrayLike, *path, u16: bool = False, **kwargs):
    """ Save a TIFF image to a path.
    See `tifffile.imsave` for more details. """
    path = purify(*path)
    img = _debatch(img)

    if u16 and img.dtype not in [np.uint16, np.int16]:
        if is_integer_dtype(img.dtype):  # type: ignore
            img = dequantize(img, augmentation=False)
        img = as_numpy_image(img)
        img = quantize(img, out_dtype=np.uint16)

    tifffile.imwrite(path, img, **kwargs)


@_loader
def loadnpy(*path, mode: Literal["r+", "r", "w+", "c"] | None = "r") -> np.ndarray:
    """ Load a numpy array from a path.
    See `np.load` for more details. """
    path = purify(*path)
    return np.load(path, mmap_mode=mode)


@_saver
def savenpy(matrix: npt.ArrayLike, *path):
    """ Save a numpy array to a path.
    See `np.save` for more details. """
    path = purify(*path)
    np.save(path, matrix)


@_saver
def savenpz(matrices: dict[str, npt.ArrayLike], *path, compress: bool = True):
    """ Save a numpy array to a path.
    See `np.savez` for more details. """
    path = purify(*path)
    (np.savez_compressed if compress else np.savez)(path, **matrices)


@_loader
def loadnptxt(*path, dtype: npt.DTypeLike = float, delimiter=" ", comments="#") -> np.ndarray:
    """ Load a numpy array from a text file.
    See `np.loadtxt` for more details. """
    path = purify(*path)
    return np.loadtxt(path, dtype=dtype, delimiter=delimiter, comments=comments)


@_saver
def savenptxt(matrix: npt.ArrayLike, *path, fmt="%.18e", delimiter=" ", newline="\n", header="", footer="", comments="#"):
    """ Save a numpy array to a text file.
    See `np.savetxt` for more details. """
    path = purify(*path)
    np.savetxt(path, matrix, fmt=fmt, delimiter=delimiter, newline=newline,
               header=header, footer=footer, comments=comments)


@_loader
def loadmat(*path) -> dict[str, npt.NDArray]:
    """ Load a MATLAB array from a path.
    See `scipy.io.loadmat` for more details. """
    path = purify(*path)
    return scipy.io.loadmat(path)


@_saver
def savemat(matrices: npt.ArrayLike, *path):
    """ Save a MATLAB array to a path.
    See `scipy.io.savemat` for more details. """
    path = purify(*path)
    scipy.io.savemat(path, matrices)


@_loader
def loadpt(*path, map_location=None) -> dict:
    """ Load a PyTorch tensor from a path.
    See `torch.load` for more details. """
    path = purify(*path)
    return torch.load(path, map_location=map_location)


@_saver
def savept(tensor: torch.Tensor | dict, *path):
    """ Save a PyTorch tensor to a path.
    See `torch.save` for more details. """
    path = purify(*path)
    torch.save(tensor, path)


@_loader
def loadjson(*path):
    """ Load a JSON object from a path.
    See `json.load` for more details. """
    path = purify(*path)
    with open(path, "r") as f:
        return json.load(f)


@_saver
def savejson(obj, *path):
    """ Save a JSON object to a path.
    See `json.dump` for more details. """
    path = purify(*path)
    with open(path, "w") as f:
        json.dump(obj, f)


@_loader
def loadyaml(*path):
    """ Load a YAML object from a path.
    See `yaml.safe_load` for more details. """
    path = purify(*path)
    with open(path, "r") as f:
        return yaml.safe_load(f)


@_saver
def saveyaml(obj, *path):
    """ Save a YAML object to a path.
    See `yaml.dump` for more details. """
    path = purify(*path)
    with open(path, "w") as f:
        yaml.dump(obj, f)


class csvreader:
    """ Reader to load a CSV file from a path.
        See `csv.reader` for more details. """

    def __init__(self, *path, delimiter=","):
        self.path = purify(*path)
        self.delimiter = delimiter

    def __enter__(self):
        self.f = open(self.path, "r", newline="")
        self.r = csv.reader(self.f, delimiter=self.delimiter, quotechar='"', escapechar="\\")
        return self.r

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.f.close()


class csvwriter:
    """ Writer to save a CSV file to a path.
        See `csv.writer` for more details. """

    def __init__(self, *path, delimiter=","):
        self.path = purify(*path)
        self.delimiter = delimiter

    def __enter__(self):
        self.f = open(self.path, "w", newline="")
        self.w = csv.writer(self.f, delimiter=self.delimiter, quotechar='"', escapechar="\\")
        return self.w

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.f.close()
