# RAWLoopNet

Code of RAWLoopNet

## 使用方法


### 训练环境设置

* Ubuntu 20.04
* Python 3.10
* PyTorch 1.12.1

      pip install -r requirements.txt

### 数据准备
#### 1.训练过程中需要指明是哪款相机，例如添加--camera D7000
#### 2.训练读取数据使用list方式，需要修改可以修改在data文件中datalist中的对应的txt文件
#### 3.在..\ParamISP\data\modules.py中设置读取数据的根目录
### 模型训练
预训练模型可以在百度网盘下载，具体链接：

-o demo表示训练玩会有一个demo文件，这个文件包含训练的ckpt，训练图像，训练过程（需要jupyter打开）等相关训练记录

#### 1. 正向和逆向ISP分开训练指令

        python models/paramisp.py -o demo --inverse train --camera D7000


#### 2. 正向和逆向ISP一起训练方式

       python models/Paramisp_Myself.py -o demo train --camera D7000 

       可以添加分开训练后的模型：
       --pisp-inv weights/fine_tuning/inverse/D7000.ckpt --pisp-fwd weights/fine_tuning/forward/D7000.ckpt



### 测试 
 
        python models/paramisp.py -o demo --inverse test --ckpt weights/fine_tuning/inverse/D7000.ckpt --camera D7000

### 推理
 
        python models/paramisp.py -o demo --inverse predict --ckpt weights/fine_tuning/inverse/D7000.ckpt --camera D7000


