# GestureMouse

## 环境说明

wsl2 Ubuntu24.04,NVIDIA GeForce RTX 4060 8GB

## 运行说明

下载数据集：

```bash
wget -c \
  https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p/resolve/main/hagrid-sample-30k-384p.zip \
  -O raw_data/hagrid.zip
```

解压数据集：

```bash
unzip raw_data/hagrid.zip -d raw_data/
```

创建conda环境：

```bash
conda create -n gesture python=3.11 -y
conda activate gesture
pip install numpy opencv-python pillow tqdm pyyaml
```

运行预处理脚本：

```bash
python scripts/prepare_dataset.py
```

可视化检查：

```bash
python scripts/visualize_dataset.py
```

安装对应GPU版本的PyTorch与Ultralytics：

```bash
# 安装电脑显卡对应的PyTorch
python -m pip install torch==2.7.1 torchvision==0.22.1 \
  --index-url https://download.pytorch.org/whl/cu126

pip install ultralytics
```

下载 YOLO11n 预训练权重：

```bash
wget -c \
  https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt \
  -O weights/yolo11n.pt
```

开始训练：

```bash
python train.py
```

训练完成后运行评估脚本：

```bash
python evaluate.py
```

保存最终模型：

```bash
cp runs/yolo11n_gesture/weights/best.pt weights/gesture_best.pt
```

安装onnx导出模型：

```bash
pip install onnx onnxruntime onnxslim \
  -i https://pypi.mirrors.ustc.edu.cn/simple
```

导出三种不同分辨率的onnx模型并评估不同分辨率模型的能力：

```bash
python export_mobile.py

python evaluate_mobile.py
```

复制weights/里的所有模型以备用。