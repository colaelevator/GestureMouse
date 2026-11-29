from ultralytics import YOLO
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def main():
    # 加载 COCO 预训练模型
    model = YOLO(str(ROOT / "weights/yolo11n.pt"))

    # 在手势数据集上进行迁移学习
    model.train(
        data=str(ROOT / "dataset/data.yaml"),
        epochs=50,
        imgsz=640,
        batch=16,
        device=0,
        workers=4,
        optimizer="AdamW",
        lr0=0.001,
        cos_lr=True,
        amp=True,
        patience=15,
        seed=42,
        deterministic=True,
        pretrained=True,
        plots=True,
        project=str(ROOT / "runs"),
        name="yolo11n_gesture"
    )

if __name__ == "__main__":
    main()