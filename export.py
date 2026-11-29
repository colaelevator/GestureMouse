from ultralytics import YOLO
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def main():
    model = YOLO(
        str(ROOT / "runs/yolo11n_gesture/weights/best.pt")
    )

    model.export(
        format="onnx",
        imgsz=640,
        batch=1,
        dynamic=False,
        simplify=True,
        opset=17,
        half=False,
        nms=False,
        device="cpu"
    )

if __name__ == "__main__":
    main()
