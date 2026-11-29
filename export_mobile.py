from ultralytics import YOLO
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent

for size in [320, 416]:

    model = YOLO(
        str(ROOT / "weights/gesture_best.pt")
    )

    output = model.export(
        format="onnx",
        imgsz=size,
        batch=1,
        dynamic=False,
        simplify=True,
        opset=17,
        nms=False,
        device="cpu"
    )

    dst = ROOT / f"weights/gesture_{size}.onnx"

    shutil.copy2(output, dst)

    print(f"Exported: {dst}")
