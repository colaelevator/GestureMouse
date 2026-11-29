from ultralytics import YOLO
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent

def main():
    model = YOLO(
        str(ROOT / "runs/yolo11n_gesture/weights/best.pt")
    )

    for _ in range(10):
        model.predict(
            np.zeros((640, 640, 3), dtype=np.uint8),
            device=0,
            verbose=False
        )

    metrics = model.val(
        data=str(ROOT / "dataset/data.yaml"),
        split="test",
        imgsz=640,
        batch=8,
        device=0,
        workers=4,
        plots=True,
        project=str(ROOT / "runs"),
        name="test_evaluation"
    )

    print("\n========== Test Results ==========")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP75: {metrics.box.map75:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")

    print("\n========== Per-class AP ==========")

    for cls_id, ap in zip(
        metrics.box.ap_class_index, metrics.box.ap
    ):
        print(f"{model.names[int(cls_id)]:15s}: {ap:.4f}")

    print("\n========== Inference Speed ==========")

    for key, value in metrics.speed.items():
        print(f"{key}: {value:.3f} ms")

if __name__ == "__main__":
    main()
