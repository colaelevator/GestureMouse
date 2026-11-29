from ultralytics import YOLO
from pathlib import Path

ROOT = Path(__file__).resolve().parent

results = []

for size in [640, 416, 320]:

    model = YOLO(
        str(ROOT / "weights/gesture_best.pt")
    )

    metrics = model.val(
        data=str(ROOT / "dataset/data.yaml"),
        split="val",
        imgsz=size,
        rect=False,
        batch=8,
        device=0,
        workers=4,
        plots=True,
        project=str(ROOT / "runs/mobile_eval"),
        name=f"imgsz_{size}"
    )

    results.append({
        "size": size,
        "precision": metrics.box.mp,
        "recall": metrics.box.mr,
        "map50": metrics.box.map50,
        "map": metrics.box.map
    })

print("\n========== Resolution Comparison ==========")

print(f"{'Size':>8} {'P':>10} {'R':>10} "
      f"{'mAP50':>10} {'mAP50-95':>10}")

for r in results:
    print(
        f"{r['size']:>8} "
        f"{r['precision']:>10.4f} "
        f"{r['recall']:>10.4f} "
        f"{r['map50']:>10.4f} "
        f"{r['map']:>10.4f}"
    )
