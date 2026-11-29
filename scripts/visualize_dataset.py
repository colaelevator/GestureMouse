import cv2
import random
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "dataset"

CLASSES = [
    "one",
    "fist",
    "peace",
    "like",
    "dislike",
    "palm",
    "no_gesture"
]

COLORS = [
    (0, 255, 0),
    (255, 100, 0),
    (0, 200, 255),
    (255, 0, 255),
    (0, 0, 255),
    (255, 255, 0),
    (180, 180, 180)
]

random.seed(42)

images = sorted(
    (DATASET / "images/train").glob("*.jpg")
)

samples = random.sample(images, 16)

tiles = []

for image_path in samples:
    image = cv2.imread(str(image_path))
    h, w = image.shape[:2]

    label_path = (
        DATASET / "labels/train"
        / f"{image_path.stem}.txt"
    )

    for line in label_path.read_text().splitlines():
        cls, xc, yc, bw, bh = map(float, line.split())
        cls = int(cls)

        # 将 YOLO 归一化坐标还原为像素坐标
        x1 = int((xc - bw / 2) * w)
        y1 = int((yc - bh / 2) * h)
        x2 = int((xc + bw / 2) * w)
        y2 = int((yc + bh / 2) * h)

        color = COLORS[cls]

        cv2.rectangle(
            image, (x1, y1), (x2, y2), color, 2
        )

        cv2.putText(
            image,
            CLASSES[cls],
            (x1, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2
        )

    # 保持原始宽高比，缩放至 320×320
    scale = min(320 / w, 320 / h)

    resized = cv2.resize(
        image, (int(w * scale), int(h * scale))
    )

    canvas = np.full((320, 320, 3), 30, dtype=np.uint8)

    rh, rw = resized.shape[:2]

    dx = (320 - rw) // 2
    dy = (320 - rh) // 2

    canvas[dy:dy + rh, dx:dx + rw] = resized

    tiles.append(canvas)

# 拼接成 4×4 网格
rows = [
    np.hstack(tiles[i:i + 4])
    for i in range(0, 16, 4)
]

grid = np.vstack(rows)

output = ROOT / "dataset_preview.jpg"

cv2.imwrite(str(output), grid)

print(f"Preview saved to: {output}")