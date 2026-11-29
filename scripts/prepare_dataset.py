import json
import random
import shutil
import yaml

from pathlib import Path
from collections import Counter
from tqdm import tqdm

# ==================== 配置 ====================

ROOT = Path(__file__).resolve().parent.parent

RAW = ROOT / "raw_data/hagrid-sample-30k-384p"
ANN = RAW / "ann_train_val"
IMG = RAW / "hagrid_30k"

OUTPUT = ROOT / "dataset"

CLASSES = [
    "one",
    "fist",
    "peace",
    "like",
    "dislike",
    "palm",
    "no_gesture"
]

CLASS_TO_ID = {
    name: i for i, name in enumerate(CLASSES)
}

SEED = 42
random.seed(SEED)

# ==================== 读取原始数据 ====================

samples = []

for cls in CLASSES[:-1]:

    ann_path = ANN / f"{cls}.json"
    img_dir = IMG / f"train_val_{cls}"

    with open(ann_path, encoding="utf-8") as f:
        annotations = json.load(f)

    count = 0

    for img_path in sorted(img_dir.glob("*.jpg")):

        img_id = img_path.stem

        if img_id not in annotations:
            continue

        ann = annotations[img_id]
        labels = []

        # 转换 Bounding Box
        for bbox, label in zip(
            ann["bboxes"], ann["labels"]
        ):

            if label not in CLASS_TO_ID:
                continue

            x, y, w, h = bbox

            xc = x + w / 2
            yc = y + h / 2

            class_id = CLASS_TO_ID[label]

            labels.append(
                f"{class_id} {xc:.6f} {yc:.6f} "
                f"{w:.6f} {h:.6f}"
            )

        if not labels:
            continue

        samples.append({
            "image": img_path,
            "labels": labels,
            "user_id": ann["user_id"]
        })

        count += 1

    print(f"{cls}: {count} images")

# ==================== 划分数据集 ====================

# 按照人物 ID 划分，而不是随机划分图片
users = sorted({
    sample["user_id"] for sample in samples
})

random.shuffle(users)

n = len(users)

train_end = int(n * 0.7)
val_end = int(n * 0.85)

train_users = set(users[:train_end])
val_users = set(users[train_end:val_end])
test_users = set(users[val_end:])

# ==================== 创建目录 ====================

for split in ["train", "val", "test"]:

    (OUTPUT / "images" / split).mkdir(
        parents=True, exist_ok=True
    )

    (OUTPUT / "labels" / split).mkdir(
        parents=True, exist_ok=True
    )

# ==================== 写入 YOLO 数据 ====================

split_counts = Counter()
class_counts = {
    split: Counter()
    for split in ["train", "val", "test"]
}

for sample in tqdm(samples, desc="Converting"):

    user_id = sample["user_id"]

    if user_id in train_users:
        split = "train"
    elif user_id in val_users:
        split = "val"
    else:
        split = "test"

    src = sample["image"]

    dst_image = (
        OUTPUT / "images" / split / src.name
    )

    dst_label = (
        OUTPUT / "labels" / split /
        f"{src.stem}.txt"
    )

    shutil.copy2(src, dst_image)

    dst_label.write_text(
        "\n".join(sample["labels"]) + "\n",
        encoding="utf-8"
    )

    split_counts[split] += 1

    for label in sample["labels"]:
        class_id = int(label.split()[0])
        class_counts[split][CLASSES[class_id]] += 1

# ==================== 生成 data.yaml ====================

config = {
    "path": str(OUTPUT.resolve()),
    "train": "images/train",
    "val": "images/val",
    "test": "images/test",
    "nc": len(CLASSES),
    "names": CLASSES
}

with open(OUTPUT / "data.yaml", "w") as f:
    yaml.safe_dump(config, f, sort_keys=False)

# ==================== 输出统计信息 ====================

print("\nDataset Summary")
print("=" * 40)

for split in ["train", "val", "test"]:

    print(f"\n{split}: {split_counts[split]} images")

    for cls in CLASSES:
        print(f"  {cls}: {class_counts[split][cls]}")

print(f"\nTotal images: {len(samples)}")
print(f"Total users: {len(users)}")
print(f"Dataset saved to: {OUTPUT}")