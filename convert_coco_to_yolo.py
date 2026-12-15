"""Convert COCO bounding-box annotations into YOLO detection format."""

import argparse
import json
import math
import random
import shutil
from collections import defaultdict
from pathlib import Path

import yaml

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", required=True, help="COCO annotations JSON file")
    parser.add_argument("--images", help="Root folder containing the source images")
    parser.add_argument("--output", default="SeaClear_YOLO", help="Output dataset directory")
    parser.add_argument(
        "--classes",
        nargs="+",
        help="Optional category names to include. By default, include every category.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.20)
    parser.add_argument("--list-classes", action="store_true", help="Print category names and exit")
    return parser.parse_args()


def find_image(image_root, file_name, filename_index):
    relative = Path(file_name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Unsafe relative image path in COCO JSON: {file_name}")
    candidate = image_root / relative
    if candidate.is_file():
        return candidate.resolve()
    matches = filename_index.get(relative.name, [])
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise FileExistsError(f"Ambiguous image filename in source folders: {file_name}")
    raise FileNotFoundError(f"COCO image not found: {file_name} (searched in {image_root})")


def make_splits(image_records, train_ratio, val_ratio, seed):
    groups = defaultdict(list)
    for image in image_records:
        group = image.get("_split_group", Path(image["file_name"]).parent.as_posix())
        groups[group].append(image)

    rng = random.Random(seed)
    if len(groups) < 3:
        print("WARNING: fewer than 3 source folders; splitting by image may place nearby frames across splits.")
        shuffled = list(image_records)
        rng.shuffle(shuffled)
        train_end = int(len(shuffled) * train_ratio)
        val_end = train_end + int(len(shuffled) * val_ratio)
        return {
            "train": shuffled[:train_end],
            "val": shuffled[train_end:val_end],
            "test": shuffled[val_end:],
        }

    group_names = list(groups)
    rng.shuffle(group_names)
    group_names.sort(key=lambda name: len(groups[name]), reverse=True)
    ratios = {"train": train_ratio, "val": val_ratio, "test": 1 - train_ratio - val_ratio}
    counts = {split: 0 for split in ratios}
    total = len(image_records)
    assigned = {split: [] for split in ratios}
    for name in group_names:
        target = max(ratios, key=lambda split: ratios[split] * total - counts[split])
        assigned[target].extend(groups[name])
        counts[target] += len(groups[name])
    return assigned


def main():
    args = parse_args()
    if args.train_ratio <= 0 or args.val_ratio <= 0 or args.train_ratio + args.val_ratio >= 1:
        raise ValueError("train-ratio and val-ratio must be positive and sum to less than 1")

    annotation_path = Path(args.annotations).expanduser().resolve()
    if not annotation_path.is_file():
        raise FileNotFoundError(f"Annotation JSON not found: {annotation_path}")
    coco = json.loads(annotation_path.read_text(encoding="utf-8"))
    if args.list_classes:
        for category in sorted(coco["categories"], key=lambda item: item["id"]):
            print(f"{category['id']}: {category['name']}")
        return
    if not args.images:
        raise ValueError("--images is required unless you use --list-classes")
    image_root = Path(args.images).expanduser().resolve()
    output_root = Path(args.output).expanduser().resolve()
    if not image_root.is_dir():
        raise NotADirectoryError(f"Image folder not found: {image_root}")
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(
            f"Output folder is not empty: {output_root}. Choose another --output folder to avoid overwriting data."
        )

    categories = sorted(coco["categories"], key=lambda item: item["id"])
    requested = set(args.classes or [])
    if requested:
        unknown = requested - {category["name"] for category in categories}
        if unknown:
            raise ValueError(f"Unknown category names: {', '.join(sorted(unknown))}")
        categories = [category for category in categories if category["name"] in requested]
    if not categories:
        raise ValueError("No categories selected")
    class_index = {category["id"]: index for index, category in enumerate(categories)}

    image_records = [
        image for image in coco["images"]
        if Path(image["file_name"]).suffix.lower() in IMAGE_SUFFIXES
    ]
    if not image_records:
        raise ValueError("No supported images were listed in the COCO JSON")
    filename_index = defaultdict(list)
    for path in image_root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            filename_index[path.name].append(path.resolve())

    for image in image_records:
        source_path = find_image(image_root, image["file_name"], filename_index)
        image["_source_path"] = source_path
        image["_split_group"] = source_path.parent.relative_to(image_root).as_posix()

    splits = make_splits(image_records, args.train_ratio, args.val_ratio, args.seed)
    annotations_by_image = defaultdict(list)
    for annotation in coco.get("annotations", []):
        if annotation.get("category_id") in class_index and not annotation.get("iscrowd", 0):
            annotations_by_image[annotation["image_id"]].append(annotation)

    for split, images in splits.items():
        for image in images:
            source_path = image["_source_path"]
            relative = Path(image["file_name"])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Unsafe relative image path in COCO JSON: {image['file_name']}")
            image_out = (output_root / "images" / split / relative).resolve()
            label_out = (output_root / "labels" / split / relative.with_suffix(".txt")).resolve()
            image_out.relative_to(output_root)
            label_out.relative_to(output_root)
            image_out.parent.mkdir(parents=True, exist_ok=True)
            label_out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_path, image_out)

            width, height = float(image["width"]), float(image["height"])
            lines = []
            for annotation in annotations_by_image.get(image["id"], []):
                x, y, box_width, box_height = map(float, annotation["bbox"])
                if not all(math.isfinite(value) for value in (x, y, box_width, box_height)):
                    continue
                x1, y1 = max(0.0, x), max(0.0, y)
                x2, y2 = min(width, x + box_width), min(height, y + box_height)
                box_width, box_height = x2 - x1, y2 - y1
                if box_width <= 0 or box_height <= 0 or width <= 0 or height <= 0:
                    continue
                center_x = (x1 + box_width / 2) / width
                center_y = (y1 + box_height / 2) / height
                lines.append(
                    f"{class_index[annotation['category_id']]} {center_x:.6f} {center_y:.6f} "
                    f"{box_width / width:.6f} {box_height / height:.6f}"
                )
            label_out.write_text("\n".join(lines), encoding="utf-8")

    data_yaml = {
        "path": output_root.as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {index: category["name"] for index, category in enumerate(categories)},
    }
    (output_root / "data.yaml").write_text(
        yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    print(f"Converted {len(image_records)} images and {len(categories)} classes to {output_root}")
    for split, images in splits.items():
        print(f"{split}: {len(images)} images")
    print(f"Dataset YAML: {output_root / 'data.yaml'}")


if __name__ == "__main__":
    main()
