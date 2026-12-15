"""Check image/label pairs and normalized boxes in a YOLO detection dataset."""

import argparse
from pathlib import Path

import yaml

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def resolve_split(dataset_root, value):
    paths = value if isinstance(value, list) else [value]
    resolved = []
    for item in paths:
        path = Path(item).expanduser()
        resolved.append(path if path.is_absolute() else (dataset_root / path).resolve())
    return resolved


def label_for_image(image_path):
    parts = list(image_path.parts)
    if "images" in parts:
        parts[parts.index("images")] = "labels"
        return Path(*parts).with_suffix(".txt")
    return image_path.parent.parent / "labels" / image_path.parent.name / f"{image_path.stem}.txt"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="datasets/custom/data.yaml", help="Dataset YAML path")
    args = parser.parse_args()

    yaml_path = Path(args.data).expanduser().resolve()
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {yaml_path}")
    config = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    root_value = config.get("path", ".")
    root = Path(root_value).expanduser()
    dataset_root = root if root.is_absolute() else (yaml_path.parent / root).resolve()
    names = config.get("names", {})
    class_count = len(names)

    has_errors = False
    for split in ("train", "val", "test"):
        if split not in config:
            continue
        image_dirs = resolve_split(dataset_root, config[split])
        images = []
        for image_dir in image_dirs:
            if image_dir.is_file() and image_dir.suffix.lower() in IMAGE_SUFFIXES:
                images.append(image_dir)
            elif image_dir.is_dir():
                images.extend(p for p in image_dir.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
            else:
                print(f"ERROR [{split}] path does not exist: {image_dir}")
                has_errors = True

        missing_labels = 0
        invalid_labels = 0
        object_count = 0
        for image_path in images:
            label_path = label_for_image(image_path)
            if not label_path.is_file():
                missing_labels += 1
                continue
            for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
                fields = line.split()
                if not fields:
                    continue
                try:
                    if len(fields) != 5:
                        raise ValueError("expected 5 values")
                    class_id = int(fields[0])
                    box = [float(value) for value in fields[1:]]
                    if class_id < 0 or (class_count and class_id >= class_count):
                        raise ValueError("class id is outside names in data.yaml")
                    if any(value < 0 or value > 1 for value in box):
                        raise ValueError("box values must be normalized to 0..1")
                    if box[2] <= 0 or box[3] <= 0:
                        raise ValueError("box width and height must be positive")
                    object_count += 1
                except ValueError as error:
                    print(f"ERROR {label_path}:{line_number}: {error}")
                    invalid_labels += 1

        print(
            f"{split}: {len(images)} images, {object_count} objects, "
            f"{missing_labels} missing label files, {invalid_labels} invalid boxes"
        )
        if missing_labels:
            print(f"WARNING [{split}] missing labels are treated as images with no objects by YOLO.")
        if invalid_labels or not images:
            has_errors = True

    if not config.get("train") or not config.get("val"):
        print("ERROR: data.yaml must define both train and val splits")
        has_errors = True
    if class_count == 0:
        print("ERROR: data.yaml must define class names under 'names'")
        has_errors = True
    if has_errors:
        raise SystemExit("Dataset check failed. Fix the reported paths/labels before training.")
    print(f"Dataset check passed ({class_count} classes).")


if __name__ == "__main__":
    main()
