"""Display a random grid of labeled examples from a YOLO dataset split."""

import argparse
import random
from pathlib import Path

import matplotlib.pyplot as plt
import yaml
from PIL import Image, ImageDraw

from check_dataset import IMAGE_SUFFIXES, resolve_split, label_for_image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="SeaClear_YOLO/data.yaml", help="Dataset YAML path")
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save", help="Optionally save the contact sheet to this image path")
    args = parser.parse_args()

    yaml_path = Path(args.data).expanduser().resolve()
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {yaml_path}")
    config = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    root_value = Path(config.get("path", ".")).expanduser()
    dataset_root = root_value if root_value.is_absolute() else (yaml_path.parent / root_value).resolve()
    if args.split not in config:
        raise ValueError(f"Split '{args.split}' is not listed in {yaml_path}")
    image_paths = []
    for image_dir in resolve_split(dataset_root, config[args.split]):
        if image_dir.is_file() and image_dir.suffix.lower() in IMAGE_SUFFIXES:
            image_paths.append(image_dir)
        elif image_dir.is_dir():
            image_paths.extend(p for p in image_dir.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    if not image_paths:
        raise FileNotFoundError(f"No images found for split '{args.split}'")

    rng = random.Random(args.seed)
    examples = rng.sample(image_paths, min(args.count, len(image_paths)))
    names = config.get("names", {})
    class_names = (
        {int(key): value for key, value in names.items()}
        if isinstance(names, dict)
        else dict(enumerate(names))
    )

    columns = min(3, len(examples))
    rows = (len(examples) + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, figsize=(6 * columns, 4.5 * rows), squeeze=False)
    for axis, image_path in zip(axes.flat, examples):
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        draw = ImageDraw.Draw(image)
        label_path = label_for_image(image_path)
        if label_path.is_file():
            for line in label_path.read_text(encoding="utf-8").splitlines():
                fields = line.split()
                if len(fields) != 5:
                    continue
                class_id = int(fields[0])
                center_x, center_y, box_width, box_height = map(float, fields[1:])
                left = (center_x - box_width / 2) * image.width
                top = (center_y - box_height / 2) * image.height
                right = (center_x + box_width / 2) * image.width
                bottom = (center_y + box_height / 2) * image.height
                draw.rectangle((left, top, right, bottom), outline="red", width=3)
                draw.text((left, max(0, top - 16)), class_names.get(class_id, str(class_id)), fill="yellow")
        axis.imshow(image)
        axis.set_title(image_path.name)
        axis.axis("off")

    for axis in axes.flat[len(examples):]:
        axis.axis("off")
    figure.suptitle(f"{args.split.title()} split: review image clarity and labels")
    figure.tight_layout()
    if args.save:
        save_path = Path(args.save).expanduser().resolve()
        save_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(save_path, dpi=120, bbox_inches="tight")
        print(f"Preview saved to {save_path}")
    plt.show()


if __name__ == "__main__":
    main()
