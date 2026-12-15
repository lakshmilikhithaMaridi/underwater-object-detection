
import json
import os
import shutil

# Dataset folders
base = "RUOD"
output = "RUOD_YOLO"

splits = {
    "train": "instances_train.json",
    "val": "instances_test.json"
}

# Create YOLO folders
for split in splits:
    os.makedirs(f"{output}/images/{split}", exist_ok=True)
    os.makedirs(f"{output}/labels/{split}", exist_ok=True)

# Load class names
with open(f"{base}/RUOD_ANN/instances_train.json", "r") as file:
    data = json.load(file)

categories = sorted(data["categories"], key=lambda x: x["id"])
class_names = [category["name"] for category in categories]

# Convert annotations
for split, json_file in splits.items():

    annotation_path = f"{base}/RUOD_ANN/{json_file}"
    image_folder = f"{base}/RUOD_pic/{'train' if split == 'train' else 'test'}"

    with open(annotation_path, "r") as file:
        data = json.load(file)

    annotations_by_image = {}

    for ann in data["annotations"]:
        if ann.get("iscrowd", 0) or ann.get("ignore", 0):
            continue

        annotations_by_image.setdefault(ann["image_id"], []).append(ann)

    for image in data["images"]:

        filename = image["file_name"]
        image_path = os.path.join(image_folder, filename)

        if not os.path.exists(image_path):
            continue

        # Copy image
        shutil.copy2(
            image_path,
            f"{output}/images/{split}/{filename}"
        )

        width = image["width"]
        height = image["height"]

        label_path = (
            f"{output}/labels/{split}/"
            + os.path.splitext(filename)[0] + ".txt"
        )

        with open(label_path, "w") as label_file:

            for ann in annotations_by_image.get(image["id"], []):

                x, y, w, h = ann["bbox"]

                # Convert category ID to YOLO class index
                class_id = ann["category_id"] - 1

                # Normalize bounding box
                center_x = (x + w / 2) / width
                center_y = (y + h / 2) / height
                norm_width = w / width
                norm_height = h / height

                label_file.write(
                    f"{class_id} {center_x} {center_y} "
                    f"{norm_width} {norm_height}\n"
                )

    print(split, "conversion completed!")

# Create YAML configuration
with open(f"{output}/data.yaml", "w") as file:
    file.write("path: RUOD_YOLO\n")
    file.write("train: images/train\n")
    file.write("val: images/val\n")
    file.write("names:\n")

    for index, name in enumerate(class_names):
        file.write(f"  {index}: {name}\n")

print("\nYOLO conversion completed!")
print("Classes:", class_names)
print("Dataset configuration:", f"{output}/data.yaml")
