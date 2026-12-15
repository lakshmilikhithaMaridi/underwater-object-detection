import json
import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

# Load annotations
with open("RUOD/RUOD_ANN/instances_train.json", "r") as file:
    data = json.load(file)

# Get first image
image_info = data["images"][0]
image_id = image_info["id"]

# Get image path
image_path = os.path.join(
    "RUOD/RUOD_pic/train",
    image_info["file_name"]
)

# Open image
img = Image.open(image_path)

# Display image
fig, ax = plt.subplots(1)
ax.imshow(img)

# Get category names
categories = {
    category["id"]: category["name"]
    for category in data["categories"]
}

# Draw bounding boxes
for annotation in data["annotations"]:
    if annotation["image_id"] == image_id:
        x, y, w, h = annotation["bbox"]

        rectangle = patches.Rectangle(
            (x, y), w, h,
            linewidth=2,
            edgecolor="red",
            facecolor="none"
        )

        ax.add_patch(rectangle)

        label = categories[annotation["category_id"]]
        ax.text(x, y - 5, label, color="yellow", fontsize=10)

plt.title("Underwater Object Detection - Ground Truth")
plt.axis("off")
plt.show()