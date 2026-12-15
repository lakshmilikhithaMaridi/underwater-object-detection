
import os
import matplotlib.pyplot as plt
from PIL import Image

folder = "RUOD/Environment_pic/blur"

images = [
    file for file in os.listdir(folder)
    if file.lower().endswith((".jpg", ".jpeg", ".png"))
][:10]

plt.figure(figsize=(15, 10))

for i, file in enumerate(images):
    image = Image.open(os.path.join(folder, file))

    plt.subplot(2, 5, i + 1)
    plt.imshow(image)
    plt.title(file)
    plt.axis("off")

plt.tight_layout()
plt.show()
