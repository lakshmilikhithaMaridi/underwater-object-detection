
import cv2
import os
import glob

image_folder = "RUOD_YOLO/images/val"

images = sorted(
    glob.glob(os.path.join(image_folder, "*.jpg"))
)

# Use first 60 images
images = images[:60]

if not images:
    raise Exception("No images found!")

width = 640
height = 480

video = cv2.VideoWriter(
    "test_underwater.mp4",
    cv2.VideoWriter_fourcc(*"mp4v"),
    10,
    (width, height)
)

for image_path in images:
    frame = cv2.imread(image_path)
    frame = cv2.resize(frame, (width, height))
    video.write(frame)

video.release()

print("Sample underwater video created!")
print("Frames:", len(images))
