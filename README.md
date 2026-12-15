# Underwater Object Detection with YOLOv8

This project fine-tunes a YOLOv8 model on an underwater dataset, checks its labels, and runs predictions on images or video. SeaClear is the recommended starting dataset; the scripts also accept any dataset in Ultralytics YOLO detection format.

## Recommended starting dataset: SeaClear

SeaClear has 8,610 high-resolution (1920 x 1080) shallow-water images and 40 categories spanning debris, marine life, plants, and robot parts. It includes COCO bounding-box annotations, so the converter in this project can prepare it for YOLOv8. The images come from multiple ROV cameras and coastal locations; water clarity and lighting vary. Review the images and labels after conversion, and use only the classes and images that fit your project. The dataset is available under CC BY 4.0.

Dataset information and official download: [4TU.ResearchData SeaClear record](https://data.4tu.nl/datasets/4f1dff25-e157-4399-a5d4-478055461689). The project downloader uses a public [Kaggle mirror](https://www.kaggle.com/datasets/jocelyndumlao/seaclear-marine-debris-detection-and-segmentation). The dataset is under CC BY 4.0; keep its attribution when sharing a project that uses the data. See the [dataset paper](https://www.nature.com/articles/s41597-024-03759-2).

To train on only selected categories, pass their exact names from the COCO file with `--classes name_1 name_2`. Without `--classes`, all categories are included. The converter splits by source camera/location folders when there are enough folders, which helps keep neighboring video frames together. It creates a new output folder and refuses to overwrite a non-empty folder.

## Prepare your dataset

For SeaClear, use the converter above. For another source, export or arrange the selected images and bounding-box labels in YOLO detection format. Keep the class ID order from the export unchanged. The usual layout is:

```text
datasets/custom/
  data.yaml
  images/
    train/
    val/
    test/       # optional
  labels/
    train/
    val/
    test/       # optional
```

Each image has a same-named `.txt` label file. Each non-empty line is:

```text
class_id x_center y_center width height
```

The four box values must be normalized to the range 0-1. The `data.yaml` must define `train`, `val`, and the `names` class list/map. A dataset exported from Roboflow or another YOLO-format exporter usually already includes this file. Keep the test split separate for final evaluation; don't train on it.

## Install and check

Open a VS Code terminal in this project folder, select a working Python interpreter in VS Code, then run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python download_dataset.py
python convert_coco_to_yolo.py --annotations SeaClear\dataset.json --list-classes
python convert_coco_to_yolo.py --annotations SeaClear\dataset.json --images SeaClear --output SeaClear_YOLO
python check_dataset.py --data SeaClear_YOLO\data.yaml
python preview_dataset.py --data SeaClear_YOLO/data.yaml --split train --count 12 --save SeaClear_preview.jpg
```

The dataset checker reports image counts, object counts, missing label files, and malformed boxes. A missing label file is treated as an image with no objects; confirm that this is intentional for those images. The preview opens a grid of examples with boxes and class names, so you can remove unclear images or correct bad annotations before training.

## Train

```powershell
python train.py --data SeaClear_YOLO/data.yaml --model yolov8n.pt --epochs 50 --imgsz 640 --batch 4
```

The default device selection is automatic. Add `--device cpu` to force CPU, or `--device 0` to select the first NVIDIA GPU. On a machine with limited memory, lower `--batch` or `--imgsz`. The best checkpoint is written to `runs/detect/underwater_custom/weights/best.pt` unless the run name/path is changed.

## Detect objects

```powershell
python detect.py --weights runs/detect/underwater_custom/weights/best.pt --source path/to/your_underwater_image.jpg
python detect.py --weights runs/detect/underwater_custom/weights/best.pt --source path/to/your_underwater_video.mp4
```

Replace the example source paths above with your own image or video. Annotated predictions are saved under `runs/detect/predictions/underwater`. You can change the confidence threshold with `--conf 0.25`. The shortcuts `test_detect.py` and `video_detect.py` default to local files named `sample_underwater.jpg` and `test_underwater.mp4`; those example media files are not included in this repository. Add your own files with those names or pass `--source` explicitly.

## Evaluate

Use the validation metrics recorded during training for iteration. For a final score on unseen data, run validation against the dataset's held-out test split after training; do not tune training choices against that test result.
