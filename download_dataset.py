"""Download the public SeaClear mirror and place its files in ./SeaClear."""

import shutil
from pathlib import Path

import kagglehub


DATASET_HANDLE = "jocelyndumlao/seaclear-marine-debris-detection-and-segmentation"
DATASET_FOLDER = "Seaclear Marine Debris Dataset"


def main():
    destination = Path("SeaClear").resolve()
    if destination.exists():
        if (destination / "dataset.json").is_file():
            print(f"SeaClear is already available at {destination}")
            return
        raise FileExistsError(
            f"{destination} exists but does not contain dataset.json. "
            "Move it aside or choose another project folder before downloading."
        )

    cached_dataset = Path(kagglehub.dataset_download(DATASET_HANDLE))
    source = cached_dataset / DATASET_FOLDER
    if not (source / "dataset.json").is_file():
        raise FileNotFoundError(
            f"Expected COCO annotations at {source / 'dataset.json'}; "
            "the mirror layout may have changed."
        )

    shutil.move(str(source), str(destination))
    print(f"SeaClear downloaded to {destination}")
    print("Next: python convert_coco_to_yolo.py --annotations SeaClear\\dataset.json "
          "--images SeaClear --output SeaClear_YOLO")


if __name__ == "__main__":
    main()
