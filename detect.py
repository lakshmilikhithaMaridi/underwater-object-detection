"""Run an image, video, or webcam through a trained YOLO detector."""

import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Detect objects in an image or video.")
    parser.add_argument(
        "--weights",
        default="runs/detect/underwater_custom/weights/best.pt",
        help="Path to trained best.pt weights.",
    )
    parser.add_argument("--source", required=True, help="Image, video, or webcam index (0).")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--project", default="runs/detect/predictions")
    parser.add_argument("--name", default="underwater")
    args = parser.parse_args()

    project_path = Path(args.project).expanduser()
    if not project_path.is_absolute():
        project_path = Path(__file__).resolve().parent / project_path

    weights = Path(args.weights).expanduser()
    if not weights.is_file():
        raise FileNotFoundError(f"Trained weights not found: {weights.resolve()}")

    model = YOLO(str(weights.resolve()))
    results = model.predict(
        source=args.source,
        conf=args.conf,
        save=True,
        project=str(project_path.resolve()),
        name=args.name,
    )

    for result in results:
        if result.boxes is None:
            continue
        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            print(f"{model.names[class_id]}: {confidence:.1%}")

    print(f"\nAnnotated output saved under {project_path / args.name}")


if __name__ == "__main__":
    main()
