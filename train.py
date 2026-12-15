"""Train a YOLOv8 detector on any dataset in Ultralytics YOLO format."""

import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train an underwater object detector with YOLOv8."
    )
    parser.add_argument(
        "--data",
        default="SeaClear_YOLO/data.yaml",
        help="Path to the dataset YAML exported with your YOLO dataset.",
    )
    parser.add_argument(
        "--model", default="yolov8n.pt", help="YOLOv8 model/checkpoint to fine-tune."
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument(
        "--device",
        default="",
        help="Leave blank for automatic selection, or use cpu / 0 for a GPU.",
    )
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--project", default="runs/detect")
    parser.add_argument("--name", default="underwater_custom")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    project_path = Path(args.project).expanduser()
    if not project_path.is_absolute():
        project_path = Path(__file__).resolve().parent / project_path
    data_path = Path(args.data).expanduser().resolve()
    model_path = Path(args.model).expanduser()

    if not data_path.is_file():
        raise FileNotFoundError(
            f"Dataset YAML not found: {data_path}\n"
            "Export/download a YOLO-format dataset and pass its data.yaml with --data."
        )
    if not model_path.is_file() and model_path.suffix == ".pt":
        # Ultralytics can download official model weights by model name.
        model_source = str(model_path)
    else:
        model_source = str(model_path.resolve())

    model = YOLO(model_source)
    train_options = {
        "data": str(data_path),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "workers": args.workers,
        "project": str(project_path.resolve()),
        "name": args.name,
        "resume": args.resume,
    }
    if args.device:
        train_options["device"] = args.device

    results = model.train(**train_options)
    save_dir = Path(getattr(results, "save_dir", Path(args.project) / args.name))
    best_weights = save_dir / "weights" / "best.pt"
    print(f"\nTraining complete. Best weights: {best_weights.resolve()}")


if __name__ == "__main__":
    main()
