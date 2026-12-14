"""Run the trained model on an image, a folder, a video or a webcam.

Examples:
    python predict.py --source path/to/image.jpg
    python predict.py --source path/to/video.mp4 --save
    python predict.py --source 0            # webcam
"""

import argparse
from pathlib import Path

from ultralytics import YOLO

DEFAULT_WEIGHTS = Path(__file__).parent / "weights" / "best.pt"


def main():
    parser = argparse.ArgumentParser(description="Driver state detection with YOLO11")
    parser.add_argument("--source", required=True, help="image, folder, video path or webcam index")
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--imgsz", type=int, default=320, help="the model was trained at 320")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--save", action="store_true", help="save annotated output under runs/")
    parser.add_argument("--show", action="store_true", help="show a live window")
    args = parser.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    model = YOLO(args.weights)
    for result in model.predict(source, imgsz=args.imgsz, conf=args.conf,
                                save=args.save, show=args.show, stream=True, verbose=False):
        labels = [f"{model.names[int(b.cls)]} {float(b.conf):.2f}" for b in result.boxes]
        print(f"{Path(result.path).name}: {', '.join(labels) or 'no detection'}")


if __name__ == "__main__":
    main()
