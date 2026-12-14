"""Run the trained model on an image, a folder, a video or a webcam.

Examples:
    python predict.py --source path/to/image.jpg
    python predict.py --source path/to/video.mp4 --save
    python predict.py --source 0            # webcam
    python predict.py --source video.mp4 --alerts   # print an alert when a risky state lasts
"""

import argparse
from pathlib import Path

from ultralytics import YOLO

from driver_monitor import DriverMonitor

DEFAULT_WEIGHTS = Path(__file__).parent / "weights" / "best.pt"


def main():
    parser = argparse.ArgumentParser(description="Driver state detection with YOLO11")
    parser.add_argument("--source", required=True, help="image, folder, video path or webcam index")
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--imgsz", type=int, default=320, help="the model was trained at 320")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--save", action="store_true", help="save annotated output under runs/")
    parser.add_argument("--show", action="store_true", help="show a live window")
    parser.add_argument("--alerts", action="store_true",
                        help="video/webcam: smooth states over time and print alerts")
    parser.add_argument("--fps", type=float, default=30.0, help="frame rate used for --alerts timing")
    parser.add_argument("--alert-seconds", type=float, default=2.0)
    args = parser.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    model = YOLO(args.weights)
    monitor = DriverMonitor(fps=args.fps, alert_seconds=args.alert_seconds,
                            conf_threshold=args.conf) if args.alerts else None
    for i, result in enumerate( model.predict(source, imgsz=args.imgsz, conf=args.conf,
                                save=args.save, show=args.show, stream=True, verbose=False)):
        if monitor:
            update = monitor.update(DriverMonitor.from_result(result, model.names))
            if update.alert:
                print(f"ALERT at {(i + 1) / args.fps:.1f} s: {update.alert} "
                      f"for {update.seconds_in_state:.1f} s")
            continue
        labels = [f"{model.names[int(b.cls)]} {float(b.conf):.2f}" for b in result.boxes]
        print(f"{Path(result.path).name}: {', '.join(labels) or 'no detection'}")


if __name__ == "__main__":
    main()
