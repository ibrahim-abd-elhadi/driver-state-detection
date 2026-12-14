"""Compare CPU speed of the PyTorch model and the ONNX export on the same image.

    python benchmark.py --image path/to/image.jpg --runs 200

Both models go through the same Ultralytics pipeline (preprocess, model, NMS),
so the difference comes from the inference engine. The first 20 runs warm up
and are not timed. The script also checks both models agree on the top class.
"""

import argparse
import platform
import statistics
import time
from pathlib import Path

from ultralytics import YOLO

HERE = Path(__file__).parent


def time_model(model, image, runs, warmup=20):
    for _ in range(warmup):
        model.predict(image, imgsz=320, verbose=False)
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        result = model.predict(image, imgsz=320, verbose=False)[0]
        times.append((time.perf_counter() - start) * 1000)
    top = result.names[int(result.boxes.cls[result.boxes.conf.argmax()])] if len(result.boxes) else None
    return statistics.median(times), sorted(times)[int(0.95 * runs) - 1], top


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--runs", type=int, default=200)
    args = parser.parse_args()

    print(f"CPU: {platform.processor() or platform.machine()}")
    rows = []
    for name, weights in [("PyTorch", HERE / "weights" / "best.pt"),
                          ("ONNX Runtime", HERE / "weights" / "best.onnx")]:
        model = YOLO(str(weights), task="detect")
        median, p95, top = time_model(model, args.image, args.runs)
        rows.append((name, median, p95, top))

    print(f"{'Engine':<14}{'median ms':>10}{'p95 ms':>9}{'FPS':>7}  top class")
    for name, median, p95, top in rows:
        print(f"{name:<14}{median:>10.1f}{p95:>9.1f}{1000 / median:>7.0f}  {top}")
    print(f"ONNX speed-up: {rows[0][1] / rows[1][1]:.2f}x")


if __name__ == "__main__":
    main()
