"""Export the trained model to ONNX so it can run without PyTorch.

    python export_onnx.py            # writes weights/best.onnx
"""

from pathlib import Path

from ultralytics import YOLO

WEIGHTS = Path(__file__).parent / "weights" / "best.pt"

if __name__ == "__main__":
    path = YOLO(str(WEIGHTS)).export(format="onnx", imgsz=320, simplify=True, opset=17)
    print(f"Saved {path}")
