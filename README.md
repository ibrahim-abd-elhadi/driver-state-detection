# Driver State Detection with YOLO11

A computer-vision model that watches the driver through an in-cabin camera and flags unsafe behavior in real time. It detects four states:

| Class | Meaning |
|---|---|
| `Distracted` | Driver's attention is off the road |
| `Drowsy` | Signs of sleepiness such as closed eyes or yawning |
| `SafeDriving` | Driver is attentive with hands on the wheel |
| `Smartphone` | Driver is holding or using a phone |

The model is a fine-tuned **YOLO11n** (2.6M parameters, 6.3 GFLOPs), small enough for real-time use on modest hardware. A **Streamlit** app runs it on uploaded photos and videos.

![Validation predictions](assets/val_predictions_smartphone_safe.jpg)

## Results

All numbers below come from the training logs in the notebook, measured on the validation split (917 images, 896 labeled objects).

**Shipped model (`weights/best.pt`, 10 epochs from the COCO-pretrained YOLO11n):**

| Class | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| All | 0.919 | 0.862 | **0.944** | **0.659** |
| Distracted | 0.819 | 0.567 | 0.837 | 0.565 |
| Drowsy | 0.975 | 0.988 | 0.992 | 0.676 |
| SafeDriving | 0.963 | 0.983 | 0.993 | 0.800 |
| Smartphone | 0.921 | 0.912 | 0.956 | 0.597 |

**Longer fine-tune (50 more epochs on top of the model above):**

| Class | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| All | 0.949 | 0.878 | **0.948** | **0.718** |
| Distracted | 0.931 | 0.594 | 0.841 | 0.611 |
| Drowsy | 0.989 | 0.990 | 0.993 | 0.755 |
| SafeDriving | 0.968 | 0.981 | 0.994 | 0.865 |
| Smartphone | 0.910 | 0.947 | 0.966 | 0.644 |

The fine-tune mostly improved box quality (mAP@0.5:0.95 from 0.659 to 0.718). Its weights were not saved with the project files, so the repo ships the 10-epoch model.

Inference speed on a Tesla T4 was about 1 ms per image at 320×320.

| Training curves (10 epochs) | Precision-recall curve (fine-tuned model) |
|---|---|
| ![Training curves](results/exp1_10_epochs/results.png) | ![PR curve](results/exp2_50_epochs_finetune/pr_curve.png) |

More plots, including confusion matrices for both runs, are in [`results/`](results/).

## Dataset

[DM sys dataset v19](https://universe.roboflow.com/dmd-test/dm-sys-dataset) from Roboflow Universe (CC BY 4.0), exported in YOLO format at 320×320.

- 21,498 images after Roboflow's own augmentation (flip, crop, rotation, shear, exposure, blur and noise)
- `Distracted` was the smallest class, so the training set was **oversampled to 4,000 Distracted images** with Albumentations (brightness and contrast, CLAHE, Gaussian noise, blur, gamma)

Final training label counts:

![Label distribution](results/exp1_10_epochs/train_label_distribution.jpg)

## How it works

1. Download the dataset from Roboflow (`notebooks/driver_state_yolo11_training.ipynb`).
2. Balance the `Distracted` class with offline augmentation.
3. Fine-tune YOLO11n at 320×320, batch 32, for 10 epochs (`configs/train_args_exp1.yaml` has every setting).
4. Continue training the best checkpoint for 50 epochs at batch 16.
5. Serve the model with Streamlit for photos and videos, or from the command line.
6. For video, smooth the per-frame predictions over time and raise an alert only when a risky state lasts (see below).
7. Export to ONNX for faster CPU inference without PyTorch.

### Video alerts: from frames to a driver state

A single frame can be wrong (motion blur, a hand passing the face), so alerting on every frame would be noisy. `driver_monitor.py` turns per-frame detections into a stable state:

1. Each frame becomes one label: the most confident detection, or `NoDriver` when nothing passes the confidence threshold.
2. The current state is the majority vote over the last 15 frames (0.5 s at 30 fps). On a tie it keeps the previous state, so the output doesn't flicker.
3. An alert fires once when `Drowsy`, `Smartphone` or `Distracted` has held for 2 seconds in a row (adjustable). A short glance at the phone does not trigger it.

The logic has unit tests in `tests/test_driver_monitor.py` (a single bad frame, short bursts, repeat alerts, invalid settings):

```bash
python -m pytest tests
```

### ONNX export and CPU speed

`export_onnx.py` exports the model to ONNX (opset 17, simplified), and `benchmark.py` times both versions on the same image through the same pre- and post-processing, after 20 warm-up runs, and checks that both predict the same class.

Measured with `python benchmark.py --image <test image> --runs 300` on a 4-vCPU Intel Xeon @ 2.30 GHz cloud machine (no GPU):

| Engine | Median latency | p95 latency | Throughput | Top class |
|---|---|---|---|---|
| PyTorch | 23.7 ms | 29.6 ms | 42 FPS | Drowsy |
| ONNX Runtime | 16.7 ms | 38.3 ms | 60 FPS | Drowsy |

ONNX Runtime was about 1.4× faster at the median, so the model runs in real time on a plain CPU. Timings are for one image and will differ on other hardware.

## Run it

```bash
git clone https://github.com/ibrahim-abd-elhadi/driver-state-detection.git
cd driver-state-detection
pip install -r requirements.txt
```

**Web app:**

```bash
streamlit run app.py
```

**Command line** (image, folder, video, or `0` for a webcam):

```bash
python predict.py --source path/to/image.jpg
python predict.py --source path/to/video.mp4 --save
python predict.py --source 0 --show
python predict.py --source path/to/video.mp4 --alerts   # prints e.g. "ALERT at 2.0 s: Drowsy for 2.0 s"
```

In the web app, a video upload shows the smoothed state under each frame and lists the alerts at the end.

**ONNX:**

```bash
python export_onnx.py                                   # writes weights/best.onnx
python predict.py --source path/to/image.jpg --weights weights/best.onnx
python benchmark.py --image path/to/image.jpg
```

**Retrain:** open the notebook in Google Colab with a GPU, set your own Roboflow key as the `ROBOFLOW_API_KEY` environment variable, and run the cells in order.

## Project structure

```
driver-state-detection/
├── app.py                 # Streamlit demo for photos and videos (with video alerts)
├── predict.py             # Command-line inference, --alerts for video
├── driver_monitor.py      # Temporal smoothing and alert logic
├── export_onnx.py         # Export to ONNX
├── benchmark.py           # PyTorch vs ONNX Runtime CPU latency
├── tests/                 # Unit tests for the alert logic
├── weights/best.pt        # Trained YOLO11n weights (5.4 MB)
├── weights/best.onnx      # ONNX export of the same weights
├── notebooks/             # Data download, balancing, training and evaluation
├── configs/               # Dataset config and full training arguments
├── results/               # Metrics CSV, curves and confusion matrices
└── assets/                # Sample predictions
```

## Limitations and next steps

- `Distracted` is the weakest class (recall 0.57 to 0.59), and the validation split has only 32 Distracted examples, so its scores are less stable than the others.
- The notebook also contains a step that oversamples Distracted in the validation folder. The evaluation logs still report 917 images with 32 Distracted, so the numbers above come from the original split. For future runs, the validation and test sets should stay untouched.
- The alert thresholds (15-frame window, 2 seconds) are sensible defaults, not tuned on real driving footage.
- Next steps: evaluate on the held-out test split, tune the alert thresholds on real in-car video, and try TensorRT or INT8 quantization for an embedded device.

## Team

Built as a team project during NTI training (Team 3, December 2025):

- Mohamed Fathy Mohamed Ali (team leader)
- Ibrahim Ahmed Abd-Elhady
- Mohamed Elsayed Abdelatif Elashry
- Mohamed Abdouh Aamer

The original team repository is [MohamedFBasha/Driver-State](https://github.com/MohamedFBasha/Driver-State).

## Acknowledgments

- [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics)
- [DM sys dataset](https://universe.roboflow.com/dmd-test/dm-sys-dataset) by a Roboflow Universe user, CC BY 4.0
