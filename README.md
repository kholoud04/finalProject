# Video Object Detection and Tracking

Detects, tracks and counts people and vehicles in video using YOLO26n and BoT-SORT. It runs from the command line or a Streamlit interface.

**Classes:** person, bicycle, car, motorcycle, bus, truck

## Features
- Unique object counting, movement direction and trajectories
- Region of interest with dwell time, and line crossing
- Annotated video, CSV results and a performance report for each run
- Sequential (`main.py`) and multithreaded (`main_threaded.py`) versions

## Setup
Developed on WSL2 Ubuntu with Python 3.12 and an NVIDIA RTX 2050 (4 GB).

~~~bash
pip install -r requirements.txt
~~~

The interface also needs `ffmpeg` to play result videos. Datasets are not included in the repository.

## Usage
~~~bash
# Command line
python main.py --source video.mp4 --model yolo26n_fp16.onnx --save-video

# Faster version for recorded video
python main_threaded.py --source video.mp4 --model yolo26n_fp16.onnx --save-video

# Interface
streamlit run gui/app.py

# Tests
python algorithms/test_tracker.py
python algorithms/test_algorithms.py
~~~

Default settings are in `configs/default.yaml`; command-line options override them. Optional: `--roi X1 Y1 X2 Y2` and `--line X1 Y1 X2 Y2`.

## Project Structure
| Path | Content |
|---|---|
| `algorithms/` | IoU, NMS, AP and a SORT-style tracker written from scratch, with tests |
| `benchmarks/` | Model export, speed and accuracy tests, failure analysis |
| `configs/` | Default settings |
| `datasets/` | Dataset preparation and validation |
| `docs/` | One report per module (M1 to M10) |
| `gui/` | Streamlit interface |
| `training/` | Training and evaluation |

## Main Results
| Topic | Result |
|---|---|
| Fine-tuned YOLO26n (test set) | 56.76% mAP@50, 38.72% mAP@50-95 |
| ONNX FP16 vs PyTorch | 1.28x faster, almost the same accuracy |
| Multithreading (2688x1512 video) | 47.35 s to 30.95 s, same object counts |
| Image size 640 to 960 | Recall 19.15% to 29.72%, precision 88.32% to 85.95% |

The application uses the pretrained YOLO26n, because the fine-tuned model scored lower on validation data and was weak on aerial video.

## Limitations
- Small, distant and hidden objects are often missed.
- An object that gets a new ID can be counted twice.
- The ONNX models only accept a 640-pixel input.