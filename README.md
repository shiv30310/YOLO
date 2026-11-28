# License Plate Recognition with YOLOv8 and EasyOCR

A two-stage computer vision pipeline that **finds** license plates in vehicle images with YOLOv8, then **reads** the plate text with EasyOCR. Built as a course project at Lakehead University.

![Pipeline overview](images/pipeline-overview.png)

## Table of Contents

- [Overview](#overview)
- [How It Works](#how-it-works)
- [Dataset](#dataset)
- [Model Choice](#model-choice)
- [Installation](#installation)
- [Usage](#usage)
- [Results](#results)
- [Challenges and Solutions](#challenges-and-solutions)
- [Project Structure](#project-structure)
- [Limitations and Future Work](#limitations-and-future-work)
- [Authors](#authors)
- [Acknowledgements](#acknowledgements)

## Overview

The system takes a photo of a vehicle and returns the plate number. It has two tasks:

1. **Detection:** locate the license plate and draw a bounding box (YOLOv8).
2. **Recognition:** crop the plate and extract its letters and digits (EasyOCR).

Real-world uses include traffic analysis, toll collection, security and access control, parking management, and law-enforcement support.

![Sample detection](images/sample-detection.png)

## How It Works

```mermaid
flowchart LR
    A[Input image] --> B[YOLOv8 plate detector]
    B -->|bounding box| C[Crop plate region]
    C --> D[Grayscale and pre-processing]
    D --> E[EasyOCR]
    E --> F[Plate text, for example GRA0543]
```

1. **Detect:** YOLOv8 processes the whole image in a single pass. It splits the image into a grid, and each cell predicts a box and a confidence score.
2. **Crop:** the box coordinates `(x_min, y_min, x_max, y_max)` are used to cut out the plate.
3. **Clean up:** the crop is converted to grayscale to help the OCR step.
4. **Read:** EasyOCR returns the characters. Only `0-9` and `A-Z` are allowed, and results below 0.1 confidence are dropped.

### YOLO architecture

YOLO is a single-stage detector. It is fast enough for real-time use such as traffic cameras.

![YOLO architecture](images/yolo-architecture.png)

## Dataset

| Property | Value |
|---|---|
| Name | ALPR YOLOv8, version 4 |
| Source | [Roboflow Universe, ppmg-burgas/alpr-yolov8](https://universe.roboflow.com/ppmg-burgas/alpr-yolov8/dataset/4) |
| Images | 675 |
| Classes | 1 (`License-Plates`) |
| Annotation format | YOLOv8 |
| Pre-processing | Auto-orient, resize to 640x640 (stretch) |
| Augmentation | None applied in the export |
| License | CC BY 4.0 |

Dataset configuration (`data.yaml`):

```yaml
train: ../train/images
val: ../valid/images
test: ../test/images

nc: 1
names: ['License-Plates']
```

## Model Choice

YOLOv8 (nano variant, `yolov8n.pt`) was chosen for its speed and its good accuracy on real-time detection tasks. It was compared against other detector families:

![Detector comparison](images/model-comparison.png)

## Installation

**Requirements:** Python 3.8 or later.

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

# optional but recommended
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
pip install pytesseract easyocr ipyplot faker
```

EasyOCR downloads its language models on first run. See the [EasyOCR guide](https://github.com/JaidedAI/EasyOCR) if you need to configure it.

## Usage

Everything runs from the notebook `yolov8.ipynb`. The steps below mirror it.

### 1. Prepare the data

Download the dataset from Roboflow in **YOLOv8** format and place it like this:

```
datasets/
├── data.yaml
├── train/images, train/labels
├── valid/images, valid/labels
└── test/images,  test/labels
```

Make sure the paths in `datasets/data.yaml` match this layout.

### 2. Train

```python
from ultralytics import YOLO

model = YOLO('yolov8n.pt')
results = model.train(data='datasets/data.yaml', epochs=10, imgsz=640)
```

### 3. Validate

```python
trained_model = YOLO('runs/detect/train/weights/best.pt')
metrics = trained_model.val(data='datasets/data.yaml', imgsz=640)

print(metrics.box.map)    # mAP50-95
print(metrics.box.map50)  # mAP50
print(metrics.box.map75)  # mAP75
```

### 4. Detect and read plates

```python
from glob import glob

test_images = glob('datasets/test/images/*.jpg')
plate_numbers = fit(trained_model, test_images)
```

### 5. OCR

```python
def extract_ocr(image, reader):
    """Extract license plate text using EasyOCR."""
    ocr_result = reader.readtext(
        np.asarray(image),
        allowlist='0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'
    )
    return ''.join(item[1] for item in ocr_result if item[-1] > 0.1)
```

### Key functions

| Function | Purpose |
|---|---|
| `model.train(data, epochs, imgsz)` | Trains YOLOv8 |
| `model.val(data, imgsz)` | Computes precision, recall, mAP |
| `fit(model, dataset)` | Detects plates and extracts text for a list of images |
| `extract_n(source, coords)` | Crops the plate from a bounding box |
| `extract_ocr(image, reader)` | Runs EasyOCR on the cropped plate |

### Optional demo: plate lookup with mock data

The notebook includes a small demo that builds a fake table of plates with [Faker](https://faker.readthedocs.io/), flags a few as "active", and checks a detected plate against it. **All data in this demo is synthetic**. It only shows how the output could feed a database or alert system.

```python
df = generator(df, 100)          # 100 fake plates with Yes/No activity flag
plate_n = fit(trained_model, ['demo/4.jpeg'])
check_activity(df, plate_n[0][0])
```

## Results

### Training diagnostics

Generated by Ultralytics after training. It includes the confusion matrix, F1-confidence curve, and label distribution.

![Training diagnostics](images/training-diagnostics.png)

- **Confusion matrix (on validation):** 100 plates correctly detected, 27 false positives, 11 missed.
- **F1-confidence curve:** peaks at about **0.9 F1** around a confidence threshold of 0.42 to 0.5.

### Metrics during training

The first five epochs of `results.csv` show the model improving quickly. By epoch 4, precision was 0.98, recall was 0.79, and mAP50 was 0.90.

![Epoch metrics](images/epoch-metrics.png)

### Example predictions

The model draws a box with a confidence score. EasyOCR then reads the cropped plate.

![Prediction output](images/prediction-output.png)

## Challenges and Solutions

| Challenge | Solution |
|---|---|
| Blurry and low-resolution images hurt detection and OCR | Augmentation: resizing, rotation, flipping, noise, brightness changes |
| Lighting, weather, and camera angles changed results | Use a varied dataset: different times of day, weather, and angles |

## Project Structure

```
.
├── yolov8.ipynb          # Training, validation, detection, OCR, demo
├── data.yaml             # Dataset configuration
├── requirements.txt      # Python dependencies
├── README.md
├── README.dataset.txt    # Dataset notes from Roboflow
├── README.roboflow.txt   # Roboflow platform notes
└── images/               # Figures used in this README
```

## Limitations and Future Work

- Trained for only 10 epochs on 675 images. More data and training should improve recall.
- The one-class detector does not handle plate formats from different regions on its own. OCR errors are common on blurry or angled plates.
- Planned ideas: stronger augmentation, a larger YOLOv8 variant, plate-specific OCR, video and real-time stream support, and a real database lookup in place of the mock table.

## Authors

- Gulshan Soni
- Prathampreet Singh Bhatia

Lakehead University

## Acknowledgements

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [EasyOCR](https://github.com/JaidedAI/EasyOCR)
- [Roboflow](https://roboflow.com) and the ALPR YOLOv8 dataset (CC BY 4.0)
