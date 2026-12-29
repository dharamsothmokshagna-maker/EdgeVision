
# 🚦 EdgeVision — AI-Powered Traffic Analytics

**Computer Vision | Object Detection | Multi-Object Tracking | Traffic Analytics**

EdgeVision is a computer vision-based traffic analytics system that detects, tracks, and counts vehicles from recorded traffic videos. It combines YOLO11s, ByteTrack, and OpenCV to analyse vehicle movement and generate traffic statistics through an interactive Streamlit dashboard.

---

## 📌 Project Overview

Monitoring vehicle movement manually is time-consuming and difficult to scale.

EdgeVision explores how computer vision can automate parts of this process by:

- Detecting vehicles in traffic footage.
- Tracking vehicles across consecutive video frames.
- Counting vehicles crossing a virtual detection line.
- Analysing vehicle categories and movement direction.
- Generating structured analytics for visualisation.

The system processes recorded traffic videos and presents the results in a dashboard.

## 🎯 Key Capabilities

| Feature | Implementation |
|---|---|
| Vehicle Detection | YOLO11s |
| Object Tracking | ByteTrack |
| Video Processing | OpenCV |
| Vehicle Counting | Virtual line-crossing logic |
| Vehicle Categories | Car, motorcycle, bus, truck |
| Analytics | Python and Pandas |
| Visualisation | Streamlit and Plotly |
| Evaluation | Comparison with manually verified counts |

## 🧠 System Architecture

```mermaid
flowchart TD
    A[Traffic Video Input] --> B[OpenCV Frame Processing]
    B --> C[YOLO11s Vehicle Detection]
    C --> D[ByteTrack Object Tracking]
    D --> E[Vehicle Classification]
    E --> F[Virtual Line Crossing]
    F --> G[Vehicle Counting]
    G --> H[CSV Analytics]
    H --> I[Streamlit Dashboard]
```

## ⚙️ How It Works

**1. Video Processing**

OpenCV reads the traffic video frame by frame and prepares frames for detection.

**2. Vehicle Detection**

A pretrained YOLO11s model identifies vehicle objects and generates bounding boxes.

**3. Multi-Object Tracking**

ByteTrack associates detections across frames and assigns tracking IDs to help maintain object identities.

**4. Vehicle Counting**

A virtual line is placed across the road. The system checks vehicle positions across consecutive frames to identify line crossings and count vehicles.

**5. Analytics Generation**

Vehicle counts and movement statistics are stored in CSV files using Pandas.

**6. Dashboard Visualisation**

Streamlit and Plotly display vehicle statistics, category distribution, movement information, and evaluation results.

---

## 📊 Experimental Evaluation

Tested on a manually verified traffic video.

| Vehicle Category | Actual | Predicted |
|---|---:|---:|
| Car | 11 | 11 |
| Motorcycle | 19 | 7 |
| Bus | 0 | 0 |
| Truck | 0 | 0 |
| **Total** | **30** | **18** |

### Evaluation Summary

| Metric | Result |
|---|---:|
| Actual Vehicles | 30 |
| Predicted Vehicles | 18 |
| Absolute Count Error | 12 |
| Count Agreement | 60% |

Count agreement is calculated as:

`(1 - Sum of absolute per-class count errors / Actual total) × 100`

**Observation:** Car counting matched the manually verified count in this test. Motorcycle counting remains a limitation, particularly when motorcycles travel close together or become partially occluded.

This is a count-level evaluation, not a substitute for detection precision, recall, or tracking metrics.

---

## 🖥️ Technology Stack

- **Programming:** Python
- **Detection:** Ultralytics YOLO11s
- **Tracking:** ByteTrack
- **Computer Vision:** OpenCV
- **Data Processing:** Pandas
- **Dashboard:** Streamlit
- **Visualisation:** Plotly

## 📁 Project Structure

```text
EdgeVision/
│
├── videos/
│   ├── traffic.mp4
│   └── traffic_test2.mp4
│
├── outputs/
│   ├── traffic_analytics.csv
│   └── traffic_test2_analytics.csv
│
├── main.py
├── yolo_detection.py
├── tracking.py
├── analytics.py
├── line_counter.py
├── dashboard.py
├── custom_tracker.yaml
├── ground_truth.csv
├── ground_truth_test2.csv
├── evaluation.py
├── evaluation_test2.py
├── requirements.txt
└── README.md
```

## 🚀 Installation and Execution

### Prerequisites

- Python 3.10 or later
- Git
- A computer capable of running CPU-based inference

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd EdgeVision
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Add traffic videos

Place your traffic video files inside the `videos/` folder and update the video path in the processing script when required.

### 6. Run traffic analytics

```bash
python line_counter.py
```

### 7. Launch the dashboard

```bash
streamlit run dashboard.py
```

Open the local Streamlit URL displayed in the terminal.

---

## ⚠️ Limitations

- Motorcycle undercounting occurs during close-proximity movement and occlusion.
- Tracking IDs may become fragmented when objects disappear behind other vehicles.
- Processing speed is limited by CPU inference.
- Traffic density is based on a simple vehicle-count threshold, not a validated traffic-flow model.
- A video-specific class correction is used for the tested footage and should not be treated as a general classification solution.
- Evaluation currently covers a limited number of manually verified videos.

## 🔭 Future Improvements

- Improve tracking robustness during occlusion.
- Evaluate on a larger and more diverse traffic dataset.
- Add vehicle speed estimation.
- Support live camera feeds.
- Improve inference speed using GPU acceleration.
- Introduce standard detection and tracking evaluation metrics.

---

## 👨‍💻 Project Information

**Project:** EdgeVision — AI-Powered Traffic Analytics

**Domain:** Machine Learning / Computer Vision

**Project Type:** End-to-end computer vision prototype

**Model:** Pretrained YOLO11s

**Tracking Algorithm:** ByteTrack

**Execution:** CPU-based video processing

**Note:** The YOLO11s model is pretrained; this project focuses on integrating detection, tracking, vehicle-counting logic, analytics, and dashboard visualisation. The model was not trained from scratch.

