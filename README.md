# EdgeVision – AI-Powered Traffic Analytics

An AI-powered computer vision project that detects, tracks, and analyzes vehicles in traffic videos using YOLO11 and ByteTrack. It provides vehicle-counting analytics, traffic movement information, model evaluation, and an interactive Streamlit dashboard.

## Project Overview

EdgeVision uses object detection and multi-object tracking to analyze traffic footage and extract useful vehicle statistics.

The project focuses on:

- Detecting cars, motorcycles, buses, and trucks.
- Tracking detected vehicles across video frames.
- Counting vehicles crossing a virtual line.
- Analyzing vehicle counts by category.
- Evaluating predicted counts against manually prepared ground-truth data.
- Visualizing traffic analytics through an interactive dashboard.

**Important:** This is a CPU-based offline prototype, not a real-time traffic monitoring system.

## Key Features

### 1. Vehicle Detection
- Uses pretrained YOLO11s for vehicle detection.
- Identifies supported vehicle categories.
- Draws bounding boxes and class labels around detected vehicles.

### 2. Vehicle Tracking
- Uses ByteTrack for multi-object tracking.
- Assigns tracking IDs to detected vehicles.
- Maintains vehicle identities across consecutive frames where possible.

### 3. Vehicle Counting
- Implements virtual-line crossing detection.
- Counts vehicles crossing the configured counting line.
- Maintains category-wise vehicle counts.

### 4. Traffic Analytics
- Calculates vehicle counts by category.
- Exports analytics to CSV files.
- Provides a basic traffic-density classification using visible vehicle counts.

### 5. Model Evaluation
- Compares predicted vehicle counts against manually prepared ground-truth counts.
- Calculates absolute counting errors.
- Displays count agreement for evaluation.

### 6. Interactive Dashboard
- Built using Streamlit and Plotly.
- Displays vehicle-count statistics and charts.
- Presents model evaluation results.
- Shows traffic movement and processing information.

## System Architecture

```mermaid
flowchart TD
    A[Traffic Video Input] --> B[Frame Extraction]
    B --> C[YOLO11s Vehicle Detection]
    C --> D[ByteTrack Object Tracking]
    D --> E[Virtual Line Crossing]
    E --> F[Vehicle Counting]
    F --> G[Traffic Analytics]
    G --> H[CSV Export]
    H --> I[Streamlit Dashboard]
    G --> J[Ground Truth Comparison]
    J --> I
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Object Detection | YOLO11s |
| Object Tracking | ByteTrack |
| Computer Vision | OpenCV |
| Data Processing | Pandas |
| Dashboard | Streamlit |
| Data Visualization | Plotly |
| Configuration | YAML |
| Version Control | Git and GitHub |

## Project Workflow

1. Load traffic video footage.
2. Extract video frames using OpenCV.
3. Detect vehicles using pretrained YOLO11s.
4. Track detected objects using ByteTrack.
5. Identify vehicles crossing the virtual counting line.
6. Calculate vehicle counts by category.
7. Export analytics to CSV files.
8. Compare predictions with ground-truth counts.
9. Visualize results through the Streamlit dashboard.

## Model Evaluation

The project was evaluated using manually prepared ground-truth vehicle counts.

### Test Video 2

| Vehicle Category | Actual Count | Predicted Count | Absolute Error |
|---|---:|---:|---:|
| Cars | 11 | 11 | 0 |
| Motorcycles | 19 | 7 | 12 |
| Buses | 0 | 0 | 0 |
| Trucks | 0 | 0 | 0 |
| **Total** | **30** | **18** | **12** |

### Count Agreement

The project uses the following count-agreement metric:

$$
\text{Agreement} =
\left(1-\frac{\text{Total Absolute Error}}{\text{Actual Total Count}}\right)\times100
$$

For Test Video 2:

$$
=\left(1-\frac{12}{30}\right)\times100
=60\%
$$

This metric measures agreement between predicted and actual category-wise counts. It is not the same as detection precision, recall, or tracking accuracy.

## Processing Performance

| Metric | Test Video 2 |
|---|---:|
| Video Duration | 14 seconds |
| Processing Time | 207.74 seconds |
| Processing Ratio | Approximately 14.84× video duration |
| Hardware | Intel UHD Graphics |
| Inference | CPU-based |

Processing performance is hardware-dependent. The current implementation processes footage offline and should not be described as real-time.

## Dashboard Preview

### Vehicle Detection and Analytics

![Dashboard Overview](screenshots/dashboard-overview.png)

### Model Count Evaluation

![Model Evaluation](screenshots/model-evaluation.png)

### AI Processing Pipeline

![Processing Pipeline](screenshots/processing-pipeline.png)

## Project Structure

```text
EdgeVision/
│
├── outputs/
│   ├── traffic_analytics.csv
│   └── traffic_test2_analytics.csv
│
├── screenshots/
│   ├── dashboard-overview.png
│   ├── model-evaluation.png
│   └── processing-pipeline.png
│
├── videos/                 # Local input videos (not uploaded)
│
├── analytics.py            # Vehicle analytics
├── custom_tracker.yaml     # ByteTrack configuration
├── dashboard.py            # Streamlit dashboard
├── evaluation.py           # Model evaluation
├── evaluation_test2.py     # Second test evaluation
├── ground_truth.csv        # Ground-truth data
├── ground_truth_test2.csv  # Second test ground truth
├── inspect_diagnostics.py  # Tracking diagnostics
├── line_counter.py         # Virtual line counting
├── main.py                 # Main application
├── tracking.py             # Vehicle tracking
├── yolo_detection.py       # YOLO vehicle detection
├── requirements.txt        # Python dependencies
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/dharamsothmokshagna-maker/EdgeVision.git
cd EdgeVision
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Virtual Environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Add Input Videos

Place your traffic video files inside the local `videos/` directory.

The video files are excluded from this GitHub repository, so users must provide their own input footage.

### 6. Run the Application

Run the main Python application:

```bash
python main.py
```

Launch the analytics dashboard:

```bash
streamlit run dashboard.py
```

Open the local Streamlit URL displayed in your terminal, usually:

```text
http://localhost:8501
```

## Limitations

- The system uses a pretrained YOLO11s model rather than a model trained from scratch.
- CPU inference results in slow offline processing.
- Motorcycle counting can be affected by occlusion, overlapping vehicles, and tracking ID fragmentation.
- The second test video showed a significant motorcycle undercount.
- Ground-truth counts were prepared manually.
- The traffic-density classification is a simple vehicle-count heuristic and is not validated against actual road congestion.
- A video-specific truck-to-car class correction was used during testing and is not a general-purpose vehicle classification solution.
- The current implementation is a prototype and is not validated for deployment in real-world traffic infrastructure.

## Future Improvements

- Improve motorcycle detection and tracking under occlusion.
- Evaluate the system on more traffic videos and diverse road conditions.
- Improve counting accuracy and tracking consistency.
- Explore GPU acceleration for faster inference.
- Develop more robust traffic-density estimation.
- Extend evaluation with detection and tracking metrics.

## Project Information

**Project Name:** EdgeVision – AI-Powered Traffic Analytics

**Domain:** Machine Learning / Computer Vision

**Developer:** Dharamsoth Mokshagna

**GitHub Repository:**  
https://github.com/dharamsothmokshagna-maker/EdgeVision

**License:** For educational and portfolio purposes.