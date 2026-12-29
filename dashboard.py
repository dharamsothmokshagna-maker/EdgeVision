
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

# ==========================================
# 1. CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="EdgeVision | AI Traffic Intelligence",
    page_icon="🚦",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"

ANALYTICS_FILE = OUTPUT_DIR / "traffic_test2_analytics.csv"
GROUND_TRUTH_FILE = BASE_DIR / "ground_truth_test2.csv"

# Duration of the test video in seconds
VIDEO_DURATION_SECONDS = 14.0


# ==========================================
# 2. CUSTOM STYLING
# ==========================================

st.markdown("""
<style>
    .stApp {
        background-color: #0b1220;
        color: #e5e7eb;
    }

    [data-testid="stMetric"] {
        background-color: #151f30;
        border: 1px solid #26364b;
        padding: 18px;
        border-radius: 12px;
    }

    .section-title {
        font-size: 21px;
        font-weight: 600;
        color: #e5e7eb;
        margin-top: 20px;
        margin-bottom: 12px;
    }

    .info-card {
        background-color: #151f30;
        border: 1px solid #26364b;
        padding: 16px;
        border-radius: 12px;
        margin-bottom: 10px;
    }

    .small-label {
        color: #94a3b8;
        font-size: 13px;
    }

    .status {
        color: #fbbf24;
        font-weight: 600;
    }

    footer {
        visibility: hidden;
    }
</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. DATA LOADING
# ==========================================

@st.cache_data
def load_analytics():

    if not ANALYTICS_FILE.exists():
        return None

    df = pd.read_csv(ANALYTICS_FILE)

    if not {"Metric", "Value"}.issubset(df.columns):
        return None

    return dict(zip(df["Metric"], df["Value"]))


@st.cache_data
def load_ground_truth():

    if not GROUND_TRUTH_FILE.exists():
        return None

    df = pd.read_csv(GROUND_TRUTH_FILE)

    if not {"Vehicle Type", "Actual Count"}.issubset(df.columns):
        return None

    return dict(zip(
        df["Vehicle Type"].str.lower(),
        df["Actual Count"]
    ))


metrics = load_analytics()
ground_truth = load_ground_truth()


# ==========================================
# 4. HEADER
# ==========================================

st.title("🚦 EdgeVision")

st.markdown(
    "### AI-Powered Traffic Intelligence System"
)

st.caption(
    "Computer Vision | Vehicle Detection | Multi-Object Tracking | Traffic Analytics"
)

st.divider()

if metrics is None:
    st.error(
        "Analytics file not found or has an invalid format. "
        "Run line_counter.py first."
    )
    st.stop()


def number(key):
    try:
        return int(float(metrics.get(key, 0)))
    except (ValueError, TypeError):
        return 0


cars = number("Cars")
motorcycles = number("Motorcycles")
buses = number("Buses")
trucks = number("Trucks")

total = number("Total Vehicles")
up = number("Upward Movement")
down = number("Downward Movement")

density = str(metrics.get("Traffic Density", "N/A"))

try:
    processing_time = float(
        metrics.get("Processing Time (seconds)", 0)
    )
except (ValueError, TypeError):
    processing_time = 0.0


# ==========================================
# 5. SYSTEM INFORMATION
# ==========================================

st.markdown(
    '<div class="section-title">System Configuration</div>',
    unsafe_allow_html=True
)

info1, info2, info3, info4 = st.columns(4)

info1.metric("Detection Model", "YOLO11s")
info2.metric("Tracking Algorithm", "ByteTrack")
info3.metric("Inference Device", "CPU")
info4.metric("Interface", "Streamlit")


# ==========================================
# 6. TRAFFIC OVERVIEW
# ==========================================

st.markdown(
    '<div class="section-title">Vehicle Detection Summary</div>',
    unsafe_allow_html=True
)

c1, c2, c3, c4, c5 = st.columns(5)

c1.metric("Total Vehicles", total)
c2.metric("Cars", cars)
c3.metric("Motorcycles", motorcycles)
c4.metric("Buses", buses)
c5.metric("Trucks", trucks)


# ==========================================
# 7. VEHICLE DISTRIBUTION
# ==========================================

st.markdown(
    '<div class="section-title">Vehicle Classification Analysis</div>',
    unsafe_allow_html=True
)

vehicle_data = pd.DataFrame({
    "Vehicle": [
        "Cars",
        "Motorcycles",
        "Buses",
        "Trucks"
    ],
    "Count": [
        cars,
        motorcycles,
        buses,
        trucks
    ]
})

left, right = st.columns(2)

with left:

    st.markdown("#### Vehicle Count")

    fig_bar = px.bar(
        vehicle_data,
        x="Vehicle",
        y="Count",
        text="Count",
        template="plotly_dark"
    )

    fig_bar.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        margin=dict(l=10, r=10, t=20, b=10)
    )

    st.plotly_chart(
        fig_bar,
        use_container_width=True
    )


with right:

    st.markdown("#### Vehicle Distribution")

    nonzero = vehicle_data[
        vehicle_data["Count"] > 0
    ]

    if not nonzero.empty:

        fig_pie = px.pie(
            nonzero,
            names="Vehicle",
            values="Count",
            hole=0.55,
            template="plotly_dark"
        )

        fig_pie.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=10, r=10, t=20, b=10)
        )

        st.plotly_chart(
            fig_pie,
            use_container_width=True
        )

    else:
        st.info("No vehicle detections available.")


# ==========================================
# 8. TRAFFIC MOVEMENT
# ==========================================

st.divider()

st.markdown(
    '<div class="section-title">Directional Traffic Analysis</div>',
    unsafe_allow_html=True
)

move1, move2, move3 = st.columns(3)

move1.metric("Upward Crossings", up)
move2.metric("Downward Crossings", down)
move3.metric("Total Directional Crossings", up + down)

movement_data = pd.DataFrame({
    "Direction": ["Upward", "Downward"],
    "Crossings": [up, down]
})

fig_movement = px.bar(
    movement_data,
    x="Direction",
    y="Crossings",
    text="Crossings",
    template="plotly_dark"
)

fig_movement.update_layout(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    showlegend=False
)

st.plotly_chart(
    fig_movement,
    use_container_width=True
)


# ==========================================
# 9. GROUND-TRUTH EVALUATION
# ==========================================

st.divider()

st.markdown(
    '<div class="section-title">Model Count Evaluation</div>',
    unsafe_allow_html=True
)

if ground_truth is not None:

    evaluation_rows = []

    predictions = {
        "car": cars,
        "motorcycle": motorcycles,
        "bus": buses,
        "truck": trucks
    }

    for vehicle in predictions:

        actual = int(ground_truth.get(vehicle, 0))
        predicted = predictions[vehicle]

        error = abs(actual - predicted)

        if actual > 0:
            agreement = max(
                0,
                (1 - error / actual) * 100
            )
        else:
            agreement = 100 if predicted == 0 else 0

        evaluation_rows.append({
            "Vehicle": vehicle.title(),
            "Actual": actual,
            "Predicted": predicted,
            "Absolute Error": error,
            "Count Agreement (%)": round(agreement, 2)
        })

    evaluation_df = pd.DataFrame(evaluation_rows)

    actual_total = evaluation_df["Actual"].sum()
    predicted_total = evaluation_df["Predicted"].sum()

    total_error = (
        evaluation_df["Absolute Error"].sum()
    )

    overall_agreement = (
        max(0, (1 - total_error / actual_total) * 100)
        if actual_total > 0 else 0
    )

    ev1, ev2, ev3 = st.columns(3)

    ev1.metric("Actual Vehicles", actual_total)
    ev2.metric("Predicted Vehicles", predicted_total)

    ev3.metric(
        "Count Agreement",
        f"{overall_agreement:.2f}%"
    )

    st.dataframe(
        evaluation_df,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Count agreement is based on absolute per-class count error. "
        "It is not detection precision, recall or tracking accuracy."
    )

else:

    st.warning(
        "Ground-truth file not found. Evaluation is unavailable."
    )


# ==========================================
# 10. PROCESSING PERFORMANCE
# ==========================================

st.divider()

st.markdown(
    '<div class="section-title">Processing Performance</div>',
    unsafe_allow_html=True
)

if processing_time > 0:

    processing_ratio = (
        processing_time / VIDEO_DURATION_SECONDS
    )

    p1, p2, p3 = st.columns(3)

    p1.metric(
        "Video Duration",
        f"{VIDEO_DURATION_SECONDS:.0f} seconds"
    )

    p2.metric(
        "Processing Time",
        f"{processing_time:.2f} seconds"
    )

    p3.metric(
        "Processing Ratio",
        f"{processing_ratio:.2f}x"
    )

    st.caption(
        f"A {VIDEO_DURATION_SECONDS:.0f}-second traffic video "
        f"took {processing_time:.2f} seconds to process using CPU inference. "
        "This is offline video processing, not real-time performance."
    )

else:

    st.warning(
        "Processing time is unavailable. Run line_counter.py first."
    )


# ==========================================
# 11. TRAFFIC DENSITY
# ==========================================

st.divider()

st.markdown(
    '<div class="section-title">Traffic Density Indicator</div>',
    unsafe_allow_html=True
)

if density.upper() == "HIGH":

    st.error("HIGH — Visible vehicle count exceeds 15")

elif density.upper() == "MEDIUM":

    st.warning("MEDIUM — Visible vehicle count is between 6 and 15")

elif density.upper() == "LOW":

    st.success("LOW — Visible vehicle count is 5 or fewer")

else:

    st.info("Traffic density unavailable.")

st.caption(
    "This is a simple visible-vehicle-count heuristic, "
    "not a validated road congestion measurement."
)


# ==========================================
# 12. AI PROCESSING PIPELINE
# ==========================================

st.divider()

st.markdown(
    '<div class="section-title">AI Processing Pipeline</div>',
    unsafe_allow_html=True
)

pipeline = [
    ("01", "Video Input", "Traffic video loaded using OpenCV"),
    ("02", "Object Detection", "YOLO11s detects vehicle objects"),
    ("03", "Object Tracking", "ByteTrack associates objects across frames"),
    ("04", "Line Crossing", "Vehicle movement is counted using tracking IDs"),
    ("05", "Analytics", "Vehicle counts and directions are exported to CSV"),
    ("06", "Visualization", "Streamlit presents traffic analytics")
]

for step, title, description in pipeline:

    st.markdown(
        f"""
        <div class="info-card">
            <span class="small-label">STEP {step}</span>
            <br>
            <strong>{title}</strong>
            <br>
            <span class="small-label">{description}</span>
        </div>
        """,
        unsafe_allow_html=True
    )


# ==========================================
# 13. LIMITATIONS
# ==========================================

st.divider()

with st.expander("Known Limitations and Development Notes"):

    st.markdown("""
    - Motorcycle tracking can lose IDs during overlapping and
      side-by-side movement.
    - Vehicle counting accuracy varies between traffic videos.
    - CPU inference is slower than real-time playback.
    - Traffic density is based on a simple vehicle-count heuristic.
    - The current test configuration includes a video-specific
      truck-to-car classification correction.
    - Ground-truth counts are manually verified reference values.
    """)


# ==========================================
# 14. FOOTER
# ==========================================

st.divider()

st.caption(
    "EdgeVision | AI-Powered Traffic Intelligence | "
    "Computer Vision Portfolio Project"
)
