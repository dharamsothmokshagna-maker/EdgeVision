
import os
import pandas as pd

# ======================================
# 1. FILE PATHS
# ======================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

GROUND_TRUTH_PATH = os.path.join(
    BASE_DIR, "ground_truth.csv"
)

PREDICTION_PATH = os.path.join(
    BASE_DIR, "outputs", "traffic_analytics.csv"
)

# ======================================
# 2. CHECK FILES
# ======================================

if not os.path.exists(GROUND_TRUTH_PATH):
    raise FileNotFoundError("ground_truth.csv not found!")

if not os.path.exists(PREDICTION_PATH):
    raise FileNotFoundError("traffic_analytics.csv not found!")

# ======================================
# 3. LOAD DATA
# ======================================

actual_df = pd.read_csv(GROUND_TRUTH_PATH)
predicted_df = pd.read_csv(PREDICTION_PATH)

actual_df["Vehicle Type"] = (
    actual_df["Vehicle Type"].str.lower().str.strip()
)

# Explicit mapping avoids incorrect plural conversion
name_map = {
    "Cars": "car",
    "Motorcycles": "motorcycle",
    "Buses": "bus",
    "Trucks": "truck"
}

predicted_df["Vehicle Type"] = (
    predicted_df["Metric"].map(name_map)
)

predicted_df = predicted_df.dropna(
    subset=["Vehicle Type"]
)

# ======================================
# 4. PREPARE COMPARISON
# ======================================

actual_counts = (
    actual_df.set_index("Vehicle Type")["Actual Count"]
)

predicted_counts = (
    predicted_df.set_index("Vehicle Type")["Value"]
)

vehicle_types = ["car", "motorcycle", "bus", "truck"]

results = []

for vehicle in vehicle_types:

    actual = int(actual_counts.get(vehicle, 0))
    predicted = int(predicted_counts.get(vehicle, 0))

    missed = max(actual - predicted, 0)
    excess = max(predicted - actual, 0)
    absolute_error = abs(actual - predicted)

    if actual > 0:
        agreement = max(
            0,
            (1 - absolute_error / actual) * 100
        )
    elif predicted == 0:
        agreement = None
    else:
        agreement = 0

    results.append({
        "Vehicle": vehicle,
        "Actual": actual,
        "Predicted": predicted,
        "Missed": missed,
        "Excess": excess,
        "Absolute Error": absolute_error,
        "Count Agreement (%)": agreement
    })

# ======================================
# 5. DISPLAY RESULTS
# ======================================

results_df = pd.DataFrame(results)

print("\n========== EDGEVISION EVALUATION ==========\n")

print(
    results_df.to_string(
        index=False,
        na_rep="N/A"
    )
)

actual_total = results_df["Actual"].sum()
predicted_total = results_df["Predicted"].sum()

total_missed = results_df["Missed"].sum()
total_excess = results_df["Excess"].sum()

total_absolute_error = (
    results_df["Absolute Error"].sum()
)

if actual_total > 0:
    absolute_count_error = (
        total_absolute_error / actual_total
    ) * 100
else:
    absolute_count_error = 0

if actual_total > 0:
    net_count_error = (
        abs(actual_total - predicted_total) / actual_total
    ) * 100
else:
    net_count_error = 0

print("\n========== SUMMARY ==========")

print("Actual Total:", actual_total)
print("Predicted Total:", predicted_total)

print("Missed Vehicles:", total_missed)
print("Excess Counts:", total_excess)

print(
    "Absolute Count Error (%):",
    round(absolute_count_error, 2)
)

print(
    "Net Total Count Error (%):",
    round(net_count_error, 2)
)

print("\nEvaluation completed!")
