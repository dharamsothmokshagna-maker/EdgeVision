
import csv
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

GROUND_TRUTH_PATH = os.path.join(
    BASE_DIR, "ground_truth_test2.csv"
)

PREDICTION_PATH = os.path.join(
    BASE_DIR, "outputs", "traffic_test2_analytics.csv"
)

vehicles = ["car", "motorcycle", "bus", "truck"]

# Read actual counts
actual_counts = {}

with open(GROUND_TRUTH_PATH, "r") as file:
    reader = csv.DictReader(file)

    for row in reader:
        actual_counts[row["Vehicle Type"].lower()] = int(
            row["Actual Count"]
        )

# Read predicted counts
predicted_counts = {}

name_map = {
    "Cars": "car",
    "Motorcycles": "motorcycle",
    "Buses": "bus",
    "Trucks": "truck"
}

with open(PREDICTION_PATH, "r") as file:
    reader = csv.DictReader(file)

    for row in reader:
        metric = row["Metric"]

        if metric in name_map:
            predicted_counts[name_map[metric]] = int(row["Value"])

# Calculate evaluation
actual_total = sum(actual_counts.get(v, 0) for v in vehicles)
predicted_total = sum(predicted_counts.get(v, 0) for v in vehicles)

total_missed = 0
total_excess = 0
absolute_errors = 0

print("\n========== EDGEVISION SECOND VIDEO EVALUATION ==========\n")

print(
    f"{'Vehicle':<12} {'Actual':<8} {'Predicted':<10} "
    f"{'Missed':<8} {'Excess':<8} {'Agreement (%)'}"
)

for vehicle in vehicles:

    actual = actual_counts.get(vehicle, 0)
    predicted = predicted_counts.get(vehicle, 0)

    missed = max(actual - predicted, 0)
    excess = max(predicted - actual, 0)

    error = abs(actual - predicted)

    agreement = (
        f"{100 - (error / actual * 100):.2f}"
        if actual > 0 else "N/A"
    )

    total_missed += missed
    total_excess += excess
    absolute_errors += error

    print(
        f"{vehicle:<12} {actual:<8} {predicted:<10} "
        f"{missed:<8} {excess:<8} {agreement}"
    )

absolute_error_percentage = (
    absolute_errors / actual_total * 100
    if actual_total > 0 else 0
)

net_error_percentage = (
    abs(actual_total - predicted_total) / actual_total * 100
    if actual_total > 0 else 0
)

print("\n================ SUMMARY ================")

print("Actual Total:", actual_total)
print("Predicted Total:", predicted_total)
print("Missed Vehicles:", total_missed)
print("Excess Counts:", total_excess)

print(
    "Absolute Count Error (%):",
    round(absolute_error_percentage, 2)
)

print(
    "Net Total Count Error (%):",
    round(net_error_percentage, 2)
)

print("\nSecond-video evaluation completed!")
