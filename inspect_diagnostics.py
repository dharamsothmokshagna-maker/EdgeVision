
import pandas as pd
from pathlib import Path

file_path = Path("outputs/tracking_diagnostics_test2.csv")

df = pd.read_csv(file_path)

# Show only vehicle crossing events
crossings = df[
    df["Event"].isin(["COUNT_UP", "COUNT_DOWN"])
]

print("\n========== CROSSING EVENTS ==========\n")

print(
    crossings[
        [
            "Frame",
            "Track_ID",
            "Final_Class",
            "Event",
            "Counted"
        ]
    ].to_string(index=False)
)

print("\n========== SUMMARY ==========\n")

print("Total crossing events:", len(crossings))

print("\nCrossings by class:")
print(crossings["Final_Class"].value_counts())

print("\nUnique tracking IDs:")
print(crossings["Track_ID"].nunique())

print("\nRepeated tracking IDs:")
print(
    crossings[
        crossings.duplicated(
            subset=["Track_ID"],
            keep=False
        )
    ][
        ["Frame", "Track_ID", "Final_Class", "Event"]
    ].to_string(index=False)
)
