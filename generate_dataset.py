"""
generate_dataset.py
-------------------
Generates a realistic *synthetic* dataset of 1,000 students for the
Student Performance Prediction System.

Why synthetic? Real student records are private, so we simulate data with
sensible relationships (more study hours / attendance / previous marks ->
higher performance score) plus random noise, so the model has something
realistic to learn from. The random seed is fixed (42), so anyone running
this script gets exactly the same dataset.

Output: data/student_performance.csv
"""

import os

import numpy as np
import pandas as pd

# Fixed seed -> reproducible dataset
rng = np.random.default_rng(42)
N_STUDENTS = 1000

# A hidden "motivation" factor makes features correlate with each other,
# just like in real life (motivated students study more AND attend more).
motivation = rng.normal(0, 1, N_STUDENTS)

study_hours = np.clip(4.5 + 1.4 * motivation + rng.normal(0, 1.5, N_STUDENTS), 0.5, 10)
attendance = np.clip(76 + 9 * motivation + rng.normal(0, 11, N_STUDENTS), 40, 100)
previous_marks = np.clip(64 + 9 * motivation + rng.normal(0, 11, N_STUDENTS), 30, 98)
sleep_hours = np.clip(7.0 + rng.normal(0, 1.0, N_STUDENTS), 4.5, 9.5)
screen_time = np.clip(4.2 - 0.7 * motivation + rng.normal(0, 1.6, N_STUDENTS), 0.5, 10)
assignments = np.clip(72 + 12 * motivation + rng.normal(0, 15, N_STUDENTS), 10, 100)
extracurricular = rng.choice(["Yes", "No"], size=N_STUDENTS, p=[0.45, 0.55])

# Performance score = weighted combination of the features + noise.
# Previous marks and study hours matter the most; excess screen time hurts.
score = (
    0.35 * previous_marks
    + 2.2 * study_hours
    + 0.18 * attendance
    + 1.5 * sleep_hours
    + 0.12 * assignments
    - 1.2 * screen_time
    + np.where(extracurricular == "Yes", 3.0, 0.0)
    + rng.normal(0, 4.0, N_STUDENTS)  # unexplained real-world variation
)
score = np.clip(score, 5, 100)


def grade_category(s):
    """Convert a numeric score into a simple performance category."""
    if s >= 85:
        return "Excellent"
    if s >= 70:
        return "Good"
    if s >= 55:
        return "Average"
    return "Needs Improvement"


df = pd.DataFrame(
    {
        "study_hours_per_day": np.round(study_hours, 1),
        "attendance_percent": np.round(attendance, 1),
        "previous_marks": np.round(previous_marks, 1),
        "sleep_hours": np.round(sleep_hours, 1),
        "screen_time_hours": np.round(screen_time, 1),
        "assignments_completed_percent": np.round(assignments, 1),
        "extracurricular_activities": extracurricular,
        "performance_score": np.round(score, 1),
    }
)
df["performance_category"] = df["performance_score"].apply(grade_category)

os.makedirs("data", exist_ok=True)
df.to_csv("data/student_performance.csv", index=False)

print(f"Dataset saved: data/student_performance.csv  ({len(df)} students)")
print(df.describe(include="all").round(2).to_string())
print("\nCategory counts:")
print(df["performance_category"].value_counts().to_string())
