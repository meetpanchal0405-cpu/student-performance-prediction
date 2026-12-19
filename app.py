"""
app.py — Student Performance Prediction System (Streamlit UI)
---------------------------------------------------------------
Run with:  streamlit run app.py

The user enters a student's study habits (study hours, attendance,
previous marks, sleep, screen time, assignments, extracurricular),
and a trained Random Forest model predicts the performance score
(0-100) and category. Two extra tabs show dataset insights and
model details (evaluation metrics + feature importance).
"""

import pickle

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Student Performance Prediction", page_icon="🎓", layout="wide")


@st.cache_resource
def load_model():
    """Load the trained model saved by train_model.py."""
    with open("model.pkl", "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_dataset():
    return pd.read_csv("data/student_performance.csv")


def category_for(score):
    if score >= 85:
        return "Excellent 🌟"
    if score >= 70:
        return "Good ✅"
    if score >= 55:
        return "Average 📘"
    return "Needs Improvement ⚠️"


bundle = load_model()
model = bundle["model"]
metrics = bundle["metrics"]
df = load_dataset()

st.title("🎓 Student Performance Prediction System")
st.write(
    "Predict a student's performance score using Machine Learning "
    "(Random Forest Regression) trained on study habits and academic data."
)

tab_predict, tab_insights, tab_model = st.tabs(
    ["🔮 Predict Performance", "📊 Dataset Insights", "🤖 About the Model"]
)

# ---------------------------------------------------------------- Predict tab
with tab_predict:
    st.subheader("Enter Student Details")
    col1, col2 = st.columns(2)

    with col1:
        study_hours = st.slider("Study Hours per Day", 0.5, 10.0, 4.5, 0.5)
        attendance = st.slider("Attendance (%)", 40, 100, 80)
        previous_marks = st.slider("Previous Marks (%)", 30, 100, 65)
        assignments = st.slider("Assignments Completed (%)", 0, 100, 75)

    with col2:
        sleep_hours = st.slider("Sleep Hours per Day", 4.0, 10.0, 7.0, 0.5)
        screen_time = st.slider("Screen Time Hours per Day", 0.5, 10.0, 4.0, 0.5)
        extracurricular = st.selectbox(
            "Participates in Extracurricular Activities?", ["Yes", "No"]
        )

    if st.button("Predict Performance", type="primary"):
        # Build one-row input in the same column order used during training
        input_data = pd.DataFrame(
            [
                {
                    "study_hours_per_day": study_hours,
                    "attendance_percent": attendance,
                    "previous_marks": previous_marks,
                    "sleep_hours": sleep_hours,
                    "screen_time_hours": screen_time,
                    "assignments_completed_percent": assignments,
                    "extracurricular_activities": 1 if extracurricular == "Yes" else 0,
                }
            ]
        )[bundle["features"]]

        score = float(model.predict(input_data)[0])
        score = max(0.0, min(100.0, score))

        st.success("Prediction complete!")
        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted Performance Score", f"{score:.1f} / 100")
        m2.metric("Performance Category", category_for(score))
        m3.metric("Dataset Average Score", f"{df['performance_score'].mean():.1f} / 100")

        st.progress(score / 100)

        # Simple, honest study tips based on the inputs
        st.subheader("Suggestions to Improve")
        tips = []
        if study_hours < 3:
            tips.append("Increase daily study time to at least 3-4 focused hours.")
        if attendance < 75:
            tips.append("Improve attendance — regular classes build concepts step by step.")
        if sleep_hours < 6.5:
            tips.append("Get 7-8 hours of sleep; memory consolidation happens during sleep.")
        if screen_time > 6:
            tips.append("Reduce non-study screen time, especially before exams.")
        if assignments < 70:
            tips.append("Complete assignments on time — they are free practice.")
        if not tips:
            tips.append("Great habits! Keep this routine consistent.")
        for tip in tips:
            st.write(f"- {tip}")

# ---------------------------------------------------------------- Insights tab
with tab_insights:
    st.subheader("Dataset Overview (1,000 students)")
    st.dataframe(df.head(10), use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots()
        ax.hist(df["performance_score"], bins=25, color="#4C78A8", edgecolor="white")
        ax.set_xlabel("Performance Score")
        ax.set_ylabel("Number of Students")
        ax.set_title("Distribution of Performance Scores")
        fig.tight_layout()
        st.pyplot(fig)

    with c2:
        fig, ax = plt.subplots()
        ax.scatter(df["study_hours_per_day"], df["performance_score"], alpha=0.4, s=14)
        ax.set_xlabel("Study Hours per Day")
        ax.set_ylabel("Performance Score")
        ax.set_title("Study Hours vs Performance Score")
        fig.tight_layout()
        st.pyplot(fig)

    st.subheader("Correlation with Performance Score")
    corr = (
        df.drop(columns=["performance_category"])
        .assign(
            extracurricular_activities=df["extracurricular_activities"].map(
                {"Yes": 1, "No": 0}
            )
        )
        .corr(numeric_only=True)["performance_score"]
        .drop("performance_score")
        .sort_values()
    )
    fig, ax = plt.subplots(figsize=(8, 4))
    corr.plot(kind="barh", ax=ax, color="#54A24B")
    ax.set_xlabel("Correlation")
    ax.set_title("Which factors relate most to performance?")
    fig.tight_layout()
    st.pyplot(fig)

# ---------------------------------------------------------------- Model tab
with tab_model:
    st.subheader("Model: Random Forest Regressor")
    st.write(
        "The model was trained on 80% of the dataset and evaluated on the "
        "remaining 20% (unseen data), so the metrics below reflect real "
        "generalisation, not memorisation."
    )
    m1, m2, m3 = st.columns(3)
    m1.metric("MAE", f"{metrics['mae']} marks")
    m2.metric("RMSE", f"{metrics['rmse']} marks")
    m3.metric("R-squared", metrics["r2"])

    st.subheader("Feature Importance")
    importance = pd.Series(bundle["feature_importance"]).sort_values()
    fig, ax = plt.subplots(figsize=(8, 4))
    importance.plot(kind="barh", ax=ax, color="#E45756")
    ax.set_xlabel("Importance")
    ax.set_title("Feature Importance (Random Forest)")
    fig.tight_layout()
    st.pyplot(fig)

    st.info(
        "Note: The dataset is synthetic (simulated with realistic patterns) "
        "because real student records are private. See generate_dataset.py."
    )
