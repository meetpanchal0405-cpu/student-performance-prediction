"""
make_report.py
--------------
Generates Project_Report.pdf using ReportLab.
Run after train_model.py and after taking screenshots:
    python make_report.py
"""

import json
import os

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

BASE = os.path.dirname(os.path.abspath(__file__))
metrics = json.load(open(os.path.join(BASE, "metrics.json")))

styles = getSampleStyleSheet()
title_style = ParagraphStyle("Title2", parent=styles["Title"], fontSize=28, leading=34, textColor=colors.HexColor("#1F4E79"))
h1 = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=17, leading=21, textColor=colors.HexColor("#1F4E79"), spaceBefore=16, spaceAfter=8)
h2 = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=14, leading=18, textColor=colors.HexColor("#2E75B6"), spaceBefore=12, spaceAfter=6)
body = ParagraphStyle("Body", parent=styles["BodyText"], fontSize=11.5, leading=17, alignment=4, spaceAfter=8)
center = ParagraphStyle("Center", parent=body, alignment=1)
caption = ParagraphStyle("Caption", parent=body, fontSize=10, leading=14, alignment=1, textColor=colors.HexColor("#555555"))


def img(name, width=16 * cm):
    path = os.path.join(BASE, "screenshots", name)
    from PIL import Image as PILImage

    w, h = PILImage.open(path).size
    return Image(path, width=width, height=width * h / w)


def styled_table(data, col_widths):
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F4E79")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 10.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#B0B0B0")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#EAF1F8")]),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    return t


story = []

# ---------------------------------------------------------- Title page
story += [Spacer(1, 4.5 * cm)]
story.append(Paragraph("Student Performance<br/>Prediction System", title_style))
story.append(Spacer(1, 0.8 * cm))
story.append(Paragraph("A Machine Learning Project using Random Forest Regression", center))
story.append(Spacer(1, 2.2 * cm))
story.append(Paragraph("<b>Meet Panchal</b>", center))
story.append(Paragraph("B.Tech", center))
story.append(Paragraph("Silver Oak University, Ahmedabad", center))
story.append(PageBreak())

# ---------------------------------------------------------- Abstract
story.append(Paragraph("Abstract", h1))
story.append(Paragraph(
    "Student performance depends on many factors such as study hours, attendance, previous "
    "academic record, sleep, screen time and assignment completion. This project builds a "
    "Machine Learning system that predicts a student's performance score (0-100) and category "
    "(Excellent / Good / Average / Needs Improvement) from these factors. A dataset of 1,000 "
    "students was used to train a Random Forest Regressor, which achieved an R-squared score of "
    f"{metrics['r2']} with a Mean Absolute Error of {metrics['mae']} marks on unseen test data. "
    "The model is deployed through an interactive Streamlit web application where users can "
    "enter student details, view the prediction instantly, explore dataset insights, and see "
    "model evaluation metrics with feature importance.", body))

story.append(Paragraph("1. Introduction", h1))
story.append(Paragraph(
    "Educational institutions often identify struggling students only after examination results "
    "are declared, when it is too late to help them. If performance can be predicted early from "
    "observable habits - how much a student studies, how regularly they attend classes, how they "
    "performed previously, how much they sleep and how much time they spend on screens - teachers "
    "and students themselves can take corrective action in time. Machine Learning is well suited "
    "to this problem because the relationship between habits and performance is non-linear and "
    "involves interactions between many factors.", body))
story.append(Paragraph(
    "This project implements a complete end-to-end ML pipeline: dataset generation, preprocessing, "
    "model training, evaluation, and deployment as a user-friendly web application built with "
    "Streamlit.", body))

story.append(Paragraph("2. Objectives", h1))
for point in [
    "To predict a student's performance score from study habits and academic data.",
    "To classify the predicted score into a simple, understandable category.",
    "To identify which factors influence performance the most (feature importance).",
    "To provide personalised study suggestions based on the student's inputs.",
    "To build an interactive web UI so non-technical users can use the model easily.",
]:
    story.append(Paragraph(f"- {point}", body))

story.append(Paragraph("3. Dataset Description", h1))
story.append(Paragraph(
    "The dataset (<b>data/student_performance.csv</b>) contains records of <b>1,000 students</b> "
    "with 7 input features and a target performance score. Because real student records are "
    "private, the dataset is <b>synthetic</b>: it was generated by <b>generate_dataset.py</b> "
    "using realistic relationships (more study hours, attendance and previous marks lead to a "
    "higher score, while excess screen time reduces it) together with random noise that "
    "represents unexplained real-world variation. A fixed random seed (42) makes the dataset "
    "fully reproducible.", body))
story.append(styled_table(
    [
        ["Column", "Description", "Range / Values"],
        ["study_hours_per_day", "Hours studied per day", "0.5 - 10"],
        ["attendance_percent", "Class attendance percentage", "40 - 100"],
        ["previous_marks", "Previous examination marks (%)", "30 - 98"],
        ["sleep_hours", "Sleep hours per day", "4.5 - 9.5"],
        ["screen_time_hours", "Non-study screen time per day", "0.5 - 10"],
        ["assignments_completed_percent", "Assignments completed (%)", "10 - 100"],
        ["extracurricular_activities", "Participates in extracurricular activities", "Yes / No"],
        ["performance_score", "Target: final performance score", "0 - 100"],
        ["performance_category", "Excellent / Good / Average / Needs Improvement", "4 categories"],
    ],
    [6.2 * cm, 7.3 * cm, 3.5 * cm],
))
story.append(Spacer(1, 0.4 * cm))
story.append(Paragraph(
    "Category distribution in the dataset: Average - 461 students, Needs Improvement - 309, "
    "Good - 200 and Excellent - 30. The average performance score is 60.8.", body))
story.append(img("06_correlation_chart.png", 15 * cm))
story.append(Paragraph("Figure 1: Correlation of each feature with performance score. Previous marks and study hours show the strongest positive correlation, while screen time is negatively correlated.", caption))

story.append(Paragraph("4. Methodology", h1))
story.append(Paragraph("4.1 Preprocessing", h2))
story.append(Paragraph(
    "The categorical column <b>extracurricular_activities</b> (Yes/No) was encoded as 1/0. "
    "No feature scaling was required because tree-based models such as Random Forest are "
    "insensitive to feature scale. There were no missing values in the dataset.", body))
story.append(Paragraph("4.2 Train-Test Split", h2))
story.append(Paragraph(
    "The data was split into <b>80% training (800 students)</b> and <b>20% testing "
    "(200 students)</b> using a fixed random state. The test set was never shown to the model "
    "during training, so evaluation metrics reflect performance on unseen data.", body))
story.append(Paragraph("4.3 Model Selection", h2))
story.append(Paragraph(
    "A <b>Random Forest Regressor</b> with 300 decision trees was selected. Random Forest "
    "combines the predictions of many decision trees trained on random subsets of data and "
    "features, which reduces overfitting and captures non-linear relationships and feature "
    "interactions effectively. It also provides feature-importance scores, which help explain "
    "the predictions.", body))
story.append(Paragraph("4.4 Web Application", h2))
story.append(Paragraph(
    "The trained model is saved as <b>model.pkl</b> and loaded by a <b>Streamlit</b> application "
    "(<b>app.py</b>) with three tabs: Predict Performance, Dataset Insights and About the Model. "
    "Users adjust sliders for each input feature and receive an instant prediction with "
    "improvement suggestions.", body))

story.append(Paragraph("5. Model Evaluation", h1))
story.append(styled_table(
    [
        ["Metric", "Value", "Meaning"],
        ["MAE (Mean Absolute Error)", f"{metrics['mae']} marks", "Average prediction error is about 4 marks"],
        ["RMSE (Root Mean Squared Error)", f"{metrics['rmse']} marks", "Penalises large errors more strongly"],
        ["R-squared", str(metrics["r2"]), "Model explains about 82% of score variation"],
    ],
    [6 * cm, 3.5 * cm, 7.5 * cm],
))
story.append(Spacer(1, 0.4 * cm))
story.append(Paragraph(
    "An R-squared of 0.8243 indicates a strong model: most of the variation in student "
    "performance is explained by the seven input features, while the remaining variation "
    "represents real-world factors not captured in the data. Feature-importance analysis shows "
    "that <b>previous marks (45%)</b> and <b>study hours per day (28%)</b> are the most "
    "influential factors, followed by attendance (11%) and assignments completed (8%).", body))
story.append(img("05_actual_vs_predicted.png", 14 * cm))
story.append(Paragraph("Figure 2: Actual vs predicted performance scores on the test set. Points close to the red dashed line indicate accurate predictions.", caption))

story.append(Paragraph("6. Application Screenshots", h1))
story.append(Paragraph("6.1 Home / Input Interface", h2))
story.append(img("01_home_input_ui.png"))
story.append(Paragraph("Figure 3: Input interface where student details are entered using sliders.", caption))
story.append(Paragraph("6.2 Prediction Output", h2))
story.append(img("02_prediction_output.png"))
story.append(Paragraph("Figure 4: Predicted score (63.8/100), category (Average), comparison with dataset average, and improvement suggestions.", caption))
story.append(Paragraph("6.3 Dataset Insights", h2))
story.append(img("03_dataset_insights.png"))
story.append(Paragraph("Figure 5: Dataset preview with score distribution and study-hours vs performance charts.", caption))
story.append(Paragraph("6.4 Model Metrics and Feature Importance", h2))
story.append(img("04_model_metrics.png"))
story.append(Paragraph("Figure 6: Evaluation metrics (MAE, RMSE, R-squared) and feature-importance chart.", caption))

story.append(Paragraph("7. Conclusion", h1))
story.append(Paragraph(
    "The Student Performance Prediction System successfully predicts student performance from "
    "study habits and academic data with an R-squared of 0.8243 and an average error of about "
    "4 marks. The project demonstrates a complete Machine Learning workflow - data generation, "
    "preprocessing, model training, honest evaluation on unseen data, and deployment through an "
    "interactive web interface. The analysis confirms that previous marks and consistent daily "
    "study are the strongest predictors of performance, while excessive screen time is harmful.", body))

story.append(Paragraph("8. Future Scope", h1))
for point in [
    "Train the model on real, anonymised institutional data for higher real-world accuracy.",
    "Add more features such as subject-wise marks, parental education and stress level.",
    "Deploy the application publicly using Streamlit Community Cloud.",
    "Add an early-warning system that alerts teachers about students predicted as 'Needs Improvement'.",
    "Compare additional algorithms such as Gradient Boosting and XGBoost.",
]:
    story.append(Paragraph(f"- {point}", body))

story.append(Paragraph("9. Technologies Used", h1))
story.append(styled_table(
    [
        ["Area", "Technology"],
        ["Programming Language", "Python"],
        ["Data Processing", "Pandas, NumPy"],
        ["Machine Learning", "Scikit-learn (RandomForestRegressor)"],
        ["Visualisation", "Matplotlib"],
        ["Web Application", "Streamlit"],
        ["Report Generation", "ReportLab"],
    ],
    [6 * cm, 11 * cm],
))


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 9)
    canvas.setFillColor(colors.HexColor("#666666"))
    if doc.page > 1:
        canvas.drawString(2 * cm, 1.4 * cm, "Student Performance Prediction System - Meet Panchal")
        canvas.drawRightString(A4[0] - 2 * cm, 1.4 * cm, f"Page {doc.page}")
    canvas.restoreState()


doc = SimpleDocTemplate(
    os.path.join(BASE, "Project_Report.pdf"),
    pagesize=A4,
    leftMargin=2 * cm,
    rightMargin=2 * cm,
    topMargin=2 * cm,
    bottomMargin=2 * cm,
    title="Student Performance Prediction System - Project Report",
    author="Meet Panchal",
)
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("Project_Report.pdf generated successfully.")
