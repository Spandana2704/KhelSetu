
from pathlib import Path

import pandas as pd
import streamlit as st

# --------------------------------------------------
# KhelSetu - Athlete Performance Dashboard
# --------------------------------------------------

st.set_page_config(
    page_title="KhelSetu | Athlete Dashboard",
    page_icon="🏅",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "khelsetu_output"

st.title("🏅 KhelSetu")
st.subheader("AI-Powered Sports Talent Discovery")
st.caption("Understand your movement. Track your progress.")

st.divider()

# Load existing analysis results
angles_file = OUTPUT_DIR / "squat_angles.csv"
repetitions_file = OUTPUT_DIR / "squat_repetition_summary.csv"
video_file = OUTPUT_DIR / "squat_annotated_web.mp4"
plot_file = OUTPUT_DIR / "knee_angle_plot.png"
report_file = OUTPUT_DIR / "khelsetu_athlete_report.txt"

if not angles_file.exists():
    st.warning(
        "Analysis results were not found. "
        "Run khelsetu_squat_analysis.py first."
    )
    st.stop()

angles = pd.read_csv(angles_file)

if repetitions_file.exists():
    repetitions = pd.read_csv(repetitions_file)
else:
    repetitions = pd.DataFrame()

# Sidebar
st.sidebar.title("Athlete Dashboard")
st.sidebar.info("Exercise: Squat")
st.sidebar.caption("Results from your latest analysis")

# Summary metrics
st.header("Your Performance Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Frames Analysed", len(angles))

with col2:
    st.metric(
        "Squat Repetitions",
        len(repetitions) if not repetitions.empty else 0,
    )

with col3:
    available_sides = sum(
        column in angles.columns
        and angles[column].notna().any()
        for column in ["left_knee_angle_deg", "right_knee_angle_deg"]
    )
    st.metric("Knees Tracked", f"{available_sides} / 2")

st.divider()

# Knee angle chart
st.header("Movement Analysis")
st.write(
    "This chart shows how your knee angle changes during the squat. "
    "The angle changes as you lower your body and stand back up."
)

angle_columns = [
    column
    for column in ["left_knee_angle_deg", "right_knee_angle_deg"]
    if column in angles.columns and angles[column].notna().any()
]

if angle_columns:
    chart_data = angles[angle_columns].copy()

    if "time_sec" in angles.columns:
        chart_data.index = angles["time_sec"]
        chart_data.index.name = "Time (seconds)"
    elif "time_seconds" in angles.columns:
        chart_data.index = angles["time_seconds"]
        chart_data.index.name = "Time (seconds)"
    else:
        chart_data.index.name = "Frame"

    st.line_chart(chart_data, height=350)
else:
    st.info("No reliable knee-angle measurements are available.")

# Repetition details
st.header("Squat Repetition Details")

if not repetitions.empty:
    st.dataframe(repetitions, use_container_width=True)
else:
    st.info("No repetition summary is available yet.")

# Annotated video
st.header("Watch Your Movement")

if video_file.exists():
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.video(video_file.read_bytes(), format="video/mp4")
else:
    st.info("The annotated video has not been generated yet.")

# Existing plot
if plot_file.exists():
    st.header("Analysis Plot")
    st.image(
        str(plot_file),
        caption="Knee-angle measurements across the exercise",
        use_container_width=True,
    )

# Plain-language report
st.header("Detailed Report")

if report_file.exists():
    with st.expander("Read the analysis report"):
        st.text(report_file.read_text(encoding="utf-8"))
else:
    st.info("The detailed text report is not available yet.")

st.divider()
st.caption(
    "KhelSetu is a movement-analysis prototype. "
    "Measurements depend on video quality and landmark visibility. "
    "These results are not a medical diagnosis or a definitive assessment "
    "of athletic ability."
)
