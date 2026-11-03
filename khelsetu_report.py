
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime

# =========================
# Configuration
# =========================
OUTPUT_DIR = Path("khelsetu_output")
REPETITION_CSV = OUTPUT_DIR / "squat_repetition_summary.csv"
ANGLES_CSV = OUTPUT_DIR / "squat_angles.csv"
KNEE_PLOT = OUTPUT_DIR / "knee_angle_plot.png"
REP_PLOT = OUTPUT_DIR / "squat_repetition_plot.png"

REPORT_FILE = OUTPUT_DIR / "khelsetu_athlete_report.txt"


def main():
    # Check required files
    for path in (REPETITION_CSV, ANGLES_CSV):
        if not path.exists():
            raise FileNotFoundError(
                f"Required file not found: {path.resolve()}\n"
                "Run khelsetu_squat_analysis.py first."
            )

    reps = pd.read_csv(REPETITION_CSV)
    angles = pd.read_csv(ANGLES_CSV)

    total_frames = len(angles)
    review_count = int(
        angles["left_right_difference_warning"].fillna(False).sum()
    )

    left_missing = int(angles["left_knee_angle_deg"].isna().sum())
    right_missing = int(angles["right_knee_angle_deg"].isna().sum())

    left_visibility = angles["left_min_visibility"].dropna()
    right_visibility = angles["right_min_visibility"].dropna()

    # Build the report
    lines = [
        "KHELSETU - ATHLETE SQUAT ANALYSIS REPORT",
        "=" * 45,
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "1. SESSION SUMMARY",
        "-" * 25,
        f"Frames analyzed: {total_frames}",
        f"Detected squat repetitions: {len(reps)}",
        "",
        "2. REPETITION MEASUREMENTS",
        "-" * 30,
    ]

    if reps.empty:
        lines.append("No squat repetitions were detected.")
    else:
        for _, rep in reps.iterrows():
            lines.extend([
                f"Rep {int(rep['rep_number'])}:",
                f"  Start time: {rep['start_time_seconds']:.2f} s",
                f"  Bottom time: {rep['bottom_time_seconds']:.2f} s",
                f"  End time: {rep['end_time_seconds']:.2f} s",
                (
                    "  Minimum left knee angle: "
                    f"{rep['minimum_left_knee_angle_deg']:.1f} degrees"
                ),
                (
                    "  Minimum right knee angle: "
                    f"{rep['minimum_right_knee_angle_deg']:.1f} degrees"
                ),
                (
                    "  Measurement review required: "
                    f"{bool(rep['review_required'])}"
                ),
                "",
            ])

    lines.extend([
        "3. MEASUREMENT QUALITY",
        "-" * 27,
        f"Frames requiring left-right difference review: "
        f"{review_count}/{total_frames} "
        f"({review_count / total_frames * 100:.1f}%)"
        if total_frames else "Frames requiring review: 0",
        f"Frames missing left knee angles: {left_missing}",
        f"Frames missing right knee angles: {right_missing}",
    ])

    if not left_visibility.empty:
        lines.append(
            "Left median minimum visibility: "
            f"{left_visibility.median():.3f}"
        )

    if not right_visibility.empty:
        lines.append(
            "Right median minimum visibility: "
            f"{right_visibility.median():.3f}"
        )

    lines.extend([
        "",
        "4. OUTPUT FILES",
        "-" * 20,
        f"Knee angle plot: {KNEE_PLOT.name}",
        f"Repetition plot: {REP_PLOT.name}",
        f"Repetition data: {REPETITION_CSV.name}",
        f"Frame measurements: {ANGLES_CSV.name}",
        "",
        "5. IMPORTANT LIMITATIONS",
        "-" * 27,
        "This is an experimental 2D pose-analysis prototype.",
        "Visibility scores do not guarantee landmark accuracy.",
        "Angle differences are review flags, not proof of incorrect form.",
        "Camera perspective and overlapping limbs may affect measurements.",
        "Do not use this report as a medical or definitive coaching assessment.",
    ])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text("\n".join(lines), encoding="utf-8")

    print("\n".join(lines))
    print(f"\nReport saved to: {REPORT_FILE.resolve()}")

    # Copy the existing plots into the report as a combined image.
    available_plots = [
        path for path in (KNEE_PLOT, REP_PLOT) if path.exists()
    ]

    if available_plots:
        fig, axes = plt.subplots(
            len(available_plots), 1,
            figsize=(12, 5 * len(available_plots))
        )

        if len(available_plots) == 1:
            axes = [axes]

        for ax, path in zip(axes, available_plots):
            image = plt.imread(path)
            ax.imshow(image)
            ax.set_title(path.name)
            ax.axis("off")

        fig.tight_layout()
        combined_path = OUTPUT_DIR / "khelsetu_report_plots.png"
        fig.savefig(combined_path, dpi=150)
        plt.close(fig)

        print(f"Combined plots saved to: {combined_path.resolve()}")


if __name__ == "__main__":
    main()
