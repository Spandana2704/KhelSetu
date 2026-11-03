import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# =========================
# Configuration
# =========================
VIDEO_PATH = "squat_min.mp4"
OUTPUT_DIR = Path("khelsetu_output")
VISIBILITY_THRESHOLD = 0.6
DEBUG_FRAME_NUMBER = 150

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =========================
# Calculate joint angle
# =========================
def calculate_angle(a, b, c):
    """Calculate interior angle ABC in degrees."""
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    c = np.array(c, dtype=float)

    ba = a - b
    bc = c - b

    denominator = np.linalg.norm(ba) * np.linalg.norm(bc)

    if denominator < 1e-8:
        return np.nan

    cosine = np.dot(ba, bc) / denominator
    cosine = np.clip(cosine, -1.0, 1.0)

    return float(np.degrees(np.arccos(cosine)))


def main():
    # =========================
    # Open input video
    # =========================
    if not Path(VIDEO_PATH).exists():
        raise FileNotFoundError(
            f"Video not found: {Path(VIDEO_PATH).resolve()}"
        )

    video = cv2.VideoCapture(VIDEO_PATH)

    if not video.isOpened():
        raise RuntimeError(f"Could not open video: {VIDEO_PATH}")

    fps = video.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0

    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if width <= 0 or height <= 0:
        video.release()
        raise RuntimeError("Could not read video dimensions.")

    annotated_path = OUTPUT_DIR / "squat_annotated.mp4"

    writer = cv2.VideoWriter(
        str(annotated_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    if not writer.isOpened():
        video.release()
        raise RuntimeError("Could not create the annotated video.")

    # =========================
    # MediaPipe setup
    # =========================
    mp_pose = mp.solutions.pose
    mp_draw = mp.solutions.drawing_utils
    landmark_ids = mp_pose.PoseLandmark

    sides = [
        (
            "left",
            landmark_ids.LEFT_HIP,
            landmark_ids.LEFT_KNEE,
            landmark_ids.LEFT_ANKLE
        ),
        (
            "right",
            landmark_ids.RIGHT_HIP,
            landmark_ids.RIGHT_KNEE,
            landmark_ids.RIGHT_ANKLE
        )
    ]

    rows = []
    frame_number = 0
    debug_frame_saved = False

    try:
        with mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        ) as pose:

            while True:
                success, frame = video.read()

                if not success:
                    break

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = pose.process(rgb)

                row = {
                    "frame": frame_number,
                    "time_seconds": frame_number / fps,
                    "left_knee_angle_deg": np.nan,
                    "right_knee_angle_deg": np.nan,
                    "left_min_visibility": np.nan,
                    "right_min_visibility": np.nan
                }

                # Initialise visibility columns.
                for side, _, _, _ in sides:
                    for joint in ("hip", "knee", "ankle"):
                        row[f"{side}_{joint}_visibility"] = np.nan

                if result.pose_landmarks:
                    landmarks = result.pose_landmarks.landmark

                    for side, hip_id, knee_id, ankle_id in sides:
                        hip = landmarks[hip_id.value]
                        knee = landmarks[knee_id.value]
                        ankle = landmarks[ankle_id.value]

                        # Save visibility for later inspection.
                        row[f"{side}_hip_visibility"] = hip.visibility
                        row[f"{side}_knee_visibility"] = knee.visibility
                        row[f"{side}_ankle_visibility"] = ankle.visibility

                        min_visibility = min(
                            hip.visibility,
                            knee.visibility,
                            ankle.visibility
                        )

                        row[f"{side}_min_visibility"] = min_visibility

                        if min_visibility >= VISIBILITY_THRESHOLD:
                            # Convert normalised coordinates to pixels.
                            angle = calculate_angle(
                                (hip.x * width, hip.y * height),
                                (knee.x * width, knee.y * height),
                                (ankle.x * width, ankle.y * height)
                            )

                            if np.isfinite(angle):
                                row[f"{side}_knee_angle_deg"] = angle

                    # Draw landmarks on the frame.
                    mp_draw.draw_landmarks(
                        frame,
                        result.pose_landmarks,
                        mp_pose.POSE_CONNECTIONS
                    )

                    # Save one diagnostic image at the selected frame.
                    if (
                        frame_number == DEBUG_FRAME_NUMBER
                        and not debug_frame_saved
                    ):
                        debug_frame = frame.copy()

                        # Label the measured angles on the image.
                        left_angle = row["left_knee_angle_deg"]
                        right_angle = row["right_knee_angle_deg"]

                        left_text = (
                            f"Left knee: {left_angle:.1f} deg"
                            if np.isfinite(left_angle)
                            else "Left knee: unavailable"
                        )

                        right_text = (
                            f"Right knee: {right_angle:.1f} deg"
                            if np.isfinite(right_angle)
                            else "Right knee: unavailable"
                        )

                        cv2.putText(
                            debug_frame,
                            left_text,
                            (15, 30),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (255, 100, 0),
                            2
                        )

                        cv2.putText(
                            debug_frame,
                            right_text,
                            (15, 60),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 140, 255),
                            2
                        )

                        debug_path = OUTPUT_DIR / "debug_frame_150.jpg"

                        saved = cv2.imwrite(
                            str(debug_path),
                            debug_frame
                        )

                        if saved:
                            print(
                                f"Diagnostic frame saved: {debug_path}"
                            )
                            debug_frame_saved = True

                rows.append(row)
                writer.write(frame)
                frame_number += 1

                if frame_number % 100 == 0:
                    print(f"Processed {frame_number} frames...")

    finally:
        video.release()
        writer.release()

    if not rows:
        raise RuntimeError("No video frames were processed.")

    # =========================
    # Save measurements
    # =========================
    df = pd.DataFrame(rows)

    csv_path = OUTPUT_DIR / "squat_angles.csv"
    df.to_csv(csv_path, index=False)

    # =========================
    # Plot knee angles
    # =========================
    plot_path = OUTPUT_DIR / "knee_angle_plot.png"

    plt.figure(figsize=(12, 5))

    plt.plot(
        df["time_seconds"],
        df["left_knee_angle_deg"],
        label="Left knee"
    )

    plt.plot(
        df["time_seconds"],
        df["right_knee_angle_deg"],
        label="Right knee"
    )

    plt.xlabel("Time (seconds)")
    plt.ylabel("Interior knee angle (degrees)")
    plt.title("KhelSetu: Knee Angle During Squat")
    plt.ylim(0, 185)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)
    plt.close()

    # =========================
    # Print summary
    # =========================
    angle_columns = [
        "left_knee_angle_deg",
        "right_knee_angle_deg"
    ]

    print("\nAnalysis completed!")
    print(f"Frames processed: {len(df)}")

    for side in ("left", "right"):
        print(
            f"Valid {side}-knee measurements: "
            f"{df[f'{side}_knee_angle_deg'].notna().sum()}"
        )

        values = df[f"{side}_min_visibility"].dropna()

        if not values.empty:
            print(
                f"{side.capitalize()} median minimum visibility: "
                f"{values.median():.3f}"
            )

    all_angles = df[angle_columns].to_numpy(dtype=float)
    valid_angles = all_angles[np.isfinite(all_angles)]

    print(
        "Valid angle measurements in total:",
        int(np.isfinite(all_angles).sum())
    )

    if valid_angles.size:
        print(f"Minimum measured angle: {valid_angles.min():.2f} degrees")
        print(f"Maximum measured angle: {valid_angles.max():.2f} degrees")

    print(f"\nCSV saved: {csv_path}")
    print(f"Plot saved: {plot_path}")
    print(f"Annotated video saved: {annotated_path}")

    if not debug_frame_saved:
        print(
            f"Diagnostic image not saved: frame {DEBUG_FRAME_NUMBER} "
            "may not contain detected pose landmarks."
        )


if __name__ == "__main__":
    main()
