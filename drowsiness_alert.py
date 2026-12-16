"""
Employee Drowsiness Detector (Improved)
---------------------------------------
Watches a webcam feed. If the employee's smoothed Eye Aspect Ratio (EAR)
stays below EAR_THRESHOLD for longer than EYES_CLOSED_SECONDS, the app
marks them as sleeping and sends an email alert in a background thread.

Run:
    python drowsiness_alert.py

Press 'q' to quit the video window.
"""

from collections import deque
from email.mime.text import MIMEText
import os
import smtplib
import threading
import time

import cv2
import mediapipe as mp
import numpy as np

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


# ======================= CONFIG =======================
EMPLOYEE_NAME = os.environ.get("EMPLOYEE_NAME", "Employee")
CAMERA_INDEX = int(os.environ.get("CAMERA_INDEX", "0"))

# How long (seconds) eyes must stay closed before triggering an alert
EYES_CLOSED_SECONDS = float(os.environ.get("EYES_CLOSED_SECONDS", "3.0"))

# EAR below this value = eyes considered closed (typical range: 0.18 - 0.25)
EAR_THRESHOLD = float(os.environ.get("EAR_THRESHOLD", "0.21"))

# Rolling frames to smooth EAR spikes/blinks
EAR_SMOOTHING_WINDOW = int(os.environ.get("EAR_SMOOTHING_WINDOW", "5"))

# Brief tolerance (seconds) if face tracking flickers for a split second
MAX_MISSING_FACE_SECONDS = float(os.environ.get("MAX_MISSING_FACE_SECONDS", "0.35"))

# Minimum seconds between consecutive alert emails
ALERT_COOLDOWN_SECONDS = int(os.environ.get("ALERT_COOLDOWN_SECONDS", "300"))

# --- Email settings (set via environment variables or .env) ---
SMTP_SERVER = os.environ.get("SMTP_SERVER", "smtp.gmail.com")
SMTP_PORT = int(os.environ.get("SMTP_PORT", "587"))
SENDER_EMAIL = os.environ.get("SENDER_EMAIL", "")
SENDER_PASSWORD = os.environ.get("SENDER_PASSWORD", "")
BOSS_EMAIL = os.environ.get("BOSS_EMAIL", "")
# ========================================================

# MediaPipe Face Mesh eye landmark indices (6 points per eye)
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]


def eye_aspect_ratio(landmarks, eye_indices, image_w, image_h):
    """Compute Eye Aspect Ratio (EAR) from 6 facial landmarks."""
    pts = np.array(
        [(landmarks[idx].x * image_w, landmarks[idx].y * image_h) for idx in eye_indices],
        dtype=np.float64,
    )
    v1 = np.linalg.norm(pts[1] - pts[5])
    v2 = np.linalg.norm(pts[2] - pts[4])
    h = np.linalg.norm(pts[0] - pts[3])
    if h <= 1e-6:
        return 0.0
    return float((v1 + v2) / (2.0 * h))


def draw_eye_contour(frame, landmarks, eye_indices, image_w, image_h, color):
    """Draw a closed polygon around detected eye landmarks."""
    poly = np.array(
        [
            (int(landmarks[idx].x * image_w), int(landmarks[idx].y * image_h))
            for idx in eye_indices
        ],
        dtype=np.int32,
    )
    cv2.polylines(frame, [poly], isClosed=True, color=color, thickness=2)


def _send_email_worker(employee_name, closed_seconds, timestamp_str):
    subject = f"Alert: {employee_name} appears to be asleep"
    body = (
        f"{employee_name} has had their eyes closed for {closed_seconds:.1f} seconds "
        f"and may be asleep at their desk.\n\n"
        f"Time: {timestamp_str}\n"
        f"(Automated message from the drowsiness monitor.)"
    )

    msg = MIMEText(body)
    msg["Subject"] = subject
    msg["From"] = SENDER_EMAIL
    msg["To"] = BOSS_EMAIL

    try:
        with smtplib.SMTP(SMTP_SERVER, SMTP_PORT, timeout=15) as server:
            server.starttls()
            server.login(SENDER_EMAIL, SENDER_PASSWORD)
            server.sendmail(SENDER_EMAIL, [BOSS_EMAIL], msg.as_string())
        print(f"[ALERT SENT] Boss notified about {employee_name} at {timestamp_str}.")
    except Exception as exc:
        print(f"[ERROR] Could not send email: {exc}")


def send_alert_email_async(employee_name, closed_seconds):
    """Dispatch email sending in a daemon thread so video capture stays smooth."""
    timestamp_str = time.strftime("%Y-%m-%d %H:%M:%S")
    threading.Thread(
        target=_send_email_worker,
        args=(employee_name, closed_seconds, timestamp_str),
        daemon=True,
    ).start()


def check_config():
    missing = [
        name
        for name, val in [
            ("SENDER_EMAIL", SENDER_EMAIL),
            ("SENDER_PASSWORD", SENDER_PASSWORD),
            ("BOSS_EMAIL", BOSS_EMAIL),
        ]
        if not val
    ]
    if missing:
        print(
            "[ERROR] Missing required environment variable(s): "
            + ", ".join(missing)
            + "\nSet them before running:\n"
            '  export SENDER_EMAIL="you@gmail.com"\n'
            '  export SENDER_PASSWORD="your-app-password"\n'
            '  export BOSS_EMAIL="boss@example.com"'
        )
        raise SystemExit(1)


def main():
    check_config()

    # Note: mp.solutions.face_mesh is available on legacy MediaPipe releases (e.g. mediapipe==0.10.9).
    # Newer MediaPipe builds use mediapipe.tasks.python.vision.FaceLandmarker instead.
    if not hasattr(mp, "solutions") or not hasattr(mp.solutions, "face_mesh"):
        print(
            "[ERROR] mp.solutions.face_mesh is not available in this MediaPipe version. "
            "Install mediapipe==0.10.9 or migrate to mediapipe.tasks.vision.FaceLandmarker."
        )
        return

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print(f"[ERROR] Could not open webcam at index {CAMERA_INDEX}.")
        return

    eyes_closed_start = None
    last_face_seen_at = None
    last_alert_time = 0.0
    ear_history = deque(maxlen=max(1, EAR_SMOOTHING_WINDOW))

    print("Starting drowsiness monitor. Press 'q' to quit.")

    with mp.solutions.face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as face_mesh:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[ERROR] Failed to read frame from webcam.")
                break

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            now = time.time()

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb)

            if results.multi_face_landmarks:
                last_face_seen_at = now
                landmarks = results.multi_face_landmarks[0].landmark

                left_ear = eye_aspect_ratio(landmarks, LEFT_EYE, w, h)
                right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE, w, h)
                raw_ear = (left_ear + right_ear) / 2.0
                ear_history.append(raw_ear)
                smoothed_ear = float(np.mean(ear_history))

                eyes_closed = smoothed_ear < EAR_THRESHOLD
                contour_color = (0, 255, 0)

                if eyes_closed:
                    if eyes_closed_start is None:
                        eyes_closed_start = now
                    closed_duration = now - eyes_closed_start

                    if closed_duration >= EYES_CLOSED_SECONDS:
                        status_text = f"SLEEPING ({closed_duration:.1f}s)"
                        status_color = (0, 0, 255)
                        contour_color = (0, 0, 255)

                        if now - last_alert_time >= ALERT_COOLDOWN_SECONDS:
                            send_alert_email_async(EMPLOYEE_NAME, closed_duration)
                            last_alert_time = now
                    else:
                        status_text = f"Eyes closed ({closed_duration:.1f}s)"
                        status_color = (0, 165, 255)
                        contour_color = (0, 165, 255)
                else:
                    eyes_closed_start = None
                    status_text = "Awake"
                    status_color = (0, 255, 0)

                draw_eye_contour(frame, landmarks, LEFT_EYE, w, h, contour_color)
                draw_eye_contour(frame, landmarks, RIGHT_EYE, w, h, contour_color)

                cv2.putText(
                    frame,
                    f"EAR: {smoothed_ear:.2f} (Thresh: {EAR_THRESHOLD:.2f})",
                    (10, 62),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                )
            else:
                ear_history.clear()
                if (
                    eyes_closed_start is not None
                    and last_face_seen_at is not None
                    and (now - last_face_seen_at) <= MAX_MISSING_FACE_SECONDS
                ):
                    closed_duration = now - eyes_closed_start
                    status_text = f"Tracking flicker ({closed_duration:.1f}s)"
                    status_color = (0, 165, 255)
                else:
                    eyes_closed_start = None
                    status_text = "No face detected"
                    status_color = (128, 128, 128)

            cooldown_remaining = max(0, int(ALERT_COOLDOWN_SECONDS - (now - last_alert_time)))
            if last_alert_time > 0 and cooldown_remaining > 0:
                cv2.putText(
                    frame,
                    f"Alert cooldown: {cooldown_remaining}s",
                    (10, 92),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 220, 255),
                    2,
                )

            cv2.putText(
                frame,
                status_text,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                status_color,
                2,
            )

            cv2.imshow("Drowsiness Monitor", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
