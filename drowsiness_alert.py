"""
Employee Drowsiness Detector
----------------------------
Watches a webcam feed. If the smoothed Eye Aspect Ratio (EAR) stays below a
threshold for longer than EYES_CLOSED_SECONDS, the person is marked as asleep
and an email alert is sent from a background thread.

Run:  python drowsiness_alert.py      (press 'q' to quit)
"""

from collections import deque
from email.message import EmailMessage
import logging
import os
import smtplib
import ssl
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

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("drowsiness")

# ======================= CONFIG =======================
EMPLOYEE_NAME = os.environ.get("EMPLOYEE_NAME", "Employee")
CAMERA_INDEX = int(os.environ.get("CAMERA_INDEX", "0"))

EYES_CLOSED_SECONDS = float(os.environ.get("EYES_CLOSED_SECONDS", "3.0"))
EAR_THRESHOLD = float(os.environ.get("EAR_THRESHOLD", "0.21"))
EAR_SMOOTHING_WINDOW = int(os.environ.get("EAR_SMOOTHING_WINDOW", "5"))
MAX_MISSING_FACE_SECONDS = float(os.environ.get("MAX_MISSING_FACE_SECONDS", "0.35"))

ALERT_COOLDOWN_SECONDS = int(os.environ.get("ALERT_COOLDOWN_SECONDS", "300"))
ALERT_RETRY_SECONDS = int(os.environ.get("ALERT_RETRY_SECONDS", "30"))

# Per-person calibration: measure open-eye EAR at startup and derive the threshold
CALIBRATE = os.environ.get("CALIBRATE", "1") == "1"
CALIBRATION_SECONDS = float(os.environ.get("CALIBRATION_SECONDS", "5"))
CALIBRATION_RATIO = 0.75           # threshold = 75% of normal open-eye EAR
THRESHOLD_MIN, THRESHOLD_MAX = 0.14, 0.26

SMTP_SERVER = os.environ.get("SMTP_SERVER", "smtp.gmail.com")
SMTP_PORT = int(os.environ.get("SMTP_PORT", "587"))
SENDER_EMAIL = os.environ.get("SENDER_EMAIL", "")
SENDER_PASSWORD = os.environ.get("SENDER_PASSWORD", "")   # Gmail needs an app password
BOSS_EMAIL = os.environ.get("BOSS_EMAIL", "")
# ========================================================

# MediaPipe Face Mesh eye landmarks (6 points per eye)
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

GREEN, ORANGE, RED, GREY = (0, 255, 0), (0, 165, 255), (0, 0, 255), (128, 128, 128)


def eye_points(landmarks, indices, w, h):
    return np.array([(landmarks[i].x * w, landmarks[i].y * h) for i in indices],
                    dtype=np.float64)


def eye_aspect_ratio(pts):
    v1 = np.linalg.norm(pts[1] - pts[5])
    v2 = np.linalg.norm(pts[2] - pts[4])
    horiz = np.linalg.norm(pts[0] - pts[3])
    return 0.0 if horiz <= 1e-6 else float((v1 + v2) / (2.0 * horiz))


def draw_eye(frame, pts, color):
    cv2.polylines(frame, [pts.astype(np.int32)], isClosed=True, color=color, thickness=2)


class AlertSender:
    """Sends alert emails in the background with a cooldown and retry on failure."""

    def __init__(self, cooldown, retry):
        self._cooldown, self._retry = cooldown, retry
        self._next_allowed = 0.0          # monotonic time
        self._lock = threading.Lock()

    def cooldown_remaining(self):
        return max(0, int(self._next_allowed - time.monotonic()))

    def maybe_send(self, name, closed_seconds):
        with self._lock:
            now = time.monotonic()
            if now < self._next_allowed:
                return
            self._next_allowed = now + self._cooldown   # also blocks duplicate sends
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        threading.Thread(target=self._worker, args=(name, closed_seconds, stamp),
                         daemon=True).start()

    def _worker(self, name, closed_seconds, stamp):
        msg = EmailMessage()
        msg["Subject"] = f"Alert: {name} appears to be asleep"
        msg["From"], msg["To"] = SENDER_EMAIL, BOSS_EMAIL
        msg.set_content(
            f"{name} has had their eyes closed for {closed_seconds:.1f} seconds "
            f"and may be asleep at their desk.\n\nTime: {stamp}\n"
            "(Automated message from the drowsiness monitor.)"
        )
        try:
            with smtplib.SMTP(SMTP_SERVER, SMTP_PORT, timeout=15) as server:
                server.starttls(context=ssl.create_default_context())
                server.login(SENDER_EMAIL, SENDER_PASSWORD)
                server.send_message(msg)
            log.info("Alert sent about %s at %s", name, stamp)
        except Exception as exc:
            log.error("Could not send email (retrying in %ss): %s", self._retry, exc)
            with self._lock:
                self._next_allowed = time.monotonic() + self._retry


def check_config():
    missing = [n for n, v in [("SENDER_EMAIL", SENDER_EMAIL),
                              ("SENDER_PASSWORD", SENDER_PASSWORD),
                              ("BOSS_EMAIL", BOSS_EMAIL)] if not v]
    if missing:
        raise SystemExit(
            "Missing environment variable(s): " + ", ".join(missing) + "\n"
            'Example: export SENDER_EMAIL="you@gmail.com"'
        )


def put_text(frame, text, y, color, scale=0.65):
    cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def main():
    check_config()

    if not hasattr(mp, "solutions") or not hasattr(mp.solutions, "face_mesh"):
        raise SystemExit("mp.solutions.face_mesh not found. Install mediapipe==0.10.9 "
                         "or migrate to mediapipe.tasks.vision.FaceLandmarker.")

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise SystemExit(f"Could not open webcam at index {CAMERA_INDEX}.")

    alerts = AlertSender(ALERT_COOLDOWN_SECONDS, ALERT_RETRY_SECONDS)
    ear_history = deque(maxlen=max(1, EAR_SMOOTHING_WINDOW))
    threshold = EAR_THRESHOLD
    calibrating = CALIBRATE
    calib_start, calib_samples = None, []
    eyes_closed_start = None
    last_face_seen_at = None

    log.info("Monitor started. Press 'q' to quit.")

    with mp.solutions.face_mesh.FaceMesh(
        max_num_faces=1, refine_landmarks=True,
        min_detection_confidence=0.5, min_tracking_confidence=0.5,
    ) as face_mesh:
        while True:
            ok, frame = cap.read()
            if not ok:
                log.error("Failed to read frame from webcam.")
                break

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            now = time.monotonic()
            results = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            if results.multi_face_landmarks:
                last_face_seen_at = now
                lm = results.multi_face_landmarks[0].landmark
                left, right = eye_points(lm, LEFT_EYE, w, h), eye_points(lm, RIGHT_EYE, w, h)
                raw_ear = (eye_aspect_ratio(left) + eye_aspect_ratio(right)) / 2.0
                ear_history.append(raw_ear)
                ear = float(np.mean(ear_history))
                color = GREEN

                if calibrating:
                    calib_start = calib_start or now
                    calib_samples.append(raw_ear)
                    status_text, status_color = "Calibrating: keep eyes open", ORANGE
                    if now - calib_start >= CALIBRATION_SECONDS:
                        normal = float(np.median(calib_samples))
                        threshold = min(max(normal * CALIBRATION_RATIO, THRESHOLD_MIN),
                                        THRESHOLD_MAX)
                        calibrating = False
                        log.info("Calibrated: open-eye EAR %.3f, threshold %.3f", normal, threshold)
                elif ear < threshold:
                    eyes_closed_start = eyes_closed_start or now
                    closed = now - eyes_closed_start
                    if closed >= EYES_CLOSED_SECONDS:
                        status_text, status_color = f"SLEEPING ({closed:.1f}s)", RED
                        alerts.maybe_send(EMPLOYEE_NAME, closed)
                    else:
                        status_text, status_color = f"Eyes closed ({closed:.1f}s)", ORANGE
                    color = status_color
                else:
                    eyes_closed_start = None
                    status_text, status_color = "Awake", GREEN

                draw_eye(frame, left, color)
                draw_eye(frame, right, color)
                put_text(frame, f"EAR: {ear:.2f} (Thresh: {threshold:.2f})", 62, (255, 255, 255))
            else:
                ear_history.clear()
                within_grace = (eyes_closed_start is not None and last_face_seen_at is not None
                                and now - last_face_seen_at <= MAX_MISSING_FACE_SECONDS)
                if within_grace:
                    status_text = f"Tracking flicker ({now - eyes_closed_start:.1f}s)"
                    status_color = ORANGE
                else:
                    eyes_closed_start = None
                    status_text, status_color = "No face detected", GREY

            remaining = alerts.cooldown_remaining()
            if remaining > 0:
                put_text(frame, f"Alert cooldown: {remaining}s", 92, (0, 220, 255), 0.6)
            put_text(frame, status_text, 30, status_color, 0.85)

            cv2.imshow("Drowsiness Monitor", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
