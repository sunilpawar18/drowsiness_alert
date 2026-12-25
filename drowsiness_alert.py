"""
Employee Drowsiness Detector
----------------------------
Signals:   eye closure (EAR), PERCLOS fatigue score, yawns (MAR), head position, face missing
Alerts:    email, Telegram, Slack/Discord webhook (any combination)
Escalation: warning + beep -> repeating alarm -> remote alert if the person does not wake
Extras:    per-person calibration, CSV event log, snapshots, camera auto-reconnect

Install:  pip install mediapipe opencv-python numpy python-dotenv
Run:      python drowsiness_alert.py            (--test-alert checks your alert settings)
Keys:     q quit | p pause | c recalibrate | m mute

Tell the monitored person before using this, and get consent where the law requires it.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import smtplib
import ssl
import threading
import time
import urllib.request
import uuid
from collections import deque
from dataclasses import dataclass
from email.message import EmailMessage
from functools import partial
from pathlib import Path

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
def _env(name, default, cast=str):
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return cast(raw.strip())
    except ValueError:
        raise SystemExit(f"Invalid value for {name}: {raw!r}")


def _flag(value):
    return str(value).lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Config:
    employee: str = _env("EMPLOYEE_NAME", "Employee")
    camera_index: int = _env("CAMERA_INDEX", 0, int)
    model_path: str = _env("MODEL_PATH", "face_landmarker.task")

    closed_seconds: float = _env("EYES_CLOSED_SECONDS", 3.0, float)
    escalate_seconds: float = _env("ESCALATE_SECONDS", 3.0, float)  # local alarm time before remote alert
    ear_threshold: float = _env("EAR_THRESHOLD", 0.21, float)
    smoothing: int = _env("EAR_SMOOTHING_WINDOW", 5, int)
    face_grace: float = _env("MAX_MISSING_FACE_SECONDS", 0.35, float)

    calibrate: bool = _env("CALIBRATE", True, _flag)
    calib_seconds: float = _env("CALIBRATION_SECONDS", 5.0, float)

    perclos_window: float = _env("PERCLOS_WINDOW_SECONDS", 60.0, float)
    perclos_warn: float = _env("PERCLOS_WARN", 0.15, float)
    yawn_mar: float = _env("YAWN_MAR", 0.60, float)
    yawn_seconds: float = _env("YAWN_SECONDS", 1.2, float)
    yawn_window: float = _env("YAWN_WINDOW_SECONDS", 600.0, float)
    yawn_count: int = _env("YAWN_WARN_COUNT", 3, int)
    head_delta: float = _env("HEAD_DELTA", 0.12, float)
    head_seconds: float = _env("HEAD_SECONDS", 3.0, float)
    no_face_alert: float = _env("NO_FACE_ALERT_SECONDS", 30.0, float)  # 0 = disabled

    cooldown: int = _env("ALERT_COOLDOWN_SECONDS", 300, int)
    retry: int = _env("ALERT_RETRY_SECONDS", 30, int)
    beep: bool = _env("BEEP", True, _flag)
    save_snapshots: bool = _env("SAVE_SNAPSHOTS", False, _flag)
    attach_snapshot: bool = _env("ATTACH_SNAPSHOT", False, _flag)
    log_file: str = _env("EVENT_LOG", "events.csv")

    smtp_server: str = _env("SMTP_SERVER", "smtp.gmail.com")
    smtp_port: int = _env("SMTP_PORT", 587, int)
    sender: str = _env("SENDER_EMAIL", "")
    password: str = _env("SENDER_PASSWORD", "")
    boss: str = _env("BOSS_EMAIL", "")

    tg_token: str = _env("TELEGRAM_BOT_TOKEN", "")
    tg_chat: str = _env("TELEGRAM_CHAT_ID", "")
    webhook: str = _env("WEBHOOK_URL", "")


MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/latest/face_landmarker.task")
CALIBRATION_RATIO = 0.75
CALIBRATION_MIN_SAMPLES = 30
THRESHOLD_MIN, THRESHOLD_MAX = 0.14, 0.26
DEFAULT_PITCH = 0.55

LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
GREEN, ORANGE, RED = (0, 255, 0), (0, 165, 255), (0, 0, 255)
GREY, WHITE = (128, 128, 128), (255, 255, 255)


# ---------------------- geometry ----------------------
def pts_of(lm, indices, w, h):
    return np.array([(lm[i].x * w, lm[i].y * h) for i in indices], dtype=np.float64)


def eye_aspect_ratio(p):
    horiz = np.linalg.norm(p[0] - p[3])
    if horiz <= 1e-6:
        return 0.0
    return float((np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])) / (2.0 * horiz))


def mouth_aspect_ratio(lm, w, h):
    p = pts_of(lm, [78, 308, 13, 14], w, h)
    horiz = np.linalg.norm(p[0] - p[1])
    return 0.0 if horiz <= 1e-6 else float(np.linalg.norm(p[2] - p[3]) / horiz)


def head_pitch_ratio(lm):
    """Nose position between forehead and chin. Shifts when the head tilts up or down."""
    top, nose, chin = lm[10].y, lm[1].y, lm[152].y
    span = chin - top
    return (nose - top) / span if span > 1e-6 else DEFAULT_PITCH


def put(frame, text, x, y, color, scale=0.65):
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


# ---------------------- logging and sound ----------------------
class EventLog:
    def __init__(self, path):
        self.path, self._lock = Path(path), threading.Lock()
        self.counts = {}
        if not self.path.exists():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._row(["timestamp", "event", "detail"])

    def _row(self, row):
        try:
            with self._lock, self.path.open("a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(row)
        except OSError as exc:      # e.g. the file is open in Excel
            log.warning("Could not write event log: %s", exc)

    def write(self, event, detail=""):
        self.counts[event] = self.counts.get(event, 0) + 1
        self._row([time.strftime("%Y-%m-%d %H:%M:%S"), event, detail])


class Beeper:
    def __init__(self, enabled):
        self.muted = not enabled
        self._last = float("-inf")

    def beep(self, every=0.0):
        now = time.monotonic()
        if not self.muted and now - self._last >= every:
            self._last = now
            threading.Thread(target=self._play, daemon=True).start()

    @staticmethod
    def _play():
        try:
            import winsound
            winsound.Beep(1000, 400)
        except (ImportError, RuntimeError):
            print("\a", end="", flush=True)


# ---------------------- alert channels ----------------------
def send_email(c, subject, body, jpeg):
    msg = EmailMessage()
    msg["Subject"], msg["From"], msg["To"] = subject, c.sender, c.boss
    msg.set_content(body)
    if jpeg:
        msg.add_attachment(jpeg, maintype="image", subtype="jpeg", filename="snapshot.jpg")
    context = ssl.create_default_context()
    if c.smtp_port == 465:
        server = smtplib.SMTP_SSL(c.smtp_server, 465, timeout=15, context=context)
    else:
        server = smtplib.SMTP(c.smtp_server, c.smtp_port, timeout=15)
    with server:
        if c.smtp_port != 465:
            server.starttls(context=context)
        server.login(c.sender, c.password)
        server.send_message(msg)


def _post(url, data, content_type):
    req = urllib.request.Request(url, data=data, headers={
        "Content-Type": content_type, "User-Agent": "drowsiness-monitor/2.0"})
    with urllib.request.urlopen(req, timeout=10) as response:
        response.read()


def send_telegram(c, subject, body, jpeg):
    base = f"https://api.telegram.org/bot{c.tg_token}"
    text = f"{subject}\n{body}"
    if not jpeg:
        payload = {"chat_id": c.tg_chat, "text": text}
        return _post(f"{base}/sendMessage", json.dumps(payload).encode(), "application/json")
    mark = uuid.uuid4().hex
    parts = b"".join(
        f'--{mark}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
        for k, v in (("chat_id", c.tg_chat), ("caption", text[:1024])))
    parts += (f'--{mark}\r\nContent-Disposition: form-data; name="photo"; filename="s.jpg"\r\n'
              "Content-Type: image/jpeg\r\n\r\n").encode() + jpeg + f"\r\n--{mark}--\r\n".encode()
    _post(f"{base}/sendPhoto", parts, f"multipart/form-data; boundary={mark}")


def send_webhook(c, subject, body, jpeg):
    text = f"*{subject}*\n{body}"
    key = "content" if "discord" in c.webhook else "text"
    _post(c.webhook, json.dumps({key: text}).encode(), "application/json")


def build_channels(c):
    channels = []
    if c.sender and c.password and c.boss:
        channels.append(("email", partial(send_email, c)))
    elif c.sender or c.password or c.boss:
        log.warning("Email needs SENDER_EMAIL, SENDER_PASSWORD and BOSS_EMAIL. Email disabled.")
    if c.tg_token and c.tg_chat:
        channels.append(("telegram", partial(send_telegram, c)))
    if c.webhook:
        channels.append(("webhook", partial(send_webhook, c)))
    return channels


class AlertDispatcher:
    """Sends alerts in the background, with a cooldown per alert type."""

    def __init__(self, cfg, channels, events):
        self.cfg, self.channels, self.events = cfg, channels, events
        self._next, self._lock, self._threads = {}, threading.Lock(), []

    def cooldown_remaining(self):
        now = time.monotonic()
        with self._lock:
            return max([0] + [int(t - now) for t in self._next.values()])

    def trigger(self, kind, subject, body, snapshot=None):
        now = time.monotonic()
        with self._lock:
            if now < self._next.get(kind, 0.0):
                return False
            self._next[kind] = now + self.cfg.cooldown
        jpeg = snapshot() if snapshot else None
        thread = threading.Thread(target=self._deliver, args=(kind, subject, body, jpeg), daemon=True)
        self._threads = [t for t in self._threads if t.is_alive()] + [thread]
        thread.start()
        return True

    def _deliver(self, kind, subject, body, jpeg):
        if not self.channels:
            log.warning("Alert '%s' not sent: no channel configured", kind)
            self.events.write("alert_skipped", kind)
            return
        delivered = False
        for name, send in self.channels:
            try:
                send(subject, body, jpeg)
                delivered = True
                log.info("Alert '%s' sent via %s", kind, name)
            except Exception as exc:
                log.error("Alert '%s' failed via %s: %s", kind, name, exc)
        if delivered:
            self.events.write("alert_sent", kind)
        else:
            with self._lock:
                self._next[kind] = time.monotonic() + self.cfg.retry
            self.events.write("alert_failed", f"{kind}, retry in {self.cfg.retry}s")

    def wait(self, timeout=20):
        end = time.monotonic() + timeout
        for t in self._threads:
            t.join(max(0, end - time.monotonic()))


# ---------------------- detection logic ----------------------
class Monitor:
    def __init__(self, cfg, alerts, events, beeper):
        self.cfg, self.alerts, self.events, self.beeper = cfg, alerts, events, beeper
        self.threshold, self.pitch_base = cfg.ear_threshold, DEFAULT_PITCH
        self.ear_hist = deque(maxlen=max(1, cfg.smoothing))
        self.perclos, self.yawns = deque(), deque()
        self.recalibrate() if cfg.calibrate else self._finish_calibration()

    def reset_timers(self):
        self.closed_since = self.yawn_since = self.head_since = self.no_face_since = None
        self.last_face = None
        self.yawn_counted = self.asleep_logged = False
        self.prev_level = "ok"
        self.ear_hist.clear()
        self.perclos.clear()

    def _finish_calibration(self):
        self.calibrating = False
        self.reset_timers()

    def recalibrate(self):
        self.calibrating = True
        self.calib_start, self.calib_ear, self.calib_pitch = None, [], []
        self.reset_timers()

    def update(self, lm, raw, display, now):
        """Process one frame. Returns (status_text, colour)."""
        c = self.cfg
        if lm is None:
            return self._no_face(raw, now)

        self.last_face, self.no_face_since = now, None
        h, w = raw.shape[:2]
        left, right = pts_of(lm, LEFT_EYE, w, h), pts_of(lm, RIGHT_EYE, w, h)
        raw_ear = (eye_aspect_ratio(left) + eye_aspect_ratio(right)) / 2.0
        self.ear_hist.append(raw_ear)
        ear = float(np.mean(self.ear_hist))
        mar, pitch = mouth_aspect_ratio(lm, w, h), head_pitch_ratio(lm)

        if self.calibrating:
            return self._calibrate(raw_ear, pitch, now)

        closed = ear < self.threshold
        if closed:
            if self.closed_since is None:
                self.closed_since = now
            closed_for = now - self.closed_since
        else:
            self.closed_since, closed_for, self.asleep_logged = None, 0.0, False

        # PERCLOS is only meaningful once enough of the window has been observed
        self.perclos.append((now, closed))
        while now - self.perclos[0][0] > c.perclos_window:
            self.perclos.popleft()
        perclos = sum(x for _, x in self.perclos) / len(self.perclos)
        perclos_ready = now - self.perclos[0][0] >= c.perclos_window * 0.5

        if mar > c.yawn_mar:
            if self.yawn_since is None:
                self.yawn_since = now
            if not self.yawn_counted and now - self.yawn_since >= c.yawn_seconds:
                self.yawn_counted = True
                self.yawns.append(now)
                self.events.write("yawn", f"mar={mar:.2f}")
        else:
            self.yawn_since, self.yawn_counted = None, False
        while self.yawns and now - self.yawns[0] > c.yawn_window:
            self.yawns.popleft()

        if abs(pitch - self.pitch_base) > c.head_delta:
            if self.head_since is None:
                self.head_since = now
        else:
            self.head_since = None

        reasons = []
        if perclos_ready and perclos >= c.perclos_warn:
            reasons.append(f"PERCLOS {perclos:.0%}")
        if len(self.yawns) >= c.yawn_count:
            reasons.append(f"{len(self.yawns)} yawns")
        if self.head_since is not None and now - self.head_since >= c.head_seconds:
            reasons.append("head tilted")

        if closed_for >= c.closed_seconds:
            level, text, color = "asleep", f"SLEEPING ({closed_for:.1f}s) WAKE UP!", RED
        elif reasons:
            level, text, color = "warning", "Drowsy: " + ", ".join(reasons), ORANGE
        elif closed:
            level, text, color = "ok", f"Eyes closed ({closed_for:.1f}s)", ORANGE
        else:
            level, text, color = "ok", "Awake", GREEN

        if level == "warning" and self.prev_level == "ok":
            self.beeper.beep()
            self.events.write("warning", ", ".join(reasons))
        self.prev_level = level

        if level == "asleep":
            self.beeper.beep(every=1.0)     # keeps sounding until the eyes open
            if not self.asleep_logged:
                self.asleep_logged = True
                self.events.write("asleep", f"closed={closed_for:.1f}s perclos={perclos:.0%}")
            if closed_for >= c.closed_seconds + c.escalate_seconds:
                self.alerts.trigger(
                    "asleep", f"Alert: {c.employee} appears to be asleep",
                    f"{c.employee} has had their eyes closed for {closed_for:.1f} seconds.\n"
                    f"PERCLOS (last {c.perclos_window:.0f}s): {perclos:.0%}\n"
                    f"Recent yawns: {len(self.yawns)}\n"
                    f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n(Automated monitor.)",
                    lambda: self._snapshot(raw))

        for eye in (left, right):
            cv2.polylines(display, [eye.astype(np.int32)], True, color, 2)
        put(display, f"EAR {ear:.2f} / {self.threshold:.2f}   MAR {mar:.2f}", 10, 62, WHITE)
        put(display, f"PERCLOS {perclos:.0%}   Yawns {len(self.yawns)}", 10, 88, WHITE)
        return text, color

    def _no_face(self, raw, now):
        c = self.cfg
        self.ear_hist.clear()
        if (self.closed_since is not None and self.last_face is not None
                and now - self.last_face <= c.face_grace):
            return f"Tracking flicker ({now - self.closed_since:.1f}s)", ORANGE
        self.closed_since = self.yawn_since = self.head_since = None
        self.asleep_logged = False
        if self.calibrating:        # restart calibration once the face is back
            self.calib_start, self.calib_ear, self.calib_pitch = None, [], []
            return "Calibrating: face the camera", ORANGE
        if self.no_face_since is None:
            self.no_face_since = now
        gone = now - self.no_face_since
        if c.no_face_alert > 0 and gone >= c.no_face_alert:
            self.beeper.beep(every=2.0)
            if self.alerts.trigger(
                    "no_face", f"Alert: {c.employee} not visible",
                    f"{c.employee} has not been visible for {gone:.0f} seconds.",
                    lambda: self._snapshot(raw)):
                self.events.write("no_face_alert", f"{gone:.0f}s")
            return f"NOT VISIBLE ({gone:.0f}s)", RED
        return "No face detected", GREY

    def _calibrate(self, raw_ear, pitch, now):
        if self.calib_start is None:
            self.calib_start = now
        self.calib_ear.append(raw_ear)
        self.calib_pitch.append(pitch)
        left = self.cfg.calib_seconds - (now - self.calib_start)
        if left > 0 or len(self.calib_ear) < CALIBRATION_MIN_SAMPLES:
            return f"Calibrating: eyes open, look ahead ({max(0, left):.0f}s)", ORANGE
        normal = float(np.percentile(self.calib_ear, 70))     # ignores blinks
        self.threshold = min(max(normal * CALIBRATION_RATIO, THRESHOLD_MIN), THRESHOLD_MAX)
        self.pitch_base = float(np.median(self.calib_pitch))
        self._finish_calibration()
        detail = f"open EAR {normal:.3f}, threshold {self.threshold:.3f}, pitch {self.pitch_base:.2f}"
        log.info("Calibrated: %s", detail)
        self.events.write("calibrated", detail)
        return "Awake", GREEN

    def _snapshot(self, raw):
        ok, buf = cv2.imencode(".jpg", raw)
        if not ok:
            return None
        jpeg = buf.tobytes()
        if self.cfg.save_snapshots:
            folder = Path("snapshots")
            folder.mkdir(exist_ok=True)
            (folder / f"{time.strftime('%Y%m%d_%H%M%S')}.jpg").write_bytes(jpeg)
        return jpeg if self.cfg.attach_snapshot else None


# ---------------------- camera and model ----------------------
def create_landmarker(path):
    model = Path(path)
    if not model.exists():
        log.info("Downloading face model (first run only)...")
        temp = model.with_suffix(".part")
        try:
            urllib.request.urlretrieve(MODEL_URL, temp)
            temp.replace(model)
        except OSError as exc:
            raise SystemExit(f"Model download failed: {exc}\nDownload {MODEL_URL}\nand save it as {model}")
    vision = mp.tasks.vision
    return vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        # loading from bytes avoids path problems on Windows
        base_options=mp.tasks.BaseOptions(model_asset_buffer=model.read_bytes()),
        running_mode=vision.RunningMode.VIDEO, num_faces=1))


def run(cfg, monitor, alerts, beeper):
    landmarker = create_landmarker(cfg.model_path)
    cap = cv2.VideoCapture(cfg.camera_index)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {cfg.camera_index}")
    title, paused, failures, last_ms = "Drowsiness Monitor", False, 0, 0
    try:
        while True:
            ok, raw = cap.read()
            if not ok:
                failures += 1
                if failures >= 30:
                    log.warning("Camera lost, reconnecting...")
                    cap.release()
                    time.sleep(2)
                    cap = cv2.VideoCapture(cfg.camera_index)
                    failures = 0
                    monitor.reset_timers()
                time.sleep(0.05)
                continue
            failures = 0
            display = cv2.flip(raw, 1)
            if paused:
                text, color = "PAUSED", GREY
            else:
                rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                last_ms = max(last_ms + 1, int(time.monotonic() * 1000))
                faces = landmarker.detect_for_video(image, last_ms).face_landmarks
                # analyse the mirrored image so the eye outlines line up with the display
                clean = display.copy()
                text, color = monitor.update(faces[0] if faces else None, clean, display,
                                             time.monotonic())
            put(display, text, 10, 32, color, 0.8)
            footer = f"q quit  p pause  c calibrate  m {'unmute' if beeper.muted else 'mute'}"
            if alerts.cooldown_remaining():
                footer += f"  | cooldown {alerts.cooldown_remaining()}s"
            put(display, footer, 10, display.shape[0] - 12, WHITE, 0.5)
            cv2.imshow(title, display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("p"):
                paused = not paused
                monitor.reset_timers()
                monitor.events.write("paused" if paused else "resumed")
            elif key == ord("c"):
                monitor.recalibrate()
            elif key == ord("m"):
                beeper.muted = not beeper.muted
    finally:
        cap.release()
        cv2.destroyAllWindows()
        landmarker.close()


# ---------------------- main ----------------------
def main():
    parser = argparse.ArgumentParser(description="Employee drowsiness monitor")
    parser.add_argument("--test-alert", action="store_true", help="send a test alert and exit")
    args = parser.parse_args()

    cfg = Config()
    events = EventLog(cfg.log_file)
    alerts = AlertDispatcher(cfg, build_channels(cfg), events)

    if args.test_alert:
        alerts.trigger("test", "Test alert", f"Drowsiness monitor test for {cfg.employee}.")
        alerts.wait()
        return
    if not alerts.channels:
        log.warning("No alert channel configured: only local warnings will work.")

    beeper = Beeper(cfg.beep)
    events.write("session_start", cfg.employee)
    try:
        run(cfg, Monitor(cfg, alerts, events, beeper), alerts, beeper)
    except KeyboardInterrupt:
        pass
    finally:
        alerts.wait()
        summary = ", ".join(f"{k}={v}" for k, v in events.counts.items() if k != "session_start")
        events.write("session_end", summary)
        log.info("Session ended. %s", summary)


if __name__ == "__main__":
    main()
