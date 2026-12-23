"""
Employee Drowsiness Detector (Advanced)
---------------------------------------
Signals:   eye closure (EAR), PERCLOS fatigue score, yawns (MAR), head position
Alerts:    email, Telegram, Slack/Discord-style webhook (any combination)
Extras:    per-person calibration, escalation (on-screen warning + beep, then alert),
           CSV event log, optional snapshots, pause / recalibrate / mute hotkeys

Run:  python drowsiness_alert.py
Keys: q quit | p pause | c recalibrate | m mute beep
"""

from __future__ import annotations

import csv
import json
import logging
import os
import smtplib
import ssl
import threading
import time
import urllib.request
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

    # Eye closure
    closed_seconds: float = _env("EYES_CLOSED_SECONDS", 3.0, float)
    ear_threshold: float = _env("EAR_THRESHOLD", 0.21, float)
    smoothing: int = _env("EAR_SMOOTHING_WINDOW", 5, int)
    face_grace: float = _env("MAX_MISSING_FACE_SECONDS", 0.35, float)

    # Calibration
    calibrate: bool = _env("CALIBRATE", True, _flag)
    calib_seconds: float = _env("CALIBRATION_SECONDS", 5.0, float)

    # Fatigue signals (these raise a warning, they do not email by default)
    perclos_window: float = _env("PERCLOS_WINDOW_SECONDS", 60.0, float)
    perclos_warn: float = _env("PERCLOS_WARN", 0.15, float)       # 15% of the window
    yawn_mar: float = _env("YAWN_MAR", 0.60, float)
    yawn_seconds: float = _env("YAWN_SECONDS", 1.2, float)
    yawn_window: float = _env("YAWN_WINDOW_SECONDS", 600.0, float)
    yawn_count: int = _env("YAWN_WARN_COUNT", 3, int)
    head_delta: float = _env("HEAD_DELTA", 0.12, float)
    head_seconds: float = _env("HEAD_SECONDS", 3.0, float)
    no_face_alert: float = _env("NO_FACE_ALERT_SECONDS", 0.0, float)  # 0 = disabled

    # Alerts
    cooldown: int = _env("ALERT_COOLDOWN_SECONDS", 300, int)
    retry: int = _env("ALERT_RETRY_SECONDS", 30, int)
    beep: bool = _env("BEEP", True, _flag)
    save_snapshots: bool = _env("SAVE_SNAPSHOTS", False, _flag)
    attach_snapshot: bool = _env("ATTACH_SNAPSHOT", False, _flag)
    log_file: str = _env("EVENT_LOG", "events.csv")

    # Email
    smtp_server: str = _env("SMTP_SERVER", "smtp.gmail.com")
    smtp_port: int = _env("SMTP_PORT", 587, int)
    sender: str = _env("SENDER_EMAIL", "")
    password: str = _env("SENDER_PASSWORD", "")
    boss: str = _env("BOSS_EMAIL", "")

    # Telegram and webhook (optional)
    tg_token: str = _env("TELEGRAM_BOT_TOKEN", "")
    tg_chat: str = _env("TELEGRAM_CHAT_ID", "")
    webhook: str = _env("WEBHOOK_URL", "")


CFG = Config()
CALIBRATION_RATIO = 0.75
THRESHOLD_MIN, THRESHOLD_MAX = 0.14, 0.26
DEFAULT_PITCH = 0.55
# ========================================================

LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
GREEN, ORANGE, RED, GREY, WHITE = (0, 255, 0), (0, 165, 255), (0, 0, 255), (128, 128, 128), (255, 255, 255)


# ---------------------- geometry ----------------------
def pts_of(lm, indices, w, h):
    return np.array([(lm[i].x * w, lm[i].y * h) for i in indices], dtype=np.float64)


def eye_aspect_ratio(p):
    horiz = np.linalg.norm(p[0] - p[3])
    if horiz <= 1e-6:
        return 0.0
    return float((np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])) / (2.0 * horiz))


def mouth_aspect_ratio(lm, w, h):
    p = pts_of(lm, [78, 308, 13, 14], w, h)      # corners, upper lip, lower lip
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
    """Append-only CSV log of everything that happens in a session."""

    def __init__(self, path):
        self.path, self._lock = Path(path), threading.Lock()
        if not self.path.exists():
            with self.path.open("w", newline="") as f:
                csv.writer(f).writerow(["timestamp", "event", "detail"])

    def write(self, event, detail=""):
        with self._lock, self.path.open("a", newline="") as f:
            csv.writer(f).writerow([time.strftime("%Y-%m-%d %H:%M:%S"), event, detail])


class Beeper:
    def __init__(self, enabled):
        self.muted = not enabled

    def beep(self):
        if not self.muted:
            threading.Thread(target=self._play, daemon=True).start()

    @staticmethod
    def _play():
        try:
            import winsound
            winsound.Beep(1000, 400)
        except ImportError:
            print("\a", end="", flush=True)


# ---------------------- alert channels ----------------------
def send_email(c, subject, body, jpeg):
    msg = EmailMessage()
    msg["Subject"], msg["From"], msg["To"] = subject, c.sender, c.boss
    msg.set_content(body)
    if jpeg:
        msg.add_attachment(jpeg, maintype="image", subtype="jpeg", filename="snapshot.jpg")
    with smtplib.SMTP(c.smtp_server, c.smtp_port, timeout=15) as server:
        server.starttls(context=ssl.create_default_context())
        server.login(c.sender, c.password)
        server.send_message(msg)


def _post_json(url, payload):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=10).read()


def send_telegram(c, subject, body, jpeg):
    _post_json(f"https://api.telegram.org/bot{c.tg_token}/sendMessage",
               {"chat_id": c.tg_chat, "text": f"{subject}\n{body}"})


def send_webhook(c, subject, body, jpeg):
    text = f"*{subject}*\n{body}"
    _post_json(c.webhook, {"text": text, "content": text})    # Slack and Discord formats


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
    """Sends alerts to every channel in the background, with a cooldown per alert type."""

    def __init__(self, cfg, channels, events):
        self.cfg, self.channels, self.events = cfg, channels, events
        self._next, self._lock = {}, threading.Lock()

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
        threading.Thread(target=self._deliver, args=(kind, subject, body, jpeg), daemon=True).start()
        return True

    def _deliver(self, kind, subject, body, jpeg):
        if not self.channels:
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
        else:                                   # every channel failed: allow a quick retry
            with self._lock:
                self._next[kind] = time.monotonic() + self.cfg.retry
            self.events.write("alert_failed", f"{kind}, retry in {self.cfg.retry}s")


# ---------------------- detection logic ----------------------
class Monitor:
    def __init__(self, cfg, alerts, events, beeper):
        self.cfg, self.alerts, self.events, self.beeper = cfg, alerts, events, beeper
        self.threshold, self.pitch_base = cfg.ear_threshold, DEFAULT_PITCH
        self.ear_hist = deque(maxlen=max(1, cfg.smoothing))
        self.perclos, self.yawns = deque(), deque()
        self.prev_level = "ok"
        self.last_face = None
        self.calibrating = cfg.calibrate
        self.calib_start, self.calib_ear, self.calib_pitch = None, [], []
        self.reset_timers()

    def reset_timers(self):
        self.closed_since = self.yawn_since = self.head_since = self.no_face_since = None
        self.yawn_counted = self.asleep_logged = False
        self.ear_hist.clear()
        self.perclos.clear()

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

        # --- eye closure and PERCLOS ---
        closed_now = ear < self.threshold
        if closed_now:
            if self.closed_since is None:
                self.closed_since = now
            closed_for = now - self.closed_since
        else:
            self.closed_since, closed_for, self.asleep_logged = None, 0.0, False
        self.perclos.append((now, closed_now))
        while self.perclos and now - self.perclos[0][0] > c.perclos_window:
            self.perclos.popleft()
        perclos = sum(1 for _, x in self.perclos if x) / len(self.perclos)

        # --- yawns ---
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

        # --- head position ---
        if abs(pitch - self.pitch_base) > c.head_delta:
            if self.head_since is None:
                self.head_since = now
        else:
            self.head_since = None
        head_flag = self.head_since is not None and now - self.head_since >= c.head_seconds

        # --- decide level ---
        reasons = []
        if perclos >= c.perclos_warn:
            reasons.append(f"PERCLOS {perclos:.0%}")
        if len(self.yawns) >= c.yawn_count:
            reasons.append(f"{len(self.yawns)} yawns")
        if head_flag:
            reasons.append("head tilted")

        if closed_for >= c.closed_seconds:
            level, text, color = "asleep", f"SLEEPING ({closed_for:.1f}s)", RED
        elif reasons:
            level, text, color = "warning", "Drowsy: " + ", ".join(reasons), ORANGE
        elif closed_for > 0:
            level, text, color = "ok", f"Eyes closed ({closed_for:.1f}s)", ORANGE
        else:
            level, text, color = "ok", "Awake", GREEN

        if level != self.prev_level:
            if level == "warning":
                self.beeper.beep()
                self.events.write("warning", ", ".join(reasons))
            elif level == "asleep":
                self.beeper.beep()
        self.prev_level = level

        if level == "asleep":
            if not self.asleep_logged:
                self.asleep_logged = True
                self.events.write("asleep", f"closed={closed_for:.1f}s perclos={perclos:.0%}")
            name = c.employee
            self.alerts.trigger(
                "asleep", f"Alert: {name} appears to be asleep",
                f"{name} has had their eyes closed for {closed_for:.1f} seconds and may be "
                f"asleep.\nFatigue score (PERCLOS, last {c.perclos_window:.0f}s): {perclos:.0%}\n"
                f"Yawns in the last {c.yawn_window / 60:.0f} min: {len(self.yawns)}\n"
                f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n(Automated drowsiness monitor.)",
                lambda: self._snapshot(raw),
            )

        eye_color = color if level != "ok" or closed_for > 0 else GREEN
        for eye in (left, right):
            cv2.polylines(display, [eye.astype(np.int32)], True, eye_color, 2)
        put(display, f"EAR {ear:.2f} / thresh {self.threshold:.2f}   MAR {mar:.2f}", 10, 62, WHITE)
        put(display, f"PERCLOS {perclos:.0%}   Yawns {len(self.yawns)}", 10, 88, WHITE)
        return text, color

    def _no_face(self, raw, now):
        c = self.cfg
        self.ear_hist.clear()
        if (self.closed_since is not None and self.last_face is not None
                and now - self.last_face <= c.face_grace):
            return f"Tracking flicker ({now - self.closed_since:.1f}s)", ORANGE
        self.closed_since = self.yawn_since = self.head_since = None
        if self.no_face_since is None:
            self.no_face_since = now
        gone = now - self.no_face_since
        if c.no_face_alert > 0 and gone >= c.no_face_alert:
            if self.alerts.trigger(
                "no_face", f"Alert: {c.employee} not visible",
                f"{c.employee} has not been visible to the camera for {gone:.0f} seconds.",
                lambda: self._snapshot(raw),
            ):
                self.events.write("no_face_alert", f"{gone:.0f}s")
            return f"NOT VISIBLE ({gone:.0f}s)", RED
        return "No face detected", GREY

    def _calibrate(self, raw_ear, pitch, now):
        if self.calib_start is None:
            self.calib_start = now
        self.calib_ear.append(raw_ear)
        self.calib_pitch.append(pitch)
        left = self.cfg.calib_seconds - (now - self.calib_start)
        if left > 0:
            return f"Calibrating: eyes open, look ahead ({left:.0f}s)", ORANGE
        normal = float(np.median(self.calib_ear))
        self.threshold = min(max(normal * CALIBRATION_RATIO, THRESHOLD_MIN), THRESHOLD_MAX)
        self.pitch_base = float(np.median(self.calib_pitch))
        self.calibrating = False
        self.reset_timers()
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


# ---------------------- main ----------------------
def main():
    cfg = CFG
    if not hasattr(mp, "solutions") or
