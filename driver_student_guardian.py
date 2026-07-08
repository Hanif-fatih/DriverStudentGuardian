#!/usr/bin/env python3
"""
Study Guardian v4.0 — Real-Time Drowsiness + Gaze Monitor
Display  : PySide6 QPainter — anti-aliased, radial gradients, smooth curves
Detection: MediaPipe Face Mesh (478 landmarks, sub-pixel iris) → dlib → Haar cascade
Enhancement: GPU bilateral (cv2.cuda) → Lanczos4/SR upscale → unsharp mask → CLAHE
Gaze direction estimated from iris centroid relative to eye-corner baseline.

Driver safety:
  Mount a USB camera on the dashboard (60–80 cm, driver face).
  Use --camera 1.  Wire _enter_sleep / _exit_sleep to serial/GPIO for
  throttle control and seat vibration motor (PWM ramp).
"""

import cv2
import numpy as np
import time
import threading
import queue
import platform
import argparse
import logging
import os
import sys
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field
from typing import Optional, Tuple, List, Deque
from enum import Enum
from collections import deque

from PySide6.QtWidgets import QApplication, QMainWindow, QWidget
from PySide6.QtCore import Qt, QTimer, QRectF, QPointF
from PySide6.QtGui import (
    QPainter, QPainterPath, QColor, QPen, QBrush,
    QFont, QFontMetrics, QFontDatabase,
    QLinearGradient, QRadialGradient,
    QImage, QPixmap, QPolygonF,
)

try:
    import mediapipe as mp
    MP_AVAILABLE = True
except ImportError:
    MP_AVAILABLE = False

try:
    import dlib
    DLIB_AVAILABLE = True
except ImportError:
    DLIB_AVAILABLE = False

try:
    import pygame
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False


CAPTURE_WIDTH    = 640
CAPTURE_HEIGHT   = 480
PROCESS_WIDTH    = 320
PROCESS_HEIGHT   = 240
DISPLAY_FPS      = 30
EAR_WINDOW       = 16
GAZE_SMOOTH      = 10
QUEUE_MAX        = 2


class EyeState(Enum):
    OPEN    = "OPEN"
    CLOSED  = "CLOSED"
    UNKNOWN = "UNKNOWN"


# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class IrisInfo:
    cx: int
    cy: int
    r:  int


@dataclass
class GazeInfo:
    """
    h_ratio : 0.0 = iris at inner corner  … 1.0 = iris at outer corner
    v_ratio : 0.0 = iris at top of eye    … 1.0 = iris at bottom of eye
    Both are pre-averaged across both eyes and smoothed over GAZE_SMOOTH frames.
    """
    h_ratio: float = 0.5
    v_ratio: float = 0.5

    @property
    def h_label(self) -> str:
        if self.h_ratio < 0.38: return "LEFT"
        if self.h_ratio > 0.62: return "RIGHT"
        return "CENTER"

    @property
    def v_label(self) -> str:
        if self.v_ratio < 0.35: return "UP"
        if self.v_ratio > 0.65: return "DOWN"
        return "CENTER"

    @property
    def label(self) -> str:
        h, v = self.h_label, self.v_label
        if h == "CENTER" and v == "CENTER": return "CENTER"
        if h == "CENTER": return v
        if v == "CENTER": return h
        return f"{v}-{h}"


@dataclass
class TrackResult:
    ear:           float                = 0.0
    state:         EyeState             = EyeState.UNKNOWN
    face_detected: bool                 = False
    left_eye:      Optional[np.ndarray] = None
    right_eye:     Optional[np.ndarray] = None
    left_iris:     Optional[IrisInfo]   = None
    right_iris:    Optional[IrisInfo]   = None
    gaze:          Optional[GazeInfo]   = None
    face_rect:     Optional[Tuple]      = None
    scale:         float                = 1.0


@dataclass
class SessionStats:
    total_frames:   int   = 0
    sleep_events:   int   = 0
    blink_count:    int   = 0
    closed_frames:  int   = 0
    no_face_frames: int   = 0
    is_sleeping:    bool  = False
    alarm_active:   bool  = False
    last_alarm_ts:  float = 0.0
    start_time:     float = field(default_factory=time.time)
    fps:            float = 0.0
    ear_history:    Deque = field(default_factory=lambda: deque(maxlen=EAR_WINDOW))
    ear_sparkline:  Deque = field(default_factory=lambda: deque(maxlen=80))
    gaze_history:   Deque = field(default_factory=lambda: deque(maxlen=GAZE_SMOOTH))
    _prev_state:    EyeState = field(default=EyeState.UNKNOWN, init=False, repr=False)
    _blink_armed:   bool     = field(default=False,            init=False, repr=False)

    def smoothed_ear(self) -> float:
        if not self.ear_history:
            return 0.0
        return sum(self.ear_history) / len(self.ear_history)

    def smoothed_gaze(self) -> Optional[GazeInfo]:
        if not self.gaze_history:
            return None
        h = sum(g.h_ratio for g in self.gaze_history) / len(self.gaze_history)
        v = sum(g.v_ratio for g in self.gaze_history) / len(self.gaze_history)
        return GazeInfo(h_ratio=h, v_ratio=v)

    def register_blink(self, state: EyeState, face_present: bool) -> None:
        if not face_present:
            self._blink_armed = False
            self._prev_state  = EyeState.UNKNOWN
            return
        if state == EyeState.CLOSED and self._prev_state == EyeState.OPEN:
            self._blink_armed = True
        elif state == EyeState.OPEN and self._blink_armed:
            self.blink_count += 1
            self._blink_armed = False
        elif state == EyeState.UNKNOWN:
            self._blink_armed = False
        self._prev_state = state


# ── Image Enhancement (GPU-aware) ─────────────────────────────────────────────

class ImageEnhancer:
    """
    Stage 1: Bilateral denoise   — sensor noise removal, edge-preserving
    Stage 2: 2× upscale          — CUDA resize (GPU) or Lanczos4 (CPU)
    Stage 3: Unsharp mask        — sharpness recovery
    Stage 4: CLAHE               — local contrast on luminance channel

    GPU (cv2.cuda) is used for stages 1–2 when a CUDA device is present.
    Falls back to CPU on any runtime failure.
    """

    def __init__(self, scale: int = 2, model_path: Optional[str] = None):
        self._scale = max(1, scale)
        self._sr    = None
        self._clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        self._cuda  = self._init_cuda()
        self._label = self._build_label()
        self._init_sr(model_path)

    # ── GPU init ──

    def _init_cuda(self) -> bool:
        if not hasattr(cv2, "cuda"):
            return False
        try:
            n = cv2.cuda.getCudaEnabledDeviceCount()
            if n > 0:
                info = cv2.cuda.DeviceInfo(0)
                logging.info(f"CUDA GPU: {info.name()} — GPU enhancement active")
                return True
        except Exception as exc:
            logging.debug(f"CUDA check failed: {exc}")
        return False

    def _build_label(self) -> str:
        prefix = "GPU" if self._cuda else "CPU"
        return f"{prefix} · Lanczos4 ×{self._scale}"

    @property
    def cuda(self) -> bool:
        return self._cuda

    @property
    def label(self) -> str:
        return self._label

    # ── DNN super-resolution ──

    def _init_sr(self, hint: Optional[str]) -> None:
        if not hasattr(cv2, "dnn_superres"):
            return
        candidates: List[Tuple[str, str]] = []
        if hint:
            name = "FSRCNN" if "FSRCNN" in hint.upper() else "ESPCN"
            candidates.append((name, hint))
        for name in ("FSRCNN", "ESPCN"):
            for base in ("assets/models", "models", "."):
                candidates.append((name, f"{base}/{name}_x{self._scale}.pb"))

        sr = cv2.dnn_superres.DnnSuperResImpl_create()
        for name, path in candidates:
            if not Path(path).exists():
                continue
            try:
                sr.readModel(path)
                sr.setModel(name.lower(), self._scale)
                self._sr    = sr
                prefix      = "GPU" if self._cuda else "CPU"
                self._label = f"{prefix} · {name} ×{self._scale}"
                logging.info(f"DNN SR: {self._label} ({path})")
                return
            except Exception as exc:
                logging.debug(f"SR load failed {path}: {exc}")

    # ── Public entry point ──

    def process(self, frame: np.ndarray) -> np.ndarray:
        if self._cuda:
            try:
                return self._process_gpu(frame)
            except Exception as exc:
                logging.warning(f"GPU enhancement error — switching to CPU: {exc}")
                self._cuda  = False
                self._label = self._label.replace("GPU", "CPU")
        return self._process_cpu(frame)

    # ── GPU pipeline ──

    def _process_gpu(self, frame: np.ndarray) -> np.ndarray:
        gpu = cv2.cuda_GpuMat()
        gpu.upload(frame)

        # Bilateral filter on GPU
        # Use positional args — keyword names differ across CUDA OpenCV builds
        gpu = cv2.cuda.bilateralFilter(gpu, 3, 40, 40)

        # Upscale on GPU
        # INTER_LANCZOS4 is unsupported in cv2.cuda; INTER_CUBIC is the
        # highest quality mode available and is fast on GPU.
        if self._scale > 1 and self._sr is None:
            h, w = frame.shape[:2]
            gpu = cv2.cuda.resize(gpu, (w * self._scale, h * self._scale),
                                  interpolation=cv2.INTER_CUBIC)

        result = gpu.download()

        # DNN SR runs on CPU even in GPU mode (model is on CPU)
        if self._scale > 1 and self._sr is not None:
            try:
                result = self._sr.upsample(result)
            except Exception:
                h, w = result.shape[:2]
                result = cv2.resize(result, (w * self._scale, h * self._scale),
                                    interpolation=cv2.INTER_LANCZOS4)

        return self._sharpen_clahe(result)

    # ── CPU pipeline ──

    def _process_cpu(self, frame: np.ndarray) -> np.ndarray:
        frame = cv2.bilateralFilter(frame, d=3, sigmaColor=40, sigmaSpace=40)

        if self._scale > 1:
            h, w = frame.shape[:2]
            if self._sr is not None:
                try:
                    frame = self._sr.upsample(frame)
                except Exception:
                    frame = cv2.resize(frame, (w * self._scale, h * self._scale),
                                       interpolation=cv2.INTER_LANCZOS4)
            else:
                frame = cv2.resize(frame, (w * self._scale, h * self._scale),
                                   interpolation=cv2.INTER_LANCZOS4)

        return self._sharpen_clahe(frame)

    def _sharpen_clahe(self, frame: np.ndarray) -> np.ndarray:
        blur  = cv2.GaussianBlur(frame, (0, 0), sigmaX=1.3)
        frame = cv2.addWeighted(frame, 1.50, blur, -0.50, 0)

        lab     = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l       = self._clahe.apply(l)
        return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


class EnhancerThread(threading.Thread):
    """Background thread — always drops stale frames; never builds a backlog."""

    def __init__(self, enhancer: ImageEnhancer):
        super().__init__(daemon=True, name="EnhancerThread")
        self._enhancer         = enhancer
        self._in:  queue.Queue = queue.Queue(maxsize=2)
        self._out: queue.Queue = queue.Queue(maxsize=2)
        self._stop             = threading.Event()

    def submit(self, frame: np.ndarray) -> None:
        if self._in.full():
            try: self._in.get_nowait()
            except queue.Empty: pass
        try: self._in.put_nowait(frame)
        except queue.Full: pass

    def latest(self) -> Optional[np.ndarray]:
        result = None
        while True:
            try: result = self._out.get_nowait()
            except queue.Empty: break
        return result

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        while not self._stop.is_set():
            try:
                frame = self._in.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                enhanced = self._enhancer.process(frame)
            except Exception as exc:
                logging.warning(f"EnhancerThread: skipped frame ({exc})")
                continue
            if self._out.full():
                try: self._out.get_nowait()
                except queue.Empty: pass
            try: self._out.put_nowait(enhanced)
            except queue.Full: pass


# ── Alarm Manager ─────────────────────────────────────────────────────────────

class AlarmManager:

    def __init__(self, sound_file: Optional[str] = None):
        self._lock    = threading.Lock()
        self._playing = False
        self._thread: Optional[threading.Thread] = None
        self._sound:  Optional[Path] = None
        self._pg_ok   = False

        for c in ([sound_file] if sound_file else []) + [
            "assets/sounds/alarm.mp3", "assets/sounds/alarm.wav",
            "sounds/alarm.mp3", "sounds/alarm.wav",
            "alarm.mp3", "alarm.wav",
        ]:
            if c and Path(c).exists():
                self._sound = Path(c)
                break

        self._init_pygame()

    def _init_pygame(self) -> None:
        if not PYGAME_AVAILABLE:
            return
        try:
            pygame.mixer.quit()
            time.sleep(0.05)
            pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=2048)
            self._pg_ok = True
        except Exception:
            try:
                pygame.mixer.init()
                self._pg_ok = True
            except Exception:
                pass

    def play(self) -> None:
        with self._lock:
            if self._playing:
                return
            self._playing = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        with self._lock:
            if not self._playing:
                return
            self._playing = False
        if PYGAME_AVAILABLE and self._pg_ok:
            try: pygame.mixer.music.stop()
            except Exception: pass
        if self._thread:
            self._thread.join(timeout=1.0)

    @property
    def sound_label(self) -> str:
        return str(self._sound) if self._sound else "system beep"

    def _loop(self) -> None:
        if self._sound and self._pg_ok and PYGAME_AVAILABLE:
            if self._play_custom():
                return
        self._beep_loop()

    def _play_custom(self) -> bool:
        try:
            pygame.mixer.music.load(str(self._sound))
            pygame.mixer.music.set_volume(1.0)
            pygame.mixer.music.play(-1)
            while self._playing and pygame.mixer.music.get_busy():
                time.sleep(0.05)
            pygame.mixer.music.stop()
            return True
        except Exception:
            return False

    def _beep_loop(self) -> None:
        system = platform.system()
        tick   = 0
        while self._playing:
            try:
                if system == "Windows":
                    import winsound
                    winsound.Beep(800 + 400 * (tick % 2), 250)
                else:
                    print('\a', end='', flush=True)
                    if system == "Linux":
                        os.system('beep -f 800 -l 250 2>/dev/null &')
            except Exception:
                pass
            tick += 1
            time.sleep(0.45)


# ── MediaPipe Tracker (primary backend) ───────────────────────────────────────

class MediaPipeTracker:
    """
    Uses MediaPipe Face Mesh with refine_landmarks=True.
    Provides 478 landmarks: 468 face + 5 right-iris + 5 left-iris.
    Sub-pixel iris centers give accurate gaze direction.

    Landmark index reference (MediaPipe camera-coordinate convention):
      Right eye contour : [33,7,163,144,145,153,154,155,133,173,157,158,159,160,161,246]
      Left  eye contour : [362,382,381,380,374,373,390,249,263,466,388,387,386,385,384,398]
      Right eye EAR 6pt : [33, 160, 158, 133, 153, 144]
      Left  eye EAR 6pt : [362,385, 387, 263, 373, 380]
      Right iris (center+ring): [468,469,470,471,472]
      Left  iris (center+ring): [473,474,475,476,477]
      Right eye corners (h-gaze baseline): inner=133, outer=33
      Left  eye corners (h-gaze baseline): inner=362, outer=263
    """

    _R_EYE  = [33,7,163,144,145,153,154,155,133,173,157,158,159,160,161,246]
    _L_EYE  = [362,382,381,380,374,373,390,249,263,466,388,387,386,385,384,398]
    _R_EAR6 = [33, 160, 158, 133, 153, 144]
    _L_EAR6 = [362, 385, 387, 263, 373, 380]
    _R_IRIS = [468, 469, 470, 471, 472]   # [0] = center
    _L_IRIS = [473, 474, 475, 476, 477]   # [0] = center

    def __init__(self, threshold: float):
        self.threshold = threshold
        self._mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode         = False,
            max_num_faces             = 1,
            refine_landmarks          = True,   # enables iris landmarks 468-477
            min_detection_confidence  = 0.5,
            min_tracking_confidence   = 0.5,
        )

    def close(self) -> None:
        try: self._mesh.close()
        except Exception: pass

    @staticmethod
    def _ear(pts: np.ndarray) -> float:
        A = np.linalg.norm(pts[1] - pts[5])
        B = np.linalg.norm(pts[2] - pts[4])
        C = np.linalg.norm(pts[0] - pts[3])
        return (A + B) / (2.0 * C) if C > 0 else 0.0

    def _iris_info(self, pts_px: np.ndarray, iris_idx: List[int]) -> IrisInfo:
        iris_pts = pts_px[iris_idx]
        cx, cy   = float(iris_pts[0, 0]), float(iris_pts[0, 1])
        # radius = mean distance from centre to the 4 ring points
        dists = [np.linalg.norm(iris_pts[i] - iris_pts[0]) for i in range(1, 5)]
        r     = max(4, int(np.mean(dists)))
        return IrisInfo(int(cx), int(cy), r)

    def _gaze_ratio(self, pts_px: np.ndarray,
                    iris_idx: List[int],
                    contour_idx: List[int]) -> Tuple[float, float]:
        """
        Normalise iris position within the full eye bounding box.
        Using the full contour (not just two corner points) keeps both eyes
        consistent: when the person looks in any direction both h_ratios
        move together, so a simple average gives the correct result.
          h_ratio 0 = iris at left edge of eye on screen
          h_ratio 1 = iris at right edge of eye on screen
          v_ratio 0 = iris at top, 1 = bottom
        Because the frame is mirrored (CaptureThread flips it), both eyes
        shift in the same screen direction when the person moves their gaze.
        """
        iris_c  = pts_px[iris_idx[0]]
        eye_pts = pts_px[contour_idx]

        x_min, x_max = eye_pts[:, 0].min(), eye_pts[:, 0].max()
        y_min, y_max = eye_pts[:, 1].min(), eye_pts[:, 1].max()

        h_ratio = (iris_c[0] - x_min) / max(x_max - x_min, 1.0)
        v_ratio = (iris_c[1] - y_min) / max(y_max - y_min, 1.0)

        return float(np.clip(h_ratio, 0.0, 1.0)), float(np.clip(v_ratio, 0.0, 1.0))

    def detect(self, frame_bgr: np.ndarray,
               smoothed_ear: float = 0.0) -> TrackResult:
        h, w   = frame_bgr.shape[:2]
        rgb    = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self._mesh.process(rgb)

        r = TrackResult(scale=1.0)
        if not result.multi_face_landmarks:
            return r

        r.face_detected = True
        lm     = result.multi_face_landmarks[0].landmark
        pts    = np.array([[p.x * w, p.y * h] for p in lm], dtype=np.float32)
        pts_i  = pts.astype(np.int32)

        r.left_eye  = pts_i[self._L_EYE]
        r.right_eye = pts_i[self._R_EYE]

        l_ear = self._ear(pts[self._L_EAR6])
        r_ear = self._ear(pts[self._R_EAR6])
        r.ear   = (l_ear + r_ear) / 2.0
        r.state = EyeState.OPEN if r.ear >= self.threshold else EyeState.CLOSED

        # Iris — only available when refine_landmarks=True (len > 468)
        if len(lm) > 477:
            r.left_iris  = self._iris_info(pts, self._L_IRIS)
            r.right_iris = self._iris_info(pts, self._R_IRIS)

            r_h, r_v = self._gaze_ratio(pts, self._R_IRIS, self._R_EYE)
            l_h, l_v = self._gaze_ratio(pts, self._L_IRIS, self._L_EYE)
            r.gaze   = GazeInfo(h_ratio=(r_h + l_h) / 2,
                                v_ratio=(r_v + l_v) / 2)

        x_all = pts[:, 0]; y_all = pts[:, 1]
        r.face_rect = (int(x_all.min()), int(y_all.min()),
                       int(x_all.max() - x_all.min()),
                       int(y_all.max() - y_all.min()))
        return r


# ── dlib / Haar Fallback Tracker ──────────────────────────────────────────────

class FallbackTracker:
    """dlib 68-point predictor when available, Haar cascades otherwise."""

    LEFT_IDX  = list(range(36, 42))
    RIGHT_IDX = list(range(42, 48))

    def __init__(self, threshold: float):
        self.threshold        = threshold
        self._frame_idx       = 0
        self._cache: Optional[TrackResult] = None
        self._detect_interval = 2
        self._init_dlib()
        self._init_haar()

    def _init_dlib(self) -> None:
        self._detector  = None
        self._predictor = None
        if not DLIB_AVAILABLE:
            return
        try:
            self._detector = dlib.get_frontal_face_detector()
            for p in [
                "assets/models/shape_predictor_68_face_landmarks.dat",
                "models/shape_predictor_68_face_landmarks.dat",
                "shape_predictor_68_face_landmarks.dat",
            ]:
                if Path(p).exists():
                    self._predictor = dlib.shape_predictor(p)
                    logging.info(f"dlib predictor: {p}")
                    break
            if not self._predictor:
                logging.warning("dlib predictor not found — Haar fallback")
        except Exception as e:
            logging.error(f"dlib init failed: {e}")

    def _init_haar(self) -> None:
        try:
            self._face_cc = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            self._eye_cc = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_eye.xml')
        except Exception as e:
            logging.error(f"Haar init failed: {e}")
            self._face_cc = self._eye_cc = None

    @staticmethod
    def _ear(pts: np.ndarray) -> float:
        if pts is None or len(pts) != 6:
            return 0.0
        A = np.linalg.norm(pts[1] - pts[5])
        B = np.linalg.norm(pts[2] - pts[4])
        C = np.linalg.norm(pts[0] - pts[3])
        return (A + B) / (2.0 * C) if C > 0 else 0.0

    def _detect_iris(self, gray_small: np.ndarray, pts_small: np.ndarray,
                     scale: float) -> IrisInfo:
        x_all = pts_small[:, 0]; y_all = pts_small[:, 1]
        x_min, x_max = int(x_all.min()), int(x_all.max())
        y_min, y_max = int(y_all.min()), int(y_all.max())
        eye_h  = max(y_max - y_min, 1)
        eye_w  = max(x_max - x_min, 1)
        cx_est = int(pts_small.mean(axis=0)[0])
        cy_est = int(pts_small.mean(axis=0)[1])
        r_est  = max(4, int(eye_h * 0.55))

        gh, gw = gray_small.shape
        pad = 5
        rx1 = max(0, x_min - pad); ry1 = max(0, y_min - pad)
        rx2 = min(gw, x_max + pad); ry2 = min(gh, y_max + pad)
        roi = gray_small[ry1:ry2, rx1:rx2]

        if roi.size > 0:
            roi_blr = cv2.GaussianBlur(cv2.equalizeHist(roi), (5, 5), 0)
            min_r = max(3, int(eye_h * 0.28))
            max_r = max(4, int(eye_h * 0.70))
            circles = cv2.HoughCircles(
                roi_blr, cv2.HOUGH_GRADIENT,
                dp=1, minDist=eye_w,
                param1=60, param2=12,
                minRadius=min_r, maxRadius=max_r,
            )
            if circles is not None:
                b = np.round(circles[0, 0]).astype(int)
                return IrisInfo(int((b[0] + rx1) * scale),
                                int((b[1] + ry1) * scale),
                                int(b[2] * scale))
        return IrisInfo(int(cx_est * scale), int(cy_est * scale), int(r_est * scale))

    def _dlib_detect(self, gray_small: np.ndarray, scale: float) -> TrackResult:
        r = TrackResult(scale=scale)
        if self._detector is None:
            return r
        faces = self._detector(gray_small, 0)
        if not faces:
            return r
        r.face_detected = True
        face = faces[0]
        r.face_rect = (int(face.left() * scale), int(face.top() * scale),
                       int(face.width() * scale), int(face.height() * scale))
        if self._predictor:
            lm      = self._predictor(gray_small, face)
            pts     = np.array([(lm.part(i).x, lm.part(i).y)
                                for i in range(68)], dtype=np.float32)
            pts_up  = (pts * scale).astype(np.int32)
            r.left_eye  = pts_up[self.LEFT_IDX]
            r.right_eye = pts_up[self.RIGHT_IDX]
            r.ear   = (self._ear(r.left_eye.astype(float))
                       + self._ear(r.right_eye.astype(float))) / 2.0
            r.state = EyeState.OPEN if r.ear >= self.threshold else EyeState.CLOSED
            r.left_iris  = self._detect_iris(gray_small, pts[self.LEFT_IDX],  scale)
            r.right_iris = self._detect_iris(gray_small, pts[self.RIGHT_IDX], scale)
        return r

    def _haar_detect(self, gray_small: np.ndarray, scale: float) -> TrackResult:
        r = TrackResult(scale=scale)
        if self._face_cc is None:
            return r
        faces = self._face_cc.detectMultiScale(
            gray_small, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
        if not len(faces):
            return r
        r.face_detected = True
        x, y, w, h = faces[0]
        r.face_rect = (int(x * scale), int(y * scale),
                       int(w * scale), int(h * scale))
        roi  = gray_small[y:y + h, x:x + w]
        eyes = self._eye_cc.detectMultiScale(roi, 1.1, 3, minSize=(20, 20))
        r.ear   = 0.30 if len(eyes) >= 2 else 0.10
        r.state = EyeState.OPEN if len(eyes) >= 2 else EyeState.CLOSED
        return r

    def _adapt_interval(self, smoothed_ear: float) -> None:
        margin = abs(smoothed_ear - self.threshold)
        self._detect_interval = 1 if margin < 0.03 else 2 if margin < 0.07 else 3

    def detect(self, frame_bgr: np.ndarray,
               smoothed_ear: float = 0.0) -> TrackResult:
        self._frame_idx += 1
        self._adapt_interval(smoothed_ear)
        if self._frame_idx % self._detect_interval != 0 and self._cache is not None:
            return self._cache

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        cv2.equalizeHist(gray, gray)
        gray_small = cv2.resize(gray, (PROCESS_WIDTH, PROCESS_HEIGHT))
        scale      = gray.shape[1] / PROCESS_WIDTH

        if DLIB_AVAILABLE and self._predictor:
            result = self._dlib_detect(gray_small, scale)
            if result.face_detected:
                self._cache = result
                return result

        result = self._haar_detect(gray_small, scale)
        self._cache = result
        return result


# ── Tracker Router ────────────────────────────────────────────────────────────

class EyeTracker:
    """
    Priority: MediaPipe (478 lm + iris) → dlib (68 lm) → Haar.
    detect() takes a raw BGR frame; grayscale conversion is internal.
    """

    def __init__(self, threshold: float, use_mediapipe: bool = True):
        self.threshold     = threshold
        self._mp: Optional[MediaPipeTracker]  = None
        self._fb: Optional[FallbackTracker]   = None
        self._backend_name = "Haar"

        if use_mediapipe and MP_AVAILABLE:
            try:
                self._mp = MediaPipeTracker(threshold)
                self._backend_name = "MediaPipe 478lm + iris"
                logging.info("Detection backend: MediaPipe Face Mesh")
            except Exception as e:
                logging.warning(f"MediaPipe init failed: {e}")

        self._fb = FallbackTracker(threshold)
        if self._mp is None:
            if DLIB_AVAILABLE:
                self._backend_name = "dlib 68lm"
            logging.info(f"Detection backend: {self._backend_name}")

    @property
    def backend(self) -> str:
        return self._backend_name

    def detect(self, frame_bgr: np.ndarray,
               smoothed_ear: float = 0.0) -> TrackResult:
        if self._mp is not None:
            try:
                result = self._mp.detect(frame_bgr, smoothed_ear)
                if result.face_detected:
                    return result
            except Exception as exc:
                logging.warning(f"MediaPipe detect error — routing to fallback: {exc}")
        return self._fb.detect(frame_bgr, smoothed_ear)

    def close(self) -> None:
        if self._mp:
            self._mp.close()


# ── Capture Thread ────────────────────────────────────────────────────────────

class CaptureThread(threading.Thread):

    def __init__(self, camera_index: int = -1):
        super().__init__(daemon=True, name="CaptureThread")
        self.frame_queue: queue.Queue        = queue.Queue(maxsize=QUEUE_MAX)
        self._stop_evt                       = threading.Event()
        self.cap: Optional[cv2.VideoCapture] = None
        self.actual_fps                      = 0.0
        self._fps_buf: Deque[float]          = deque(maxlen=60)
        self._camera_index                   = camera_index

    def open(self) -> bool:
        indices = [self._camera_index] if self._camera_index >= 0 else [1, 0]
        for idx in indices:
            cap = cv2.VideoCapture(idx)
            if cap.isOpened():
                ret, _ = cap.read()
                if ret:
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAPTURE_WIDTH)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_HEIGHT)
                    cap.set(cv2.CAP_PROP_FPS,          DISPLAY_FPS)
                    cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)
                    self.cap = cap
                    logging.info(f"Camera: index {idx}")
                    return True
                cap.release()
        logging.error("No working camera found")
        return False

    def stop(self) -> None:
        self._stop_evt.set()

    def run(self) -> None:
        if self.cap is None:
            return
        prev = time.perf_counter()
        while not self._stop_evt.is_set():
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.005)
                continue
            now = time.perf_counter()
            dt  = now - prev
            if dt > 0:
                self._fps_buf.append(1.0 / dt)
                self.actual_fps = sum(self._fps_buf) / len(self._fps_buf)
            prev  = now
            frame = cv2.flip(frame, 1)
            if self.frame_queue.full():
                try: self.frame_queue.get_nowait()
                except queue.Empty: pass
            try: self.frame_queue.put_nowait(frame)
            except queue.Full: pass
        self.cap.release()


# ── Qt Display Widget ─────────────────────────────────────────────────────────

class CameraWidget(QWidget):

    def __init__(self, guardian: "StudyGuardian"):
        super().__init__()
        self._g                                   = guardian
        self._display_frame: Optional[np.ndarray] = None
        self._result                              = TrackResult()
        self._pixmap: Optional[QPixmap]           = None
        self._fps_buf: Deque[float]               = deque(maxlen=60)
        self._prev_t                              = time.perf_counter()

        self._enhancer_thread = EnhancerThread(guardian.enhancer)
        self._enhancer_thread.start()

        self.setMinimumSize(640, 480)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setStyleSheet("background: #0a0b0e;")

        self._tick_timer = QTimer(self)
        self._tick_timer.timeout.connect(self._tick)
        self._tick_timer.start(1000 // DISPLAY_FPS)

    def _tick(self) -> None:
        try:
            frame = self._g.capture.frame_queue.get_nowait()
        except queue.Empty:
            enhanced = self._enhancer_thread.latest()
            if enhanced is not None:
                self._display_frame = enhanced
                self._update_pixmap(enhanced)
            return

        self._g.stats.total_frames += 1
        now = time.perf_counter()
        dt  = now - self._prev_t
        self._prev_t = now
        if dt > 0:
            self._fps_buf.append(1.0 / dt)
            self._g.stats.fps = sum(self._fps_buf) / len(self._fps_buf)

        # Detection on raw BGR — MediaPipe needs colour; dlib/Haar convert internally
        result = self._g.tracker.detect(frame, self._g.stats.smoothed_ear())
        self._g._update_state(result)
        self._result = result

        self._enhancer_thread.submit(frame.copy())

        enhanced = self._enhancer_thread.latest()
        if enhanced is not None:
            self._display_frame = enhanced

        # Never fall back to raw once we have an enhanced frame (prevents blink)
        if self._display_frame is not None:
            self._update_pixmap(self._display_frame)
        else:
            self._update_pixmap(frame)

    def _update_pixmap(self, frame: np.ndarray) -> None:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        img = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        self._pixmap = QPixmap.fromImage(img.copy())
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        ww, wh = self.width(), self.height()

        if self._pixmap is None:
            p.fillRect(0, 0, ww, wh, QColor(10, 11, 14))
            p.end()
            return

        p.drawPixmap(0, 0, ww, wh, self._pixmap)

        # Overlays are in original camera coordinate space; enhanced frame
        # may be 2× larger but fills the same widget area — scale independently.
        sx = ww / CAPTURE_WIDTH
        sy = wh / CAPTURE_HEIGHT

        result = self._result
        stats  = self._g.stats

        self._draw_eyes(p, result, sx, sy)
        self._draw_panel(p, result, stats)
        self._draw_timer(p, stats.start_time)
        self._draw_hints(p)

        if stats.is_sleeping:
            self._draw_alarm(p)

        p.end()

    def keyPressEvent(self, event) -> None:
        key = event.key()
        g   = self._g

        if key in (Qt.Key.Key_Q, Qt.Key.Key_Escape):
            QApplication.quit()
        elif key == Qt.Key.Key_R:
            with g._lock:
                g.stats.sleep_events  = 0
                g.stats.closed_frames = 0
                g.stats.blink_count   = 0
            logging.info("Stats reset")
        elif key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            g.threshold = min(0.40, g.threshold + 0.01)
            g.tracker.threshold = g.threshold
            if g.tracker._mp: g.tracker._mp.threshold = g.threshold
            if g.tracker._fb: g.tracker._fb.threshold = g.threshold
            logging.info(f"Threshold → {g.threshold:.2f}")
        elif key in (Qt.Key.Key_Minus, Qt.Key.Key_Underscore):
            g.threshold = max(0.15, g.threshold - 0.01)
            g.tracker.threshold = g.threshold
            if g.tracker._mp: g.tracker._mp.threshold = g.threshold
            if g.tracker._fb: g.tracker._fb.threshold = g.threshold
            logging.info(f"Threshold → {g.threshold:.2f}")
        elif key == Qt.Key.Key_Space:
            g.alarm.play()
            QTimer.singleShot(2000, g.alarm.stop)

    def closeEvent(self, event) -> None:
        self._enhancer_thread.stop()
        self._enhancer_thread.join(timeout=1.0)
        super().closeEvent(event)

    # ── Eye Rendering ─────────────────────────────────────────────────────────

    def _pts_to_path(self, pts: np.ndarray, sx: float, sy: float) -> QPainterPath:
        hull = cv2.convexHull(pts)[:, 0, :]
        poly = QPolygonF([QPointF(float(q[0]) * sx, float(q[1]) * sy) for q in hull])
        path = QPainterPath()
        path.addPolygon(poly)
        path.closeSubpath()
        return path

    def _draw_eyes(self, p: QPainter, result: TrackResult,
                   sx: float, sy: float) -> None:
        if result.left_eye is None or result.right_eye is None:
            return
        if result.state == EyeState.OPEN:
            for pts, iris in ((result.left_eye,  result.left_iris),
                               (result.right_eye, result.right_iris)):
                self._draw_open_eye(p, pts, iris, sx, sy)
        else:
            col = (QColor(220, 60, 55) if result.state == EyeState.CLOSED
                   else QColor(220, 198, 48))
            for pts in (result.left_eye, result.right_eye):
                self._draw_closed_eye(p, pts, col, sx, sy)

    def _draw_open_eye(self, p: QPainter, pts: np.ndarray,
                       iris: Optional[IrisInfo], sx: float, sy: float) -> None:
        path = self._pts_to_path(pts, sx, sy)

        p.setBrush(QBrush(QColor(30, 175, 30, 38)))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawPath(path)

        if iris:
            cx = iris.cx * sx
            cy = iris.cy * sy
            r  = max(4.0, iris.r * (sx + sy) / 2)

            grad = QRadialGradient(QPointF(cx - r * 0.22, cy - r * 0.22), r)
            grad.setColorAt(0.00, QColor(100, 235, 100, 215))
            grad.setColorAt(0.55, QColor(45,  190,  45, 190))
            grad.setColorAt(1.00, QColor(12,   95,  12, 165))
            p.setBrush(QBrush(grad))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(QPointF(cx, cy), r, r)

            pr = max(2.5, r * 0.34)
            p.setBrush(QBrush(QColor(6, 15, 6, 235)))
            p.drawEllipse(QPointF(cx, cy), pr, pr)

            p.setBrush(QBrush(QColor(255, 255, 255, 115)))
            p.drawEllipse(QPointF(cx - pr * 0.38, cy - pr * 0.38),
                          pr * 0.28, pr * 0.28)

            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(75, 255, 75, 210), 1.5))
            p.drawEllipse(QPointF(cx, cy), r, r)
            p.setPen(QPen(QColor(200, 255, 200, 80), 1.0))
            p.drawEllipse(QPointF(cx, cy), r + 2.5, r + 2.5)

        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(18, 85, 18, 90), 4.5))
        p.drawPath(path)
        p.setPen(QPen(QColor(65, 255, 65, 225), 1.5))
        p.drawPath(path)

        p.setBrush(QBrush(QColor(105, 255, 105, 210)))
        p.setPen(Qt.PenStyle.NoPen)
        for pt in pts:
            p.drawEllipse(QPointF(float(pt[0]) * sx, float(pt[1]) * sy), 2.0, 2.0)

    def _draw_closed_eye(self, p: QPainter, pts: np.ndarray,
                         color: QColor, sx: float, sy: float) -> None:
        path = self._pts_to_path(pts, sx, sy)
        p.setBrush(QBrush(QColor(color.red(), color.green(), color.blue(), 50)))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawPath(path)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(color, 2.0))
        p.drawPath(path)
        p.setBrush(QBrush(color))
        p.setPen(Qt.PenStyle.NoPen)
        for pt in pts:
            p.drawEllipse(QPointF(float(pt[0]) * sx, float(pt[1]) * sy), 2.2, 2.2)

    # ── HUD Panel ─────────────────────────────────────────────────────────────

    def _draw_panel(self, p: QPainter, result: TrackResult,
                    stats: SessionStats) -> None:
        pw, ph = 302, 305
        px, py = 12, 12

        p.setBrush(QBrush(QColor(10, 12, 18, 200)))
        p.setPen(QPen(QColor(55, 60, 72, 215), 1.0))
        p.drawRoundedRect(QRectF(px, py, pw, ph), 7, 7)

        # State badge
        if result.face_detected:
            sc = {EyeState.OPEN:   QColor(60, 220, 80),
                  EyeState.CLOSED: QColor(220, 60, 55)}.get(
                  result.state, QColor(220, 198, 48))
            st = result.state.value
        else:
            sc, st = QColor(125, 128, 145), "NO FACE"

        dot_x, dot_y = float(px + 16), float(py + 28)
        p.setBrush(QBrush(sc)); p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QPointF(dot_x, dot_y), 5.5, 5.5)

        f_badge = QFont(); f_badge.setPixelSize(14); f_badge.setBold(True)
        p.setFont(f_badge); p.setPen(QPen(sc))
        p.drawText(int(dot_x) + 14, int(dot_y) + 5, st)

        f_lbl = QFont(); f_lbl.setPixelSize(11)
        f_val = QFont(); f_val.setPixelSize(12); f_val.setBold(True)

        # EAR row + drowsy bar
        smooth_ear = stats.smoothed_ear()
        ear_y      = py + 52
        self._label_row(p, f_lbl, f_val, px + 14, ear_y,
                        "EAR raw", f"{result.ear:.3f}", f"avg {smooth_ear:.3f}")

        bar_x, bar_y = px + 14, ear_y + 12
        bar_w, bar_h = pw - 28, 9
        ratio = min(stats.closed_frames / max(self._g.FRAMES_TO_SLEEP, 1), 1.0)

        p.setBrush(QBrush(QColor(32, 35, 44))); p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(QRectF(bar_x, bar_y, bar_w, bar_h), 3.5, 3.5)
        if ratio > 0:
            grad = QLinearGradient(QPointF(bar_x, 0), QPointF(bar_x + bar_w, 0))
            grad.setColorAt(0.00, QColor(70, 215, 80))
            grad.setColorAt(0.45, QColor(232, 172, 32))
            grad.setColorAt(1.00, QColor(222, 52, 50))
            p.setBrush(QBrush(grad))
            p.drawRoundedRect(QRectF(bar_x, bar_y, max(6.0, bar_w * ratio), bar_h),
                              3.5, 3.5)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(62, 66, 80), 1))
        p.drawRoundedRect(QRectF(bar_x, bar_y, bar_w, bar_h), 3.5, 3.5)

        p.setFont(f_lbl); p.setPen(QPen(QColor(108, 112, 128)))
        p.drawText(bar_x, bar_y + bar_h + 15,
                   f"Drowsy  {stats.closed_frames}/{self._g.FRAMES_TO_SLEEP}")

        # Stats rows
        base_y = bar_y + bar_h + 16
        self._label_row(p, f_lbl, f_val, px + 14, base_y + 22,
                        "Sleep events", str(stats.sleep_events))
        self._label_row(p, f_lbl, f_val, px + 14, base_y + 40,
                        "Blinks", str(stats.blink_count))
        self._label_row(p, f_lbl, f_val, px + 14, base_y + 58,
                        "FPS", f"{stats.fps:.1f}",
                        f"thresh {self._g.threshold:.2f}")

        # Enhancement + backend
        enh_y = base_y + 76
        p.setFont(f_lbl); p.setPen(QPen(QColor(90, 94, 115)))
        p.drawText(px + 14, enh_y, "Enhance")
        col = QColor(75, 205, 130) if self._g.enhancer.cuda else QColor(75, 175, 245)
        p.setPen(QPen(col))
        p.drawText(px + 14 + 62, enh_y, self._g.enhancer.label)

        bk_y = enh_y + 15
        p.setPen(QPen(QColor(90, 94, 115)))
        p.drawText(px + 14, bk_y, "Detect")
        p.setPen(QPen(QColor(175, 145, 245)))
        p.drawText(px + 14 + 62, bk_y, self._g.tracker.backend)

        # EAR sparkline
        spark_top = bk_y + 10
        self._draw_sparkline(p, stats.ear_sparkline, self._g.threshold,
                             bar_x, spark_top, bar_w, 26)

        # Gaze compass
        gaze = stats.smoothed_gaze()
        if gaze is not None:
            compass_cx = px + pw - 44
            compass_cy = spark_top + 44
            self._draw_gaze_compass(p, gaze, compass_cx, compass_cy, radius=30)

            f_g = QFont(); f_g.setPixelSize(10); f_g.setBold(True)
            p.setFont(f_g); p.setPen(QPen(QColor(200, 200, 220)))
            lbl = gaze.label
            fm  = QFontMetrics(f_g)
            p.drawText(compass_cx - fm.horizontalAdvance(lbl) // 2,
                       compass_cy + 38, lbl)

    def _draw_gaze_compass(self, p: QPainter, gaze: GazeInfo,
                           cx: int, cy: int, radius: int) -> None:
        """
        Small circular compass: grid lines + a dot at the iris position.
        h_ratio maps to x-axis; v_ratio maps to y-axis within the circle.
        """
        r = float(radius)

        # Background disc
        bg = QRadialGradient(QPointF(cx, cy), r)
        bg.setColorAt(0.0, QColor(30, 32, 45, 210))
        bg.setColorAt(1.0, QColor(16, 17, 25, 220))
        p.setBrush(QBrush(bg)); p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QPointF(cx, cy), r, r)

        # Crosshairs
        p.setPen(QPen(QColor(70, 75, 100, 160), 0.8))
        p.drawLine(QPointF(cx - r, cy), QPointF(cx + r, cy))
        p.drawLine(QPointF(cx, cy - r), QPointF(cx, cy + r))

        # Border
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(90, 96, 125, 180), 1.2))
        p.drawEllipse(QPointF(cx, cy), r, r)

        # Iris dot — map h/v ratio to ±radius*0.75
        dot_x = cx + (gaze.h_ratio - 0.5) * 2 * r * 0.75
        dot_y = cy + (gaze.v_ratio - 0.5) * 2 * r * 0.75

        # Glow ring
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(110, 210, 255, 55), 5.0))
        p.drawEllipse(QPointF(dot_x, dot_y), 5.5, 5.5)

        # Dot
        dot_grad = QRadialGradient(QPointF(dot_x - 1.2, dot_y - 1.2), 5.5)
        dot_grad.setColorAt(0.0, QColor(170, 230, 255))
        dot_grad.setColorAt(1.0, QColor(55, 150, 220))
        p.setBrush(QBrush(dot_grad)); p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QPointF(dot_x, dot_y), 4.5, 4.5)

    def _label_row(self, p: QPainter, f_lbl: QFont, f_val: QFont,
                   x: int, y: int, label: str, value: str, sub: str = "") -> None:
        p.setFont(f_lbl); p.setPen(QPen(QColor(122, 126, 145)))
        p.drawText(x, y, label)
        p.setFont(f_val); p.setPen(QPen(QColor(228, 232, 242)))
        p.drawText(x + 108, y, value)
        if sub:
            p.setFont(f_lbl); p.setPen(QPen(QColor(90, 94, 115)))
            p.drawText(x + 170, y, sub)

    def _draw_sparkline(self, p: QPainter, history: Deque, threshold: float,
                        x: int, y: int, w: int, h: int) -> None:
        if len(history) < 3:
            return
        vals = list(history)
        lo, hi = 0.10, 0.45
        span   = hi - lo

        def to_pt(i: int, v: float) -> QPointF:
            return QPointF(
                x + i * w / (len(vals) - 1),
                y + h - (max(lo, min(hi, v)) - lo) / span * h,
            )

        th_y = y + h - (threshold - lo) / span * h
        p.setPen(QPen(QColor(78, 84, 112, 145), 1.0, Qt.PenStyle.DashLine))
        p.drawLine(QPointF(x, th_y), QPointF(x + w, th_y))

        pts  = [to_pt(i, v) for i, v in enumerate(vals)]
        path = QPainterPath()
        path.moveTo(pts[0])
        for i in range(1, len(pts) - 1):
            mid = QPointF((pts[i].x() + pts[i+1].x()) / 2,
                          (pts[i].y() + pts[i+1].y()) / 2)
            path.quadTo(pts[i], mid)
        path.lineTo(pts[-1])

        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(75, 215, 130, 215), 1.5))
        p.drawPath(path)

    def _draw_timer(self, p: QPainter, start_time: float) -> None:
        elapsed = int(time.time() - start_time)
        text    = f"{elapsed//3600:02d}:{(elapsed%3600)//60:02d}:{elapsed%60:02d}"

        font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        font.setPixelSize(17)
        p.setFont(font)
        fm = QFontMetrics(font)
        tw, th = fm.horizontalAdvance(text), fm.ascent()
        tx, ty = self.width() - tw - 22, 14

        p.setBrush(QBrush(QColor(10, 12, 18, 200)))
        p.setPen(QPen(QColor(55, 60, 72, 215), 1.0))
        p.drawRoundedRect(QRectF(tx - 10, ty - 6, tw + 20, th + 12), 7, 7)
        p.setPen(QPen(QColor(225, 230, 242)))
        p.drawText(tx, ty + th, text)

    def _draw_alarm(self, p: QPainter) -> None:
        ww    = self.width()
        pulse = 0.5 + 0.5 * np.sin(time.time() * 7.0)
        alpha = int(168 + 87 * pulse)

        p.setBrush(QBrush(QColor(205, 28, 22, alpha)))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRect(0, 0, ww, 44)

        msg  = "DROWSINESS DETECTED  —  WAKE UP"
        font = QFont(); font.setPixelSize(21); font.setBold(True)
        font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 1.2)
        p.setFont(font)
        fm = QFontMetrics(font)
        p.setPen(QPen(QColor(255, 255, 255)))
        p.drawText((ww - fm.horizontalAdvance(msg)) // 2, 30, msg)

    def _draw_hints(self, p: QPainter) -> None:
        font = QFont(); font.setPixelSize(11)
        p.setFont(font); p.setPen(QPen(QColor(72, 76, 92)))
        p.drawText(12, self.height() - 10,
                   "Q  quit     R  reset     +/-  sensitivity     Space  test alarm")


# ── Main Window ───────────────────────────────────────────────────────────────

class MainWindow(QMainWindow):

    def __init__(self, guardian: "StudyGuardian"):
        super().__init__()
        self.setWindowTitle("Study Guardian v4.0")
        self._widget = CameraWidget(guardian)
        self.setCentralWidget(self._widget)
        self.resize(960, 720)
        self.setMinimumSize(640, 480)

    def closeEvent(self, event) -> None:
        QApplication.quit()
        event.accept()


# ── Orchestrator ──────────────────────────────────────────────────────────────

class StudyGuardian:

    FRAMES_TO_SLEEP = 15
    NO_FACE_LIMIT   = 30
    ALARM_COOLDOWN  = 2.5

    def __init__(self,
                 alarm_sound:    Optional[str] = None,
                 threshold:      float = 0.25,
                 camera_index:   int   = -1,
                 frames_trigger: int   = 15,
                 enhance_scale:  int   = 2,
                 sr_model:       Optional[str] = None,
                 use_mediapipe:  bool  = True,
                 debug:          bool  = False):

        logging.basicConfig(
            level   = logging.DEBUG if debug else logging.INFO,
            format  = "%(asctime)s [%(levelname)s] %(message)s",
            datefmt = "%H:%M:%S",
        )

        self.threshold       = threshold
        self.FRAMES_TO_SLEEP = frames_trigger

        self.tracker  = EyeTracker(threshold, use_mediapipe=use_mediapipe)
        self.alarm    = AlarmManager(alarm_sound)
        self.capture  = CaptureThread(camera_index)
        self.enhancer = ImageEnhancer(scale=enhance_scale, model_path=sr_model)
        self.stats    = SessionStats(start_time=time.time())
        self._lock    = threading.Lock()

        Path("logs").mkdir(exist_ok=True)
        logging.info("Study Guardian v4.0 ready")

    def _update_state(self, result: TrackResult) -> None:
        now = time.time()
        with self._lock:
            if result.face_detected and result.ear > 0:
                self.stats.ear_history.append(result.ear)
                self.stats.ear_sparkline.append(result.ear)
            if result.gaze is not None:
                self.stats.gaze_history.append(result.gaze)

            self.stats.register_blink(result.state, face_present=result.face_detected)

            if not result.face_detected:
                self.stats.no_face_frames += 1
                self.stats.closed_frames   = 0
                if (self.stats.no_face_frames >= self.NO_FACE_LIMIT
                        and not self.stats.is_sleeping):
                    self._enter_sleep("no face")
            else:
                self.stats.no_face_frames = 0
                smooth = self.stats.smoothed_ear()
                if result.state == EyeState.CLOSED or smooth < self.threshold:
                    self.stats.closed_frames += 1
                    if (self.stats.closed_frames >= self.FRAMES_TO_SLEEP
                            and not self.stats.is_sleeping):
                        self._enter_sleep(f"EAR {smooth:.3f} < {self.threshold:.2f}")
                else:
                    self.stats.closed_frames = 0
                    if self.stats.is_sleeping:
                        self._exit_sleep()

            if (self.stats.is_sleeping and not self.stats.alarm_active
                    and now - self.stats.last_alarm_ts > self.ALARM_COOLDOWN):
                self.alarm.play()
                self.stats.alarm_active  = True
                self.stats.last_alarm_ts = now

    def _enter_sleep(self, reason: str) -> None:
        self.stats.is_sleeping  = True
        self.stats.sleep_events += 1
        logging.warning(f"SLEEP #{self.stats.sleep_events}: {reason}")
        self._log(f"SLEEP: {reason}")
        # ── Driver safety hook ─────────────────────────────────────────────
        # serial.write(b'\x01') / GPIO.output(THROTTLE_PIN, HIGH) etc.

    def _exit_sleep(self) -> None:
        self.stats.is_sleeping  = False
        self.stats.alarm_active = False
        self.alarm.stop()
        logging.info("Awake")
        self._log("AWAKE")
        # ── Driver safety hook ─────────────────────────────────────────────
        # serial.write(b'\x00') / GPIO.output(VIBRATION_PIN, LOW) etc.

    def _log(self, event: str) -> None:
        try:
            with open("logs/session.log", "a") as f:
                ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                f.write(f"[{ts}] {event}\n")
        except Exception:
            pass

    def run(self) -> None:
        if not self.capture.open():
            return
        self.capture.start()
        self._print_welcome()

        app    = QApplication(sys.argv)
        window = MainWindow(self)
        window.show()
        app.exec()

        self.capture.stop()
        self.tracker.close()
        self.alarm.stop()
        self._print_summary()

    def _print_welcome(self) -> None:
        gpu_tag  = "GPU (cv2.cuda)" if self.enhancer.cuda else "CPU"
        mp_tag   = "MediaPipe 478lm" if MP_AVAILABLE else "not installed"
        lines = [
            "",
            "  STUDY GUARDIAN v4.0  —  Real-Time Drowsiness + Gaze Monitor",
            "",
            f"  Detection      : {self.tracker.backend}",
            f"  Enhancement    : {self.enhancer.label}  [{gpu_tag}]",
            f"  MediaPipe      : {mp_tag}",
            f"  Alarm          : {self.alarm.sound_label}",
            f"  EAR threshold  : {self.threshold:.2f}",
            f"  Trigger frames : {self.FRAMES_TO_SLEEP}",
            "",
            "  Detection backend priority:",
            "    1. MediaPipe Face Mesh — 478 landmarks + sub-pixel iris",
            "       gaze direction from iris centroid vs. eye-corner baseline",
            "    2. dlib 68-point predictor + HoughCircles iris detection",
            "    3. Haar cascade (fast, no landmarks, no gaze)",
            "",
            "  Enhancement pipeline (background thread, display-only):",
            "    1. Bilateral denoise   — GPU if CUDA present, else CPU",
            "    2. Lanczos4 ×2 upscale — GPU resize or CPU fallback",
            "    3. Unsharp mask        — sharpness recovery",
            "    4. CLAHE               — local contrast, no blown highlights",
            "",
            "  To enable GPU enhancement: install opencv-python with CUDA support.",
            "  To enable AI super-resolution: drop FSRCNN_x2.pb into assets/models/.",
            "",
            "  Keys  Q quit   R reset   +/-  sensitivity   Space  test alarm",
            "",
            "  ─── Driver Safety Integration ───────────────────────────",
            "  Use --camera 1 for an external dashboard camera.",
            "  Wire _enter_sleep / _exit_sleep to serial/GPIO for",
            "  throttle control and seat vibration motor (PWM ramp).",
            "",
        ]
        sep = "─" * 64
        print(f"\n{sep}")
        for ln in lines:
            print(ln)
        print(f"{sep}\n")

    def _print_summary(self) -> None:
        e = int(time.time() - self.stats.start_time)
        h, m, s = e // 3600, (e % 3600) // 60, e % 60
        sep = "─" * 64
        print(f"\n{sep}")
        print("  SESSION SUMMARY")
        print(sep)
        print(f"  Duration      : {h:02d}:{m:02d}:{s:02d}")
        print(f"  Total frames  : {self.stats.total_frames}")
        print(f"  Sleep events  : {self.stats.sleep_events}")
        print(f"  Blinks        : {self.stats.blink_count}")
        print(f"  Avg FPS       : {self.stats.fps:.1f}")
        print(f"  Detection     : {self.tracker.backend}")
        print(f"  Enhancement   : {self.enhancer.label}")
        g = self.stats.smoothed_gaze()
        if g:
            print(f"  Final gaze    : {g.label}  (h={g.h_ratio:.2f} v={g.v_ratio:.2f})")
        print(f"{sep}\n")


# ── Entry Point ───────────────────────────────────────────────────────────────

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Study Guardian v4.0 — Drowsiness + Gaze Monitor",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--threshold",      type=float, default=0.25,
                        help="EAR threshold (0.15–0.40)")
    parser.add_argument("--alarm",          type=str,   default=None,
                        help="Alarm sound file (.mp3 or .wav)")
    parser.add_argument("--camera",         type=int,   default=-1,
                        help="Camera index (-1 = auto-detect)")
    parser.add_argument("--frames",         type=int,   default=15,
                        help="Consecutive closed frames before alert")
    parser.add_argument("--scale",          type=int,   default=2, choices=[1, 2, 4],
                        help="Display upscale factor (1 = off, 2 = default, 4 = max)")
    parser.add_argument("--sr-model",       type=str,   default=None,
                        help="Path to DNN super-resolution model (.pb)")
    parser.add_argument("--no-mediapipe",   action="store_true",
                        help="Disable MediaPipe; use dlib/Haar instead")
    parser.add_argument("--debug",          action="store_true",
                        help="Verbose logging")
    args = parser.parse_args()

    guardian = StudyGuardian(
        alarm_sound   = args.alarm,
        threshold     = max(0.15, min(0.40, args.threshold)),
        camera_index  = args.camera,
        frames_trigger= args.frames,
        enhance_scale = args.scale,
        sr_model      = args.sr_model,
        use_mediapipe = not args.no_mediapipe,
        debug         = args.debug,
    )

    try:
        guardian.run()
    except Exception as exc:
        logging.error(f"Fatal: {exc}")
        import traceback; traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())

