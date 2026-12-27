"""Hardware discovery utilities for cameras, microphones, and compute backend."""
from __future__ import annotations

from dataclasses import dataclass
import logging
import platform

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DeviceInfo:
    index: int
    name: str


@dataclass(frozen=True)
class ComputeReport:
    backend: str
    gpu_detected: str
    opencv_cuda_devices: int
    mediapipe_backend: str
    vosk_backend: str
    summary: str


def list_microphones() -> list[DeviceInfo]:
    """Enumerate available microphone input devices via sounddevice."""
    devices: list[DeviceInfo] = []
    try:
        import sounddevice as sd

        for idx, dev in enumerate(sd.query_devices()):
            if int(dev.get("max_input_channels", 0)) > 0:
                name = str(dev.get("name", f"Microphone {idx}")).strip()
                devices.append(DeviceInfo(index=idx, name=f"[{idx}] {name}"))
    except Exception as exc:
        logger.debug("Could not enumerate microphones: %s", exc)
    return devices


def list_cameras(max_index: int = 4) -> list[DeviceInfo]:
    """Probe camera indices safely without raising if no webcam is attached."""
    devices: list[DeviceInfo] = []
    try:
        import cv2

        backend = cv2.CAP_DSHOW if platform.system() == "Windows" else 0
        for idx in range(max(1, int(max_index))):
            cap = cv2.VideoCapture(idx, backend)
            try:
                if cap.isOpened():
                    devices.append(DeviceInfo(index=idx, name=f"[{idx}] Camera {idx}"))
            finally:
                cap.release()
    except Exception as exc:
        logger.debug("Could not probe cameras: %s", exc)
    return devices


def detect_compute_backend() -> ComputeReport:
    """Inspect actual OpenCV/MediaPipe/Vosk execution backend on this system."""
    opencv_cuda = 0
    gpu_name = "None detected"
    try:
        import cv2

        if hasattr(cv2, "cuda") and hasattr(cv2.cuda, "getCudaEnabledDeviceCount"):
            opencv_cuda = int(cv2.cuda.getCudaEnabledDeviceCount())
    except Exception:
        opencv_cuda = 0

    try:
        import subprocess

        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=2.5,
            shell=False,
        )
        if out.returncode == 0 and out.stdout.strip():
            gpu_name = out.stdout.strip().splitlines()[0].strip()
    except Exception:
        gpu_name = "Not detected / nvidia-smi unavailable"

    backend = "CUDA" if opencv_cuda > 0 else "CPU"
    summary = (
        f"Active: {backend} | GPU HW: {gpu_name} | "
        f"OpenCV CUDA: {opencv_cuda} | MediaPipe/Vosk: CPU"
    )
    return ComputeReport(
        backend=backend,
        gpu_detected=gpu_name,
        opencv_cuda_devices=opencv_cuda,
        mediapipe_backend="CPU (TFLite/XNNPACK)",
        vosk_backend="CPU (Kaldi)",
        summary=summary,
    )
