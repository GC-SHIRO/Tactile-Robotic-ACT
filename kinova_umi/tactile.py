"""Xense fingertip sensors on the Robotiq: direct (xensesdk) and network access.

The two pads are named by the TCP frame used everywhere in this project:
``left`` = +Y finger, ``right`` = -Y finger (XTac convention).

Wire format of the streamer (scripts/xense_streamer.py), one request -> one reply:
  request : b"G"
  reply   : !I total_len | !I json_len | json | left RGB bytes | right RGB bytes
  json    : {"stamp_ns": int, "shape": [H, W, 3]}
"""

from __future__ import annotations

import json
import socket
import struct
import time

import cv2
import numpy as np

from .video import tactile_image

_U32 = struct.Struct("!I")


class XenseSource:
    """Read both pads in-process with ``xensesdk`` (``pip install xensesdk``)."""

    def __init__(self, serial_left: str, serial_right: str, output: str = "Rectify"):
        from xensesdk import Sensor  # imported lazily: only needed on the machine with the sensors

        self._Sensor = Sensor
        self._type = getattr(Sensor.OutputType, output)
        self.sensors = [Sensor.create(serial_left), Sensor.create(serial_right)]

    def read_raw(self) -> tuple[np.ndarray, np.ndarray, int]:
        imgs = []
        for sensor in self.sensors:
            img = sensor.selectSensorInfo(self._type)
            if img is None:
                raise RuntimeError("xense sensor returned no frame")
            img = np.asarray(img)
            if img.ndim == 2:
                img = np.repeat(img[..., None], 3, axis=2)
            imgs.append(cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_BGR2RGB))  # SDK images are BGR
        return imgs[0], imgs[1], time.time_ns()

    def read(self) -> tuple[np.ndarray, np.ndarray, int]:
        left, right, stamp = self.read_raw()
        return tactile_image(left), tactile_image(right), stamp

    def calibrate(self) -> None:
        """Refresh the reference image; call with nothing touching the pads."""
        for sensor in self.sensors:
            sensor.calibrateSensor()

    def close(self) -> None:
        for sensor in self.sensors:
            sensor.release()


def _read_exact(sock: socket.socket, size: int) -> bytes:
    buf = bytearray()
    while len(buf) < size:
        chunk = sock.recv(size - len(buf))
        if not chunk:
            raise ConnectionError("xense streamer closed the connection")
        buf += chunk
    return bytes(buf)


def pack_frames(left: np.ndarray, right: np.ndarray, stamp_ns: int) -> bytes:
    body = json.dumps({"stamp_ns": int(stamp_ns), "shape": list(left.shape)}).encode()
    payload = _U32.pack(len(body)) + body + np.ascontiguousarray(left).tobytes() + np.ascontiguousarray(right).tobytes()
    return _U32.pack(len(payload)) + payload


def unpack_frames(payload: bytes) -> tuple[np.ndarray, np.ndarray, int]:
    n = _U32.unpack_from(payload)[0]
    meta = json.loads(payload[4:4 + n])
    shape = tuple(meta["shape"])
    size = int(np.prod(shape))
    raw = payload[4 + n:]
    if len(raw) != 2 * size:
        raise ValueError("tactile frame has the wrong size")
    left = np.frombuffer(raw[:size], np.uint8).reshape(shape)
    right = np.frombuffer(raw[size:], np.uint8).reshape(shape)
    return left, right, int(meta["stamp_ns"])


class TactileClient:
    """Fetch the latest pair from scripts/xense_streamer.py."""

    def __init__(self, host: str, port: int, timeout: float = 2.0):
        self.sock = socket.create_connection((host, port), timeout=timeout)

    def read(self) -> tuple[np.ndarray, np.ndarray, int]:
        self.sock.sendall(b"G")
        length = _U32.unpack(_read_exact(self.sock, 4))[0]
        return unpack_frames(_read_exact(self.sock, length))

    def close(self) -> None:
        self.sock.close()
