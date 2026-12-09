"""Sequential decoding of requested spans, checked against presentation timestamps."""

import cv2
import numpy as np


def packet_timestamps(cfg):
    filename = cfg.get("pts_csv", cfg["output"] / "metrics/video_packet_pts.csv")
    pts = np.sort(np.loadtxt(filename, dtype=np.int64, delimiter=",", usecols=0))
    if len(pts) != cfg["frame_count"] or pts[0] != 0 or np.any(np.diff(pts) <= 0):
        raise ValueError(f"Timeline incomplete or ambiguous in {filename}")
    return pts


def frames(cfg, start, stop, pts):
    """Yield zero-based presentation index, timestamp in ms, and original BGR pixels."""
    if not 0 <= start < stop <= len(pts):
        raise ValueError(f"Invalid frame span [{start}, {stop})")
    capture = cv2.VideoCapture(str(cfg["video"]), cv2.CAP_FFMPEG)
    try:
        if not capture.isOpened():
            raise OSError(f"Cannot open {cfg['video']}")
        size = tuple(int(capture.get(key)) for key in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        if size != (cfg["width"], cfg["height"]) or not np.isclose(capture.get(cv2.CAP_PROP_FPS), cfg["fps"]):
            raise ValueError(f"Unexpected video format: {size}")
        # A seek guesses the nearest codec frame. PTS, rather than the seek
        # counter, determines which source observation is handed to SAM.
        seek = max(0, start - 8)
        if seek and not capture.set(cv2.CAP_PROP_POS_FRAMES, seek):
            raise OSError(f"Cannot seek to {seek}")
        expected = start
        previous = -1
        while expected < stop:
            ok, image = capture.read()
            if not ok:
                raise EOFError(f"Video ended before frame {expected}")
            timestamp = capture.get(cv2.CAP_PROP_POS_MSEC)
            ordinal = int(np.searchsorted(pts, round(timestamp)))
            if ordinal >= len(pts) or abs(pts[ordinal] - timestamp) > .25 or ordinal <= previous:
                raise ValueError(f"Unexpected decoded PTS {timestamp} ms near frame {expected}")
            previous = ordinal
            if ordinal < start:
                continue
            if ordinal != expected:
                raise ValueError(f"Expected presentation frame {expected}, decoded {ordinal} at {timestamp} ms")
            if image.shape != (cfg["height"], cfg["width"], 3):
                raise ValueError(f"Unexpected decoded shape {image.shape} at {ordinal}")
            yield ordinal, int(pts[ordinal]), image
            expected += 1
    finally:
        capture.release()
