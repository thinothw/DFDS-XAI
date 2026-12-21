from pathlib import Path
from typing import List, Union

import cv2
import numpy as np


def extract_frames(video_path: Union[str, Path], n_frames: int = 10) -> List[np.ndarray]:
    """
    Extracts up to n_frames evenly spaced unique frames from a video file.
    Returns a list of BGR numpy arrays.
    Raises sanitized ValueError messages without internal filesystem paths.
    """
    if n_frames < 1:
        raise ValueError("Requested frame count must be at least 1.")

    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise ValueError("Could not decode video stream or video contains no readable frames.")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            raise ValueError("Could not decode video stream or video contains no readable frames.")

        raw_indices = np.linspace(0, total_frames - 1, n_frames, dtype=int)
        unique_indices = sorted(set(int(idx) for idx in raw_indices.tolist()))

        frames: List[np.ndarray] = []
        for idx in unique_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret and frame is not None:
                frames.append(frame)
    finally:
        cap.release()

    if not frames:
        raise ValueError("Could not decode video stream or video contains no readable frames.")

    return frames
