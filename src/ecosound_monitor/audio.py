"""Audio preparation and inference with the pretrained YAMNet model."""

from __future__ import annotations

from functools import lru_cache
from io import BytesIO

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly

MODEL_URL = "https://tfhub.dev/google/yamnet/1"
TARGET_SAMPLE_RATE = 16_000


@lru_cache(maxsize=1)
def load_model():
    """Load YAMNet once per app process; weights download on first use."""
    import tensorflow_hub as hub

    return hub.load(MODEL_URL)


def decode_wav(file_bytes: bytes) -> np.ndarray:
    """Decode an uploaded WAV, convert it to mono float32 at 16 kHz."""
    waveform, sample_rate = sf.read(BytesIO(file_bytes), dtype="float32", always_2d=True)
    mono = waveform.mean(axis=1)
    if sample_rate != TARGET_SAMPLE_RATE:
        # Rational polyphase resampling keeps the target rate exact.
        from math import gcd

        common = gcd(sample_rate, TARGET_SAMPLE_RATE)
        mono = resample_poly(mono, TARGET_SAMPLE_RATE // common, sample_rate // common)
    return np.asarray(mono, dtype=np.float32)


def analyze_wav(file_bytes: bytes) -> dict:
    """Return mean AudioSet class scores and a bird activity score."""
    model = load_model()
    waveform = decode_wav(file_bytes)
    if waveform.size == 0:
        raise ValueError("В WAV-файле нет аудиоданных.")

    scores, _, _ = model(waveform)
    mean_scores = np.asarray(scores.numpy()).mean(axis=0)
    classes = pd.read_csv(model.class_map_path().numpy().decode("utf-8"))
    labels = classes["display_name"].astype(str).tolist()
    score_by_label = {label: float(mean_scores[i]) for i, label in enumerate(labels)}
    bird_score = score_by_label.get("Bird", 0.0)
    top_label = labels[int(np.argmax(mean_scores))]

    return {
        "bird_score": bird_score,
        "top_class": top_label,
        "duration_seconds": len(waveform) / TARGET_SAMPLE_RATE,
        "class_scores": score_by_label,
    }
