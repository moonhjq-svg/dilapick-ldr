from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np, pandas as pd, torch
from reference_training.stead_multitask_dataset import SteadMultitaskDataset
from reference_training.label_generator import LabelConfig


@dataclass(frozen=True)
class Reference:
    sample: int
    available: bool


def reference(value, window_length=6000):
    try:
        raw = float(value)
    except (TypeError, ValueError, OverflowError):
        return Reference(-1, False)
    if not math.isfinite(raw) or not (0 <= raw < window_length):
        return Reference(-1, False)
    # int(round(truth)), availability from RAW window bounds.
    # A valid raw 5999.5 rounds to 6000 and is deliberately not clamped.
    return Reference(int(round(raw)), True)


def metadata_reference(meta, key):
    for name in (key, "trace_" + key):
        value = meta.get(name)
        if value is None:
            continue
        try:
            if pd.isna(value):
                continue
        except (TypeError, ValueError):
            return Reference(-1, False)
        return reference(value)
    return Reference(-1, False)


def phase_value(meta, key):
    return metadata_reference(meta, key).sample


def labels_from_metadata(meta, config=None):
    config = config or LabelConfig()
    zero = np.zeros(config.window_length, dtype=np.float32)
    if str(meta.get("trace_category", "")).lower() == "noise":
        return {"detection": zero.copy(), "p": zero.copy(), "s": zero.copy()}
    p = metadata_reference(meta, "p_arrival_sample")
    s = metadata_reference(meta, "s_arrival_sample")
    grid = np.arange(config.window_length, dtype=np.float32)
    sigma = max(config.sigma_samples, 1e-6)

    def gaussian(ref):
        if not ref.available:
            return zero.copy()
        return np.clip(
            np.exp(-0.5 * ((grid - ref.sample) / sigma) ** 2).astype(np.float32), 0.0, 1.0
        )

    det = zero.copy()
    if p.available and s.available:
        start = max(0, p.sample - config.detection_pre_samples)
        stop = min(config.window_length, s.sample + config.detection_post_samples)
        det[start:stop] = 1.0
    return {"detection": det, "p": gaussian(p), "s": gaussian(s)}


class RoundedDataset(SteadMultitaskDataset):
    def __getitem__(self, index):
        row = self.metadata.iloc[index]
        metadata = {
            key: row[key].item() if hasattr(row[key], "item") else row[key]
            for key in self.metadata.columns
        }
        waveform = self._read_waveform(str(row["trace_name"]))
        labels = labels_from_metadata(metadata, self.label_config)
        return {
            "waveform": torch.from_numpy(waveform),
            "labels": torch.stack([torch.from_numpy(labels[k]) for k in ("detection", "p", "s")]),
            "labels_dict": {k: torch.from_numpy(v) for k, v in labels.items()},
            "metadata": metadata,
        }
