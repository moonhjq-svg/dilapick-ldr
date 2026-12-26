"""Validation and test functions for the study's LEQNet-V2B runs."""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from references import RoundedDataset, phase_value

SAMPLE_RATE_HZ = 100
PICK_TOLERANCE_SAMPLES = 50
BATCH_SIZE = 32
WORKERS = 2


def safe_div(a: float, b: float) -> float:
    return float(a / b) if b else 0.0


def prf(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def detection_metrics_from_arrays(
    det_max: np.ndarray, is_event: np.ndarray, threshold: float
) -> dict[str, float | int]:
    pred = det_max >= threshold
    true = is_event.astype(bool)
    tp = int(np.logical_and(pred, true).sum())
    fp = int(np.logical_and(pred, ~true).sum())
    fn = int(np.logical_and(~pred, true).sum())
    tn = int(np.logical_and(~pred, ~true).sum())
    out = prf(tp, fp, fn)
    out["tn"] = tn
    return out


def phase_metrics_from_arrays(
    max_prob: np.ndarray,
    pred_peak: np.ndarray,
    true_peak: np.ndarray,
    true_valid: np.ndarray,
    threshold: float,
) -> dict[str, float | int | None]:
    pred_pos = max_prob >= threshold
    has_true = true_valid.astype(bool)
    abs_err = np.abs(pred_peak - true_peak)
    within = abs_err <= PICK_TOLERANCE_SAMPLES
    tp_mask = pred_pos & has_true & within
    fp_mask = pred_pos & (~has_true | ~within)
    fn_mask = has_true & (~pred_pos | ~within)
    tp = int(tp_mask.sum())
    fp = int(fp_mask.sum())
    fn = int(fn_mask.sum())
    out: dict[str, float | int | None] = prf(tp, fp, fn)
    if tp:
        mae_samples = float(abs_err[tp_mask].mean())
        out["mae_samples"] = mae_samples
        out["mae_seconds"] = mae_samples / SAMPLE_RATE_HZ
    else:
        out["mae_samples"] = None
        out["mae_seconds"] = None
    out["tolerance_samples"] = PICK_TOLERANCE_SAMPLES
    out["tolerance_seconds"] = PICK_TOLERANCE_SAMPLES / SAMPLE_RATE_HZ
    return out


def metric_track(df: pd.DataFrame, thresholds: dict[str, float]) -> dict[str, Any]:
    is_event = df["is_event_label"].to_numpy(dtype=bool)
    return {
        "thresholds": thresholds,
        "detection": detection_metrics_from_arrays(
            df["detection_max_prob"].to_numpy(float), is_event, thresholds["detection"]
        ),
        "p": phase_metrics_from_arrays(
            df["p_max_prob"].to_numpy(float),
            df["p_pred_sample"].to_numpy(int),
            df["p_true_sample"].to_numpy(int),
            df["p_true_available"].to_numpy(bool),
            thresholds["p"],
        ),
        "s": phase_metrics_from_arrays(
            df["s_max_prob"].to_numpy(float),
            df["s_pred_sample"].to_numpy(int),
            df["s_true_sample"].to_numpy(int),
            df["s_true_available"].to_numpy(bool),
            thresholds["s"],
        ),
    }


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def collate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "waveform": torch.stack([row["waveform"] for row in rows]),
        "labels": torch.stack([row["labels"] for row in rows]),
        "metadata": [row["metadata"] for row in rows],
    }


def loader(dataset: RoundedDataset, shuffle: bool, seed: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        drop_last=False,
        num_workers=WORKERS,
        collate_fn=collate,
        generator=torch.Generator().manual_seed(seed),
        pin_memory=True,
        persistent_workers=True,
    )


def loss_fn(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    # Same three-head mean BCEWithLogits as frozen DILaPick.
    losses = tuple(
        nn.functional.binary_cross_entropy_with_logits(
            logits[:, index, :], labels[:, index, :], reduction="mean"
        )
        for index in range(3)
    )
    return sum(losses) / 3


def score(model: nn.Module, data: DataLoader, device: torch.device) -> tuple[pd.DataFrame, float]:
    model.eval()
    rows: list[dict[str, Any]] = []
    losses: list[float] = []
    with torch.no_grad():
        for batch in data:
            waveforms = batch["waveform"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            logits = model(waveforms)
            if tuple(logits.shape[1:]) != (3, 6000) or not torch.isfinite(logits).all():
                raise RuntimeError("invalid validation logits")
            losses.append(float(loss_fn(logits, labels).cpu()))
            probabilities = torch.sigmoid(logits).cpu()
            for index, metadata in enumerate(batch["metadata"]):
                p_true = phase_value(metadata, "p_arrival_sample")
                s_true = phase_value(metadata, "s_arrival_sample")
                rows.append(
                    {
                        "is_event_label": int(labels[index, 0].max().item() > 0),
                        "detection_max_prob": float(probabilities[index, 0].max()),
                        "p_max_prob": float(probabilities[index, 1].max()),
                        "s_max_prob": float(probabilities[index, 2].max()),
                        "p_pred_sample": int(probabilities[index, 1].argmax()),
                        "s_pred_sample": int(probabilities[index, 2].argmax()),
                        "p_true_sample": p_true,
                        "s_true_sample": s_true,
                        "p_true_available": int(p_true >= 0),
                        "s_true_available": int(s_true >= 0),
                    }
                )
    return pd.DataFrame(rows), float(np.mean(losses))


def summary_metrics(
    frame: pd.DataFrame, selected: dict[str, float], validation_loss: float
) -> dict[str, Any]:
    metrics = metric_track(frame, selected)
    metrics["validation_total_bce_loss"] = validation_loss
    metrics["joint_f1"] = (metrics["detection"]["f1"] + metrics["p"]["f1"] + metrics["s"]["f1"]) / 3
    metrics["ps_mean_f1"] = (metrics["p"]["f1"] + metrics["s"]["f1"]) / 2
    return metrics


def ranking(metrics: dict[str, Any], epoch: int) -> tuple[float, ...]:
    return (
        metrics["joint_f1"],
        metrics["ps_mean_f1"],
        metrics["s"]["recall"],
        -metrics["validation_total_bce_loss"],
        -epoch,
    )


def thresholds(frame: pd.DataFrame) -> dict[str, float]:
    best = {}
    for i in range(1, 20):
        t = i / 20
        metrics = metric_track(frame, dict.fromkeys(("detection", "p", "s"), t))
        for task in ("detection", "p", "s"):
            m = metrics[task]
            key = (m["f1"], m["recall"], -t)
            if task not in best or key > best[task]:
                best[task] = key
    return {task: -key[2] for task, key in best.items()}
