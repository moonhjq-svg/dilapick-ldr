"""Train one LEQNet-V2B configuration or evaluate a locally trained checkpoint."""

import argparse
import json
from pathlib import Path
import sys

import torch
from leqnet_v2b import make_model, TensorAdapter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from references import RoundedDataset
from scoring import (
    loader,
    loss_fn,
    ranking,
    score,
    set_seed,
    summary_metrics,
    thresholds,
    metric_track,
)

PARAMS = {"Original": 89671, "Linear": 80725, "LDR": 91318}


def smoke():
    set_seed(42)
    x = torch.randn(2, 3, 6000)
    for name, count in PARAMS.items():
        net = TensorAdapter(make_model(name))
        assert sum(p.numel() for p in net.parameters()) == count
        y = net(x)
        assert y.shape == x.shape and torch.isfinite(y).all()
        loss_fn(y, torch.zeros_like(y)).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        print(name, count, tuple(y.shape), "forward/backward OK")


def fit(model, data, device, path):
    path.mkdir(parents=True, exist_ok=False)
    tr, val = data("train"), data("val")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20, eta_min=1e-5)
    best = None
    for epoch in range(1, 21):
        model.train()
        for batch in tr:
            opt.zero_grad(set_to_none=True)
            logits = model(batch["waveform"].to(device, non_blocking=True))
            loss = loss_fn(logits, batch["labels"].to(device, non_blocking=True))
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        frame, val_loss = score(model, val, device)
        cut = thresholds(frame)
        metrics = summary_metrics(frame, cut, val_loss)
        key = ranking(metrics, epoch)
        if best is None or key > best:
            best = key
            torch.save(
                {
                    "model_state_dict": model.model.state_dict(),
                    "validation_thresholds": cut,
                    "best_epoch": epoch,
                },
                path / "best.pt",
            )
        print(epoch, metrics["joint_f1"], cut, flush=True)
        decay.step()


def evaluate(model, batches, device, path):
    state = torch.load(path / "best.pt", map_location="cpu", weights_only=True)
    model.model.load_state_dict(state["model_state_dict"], strict=True)
    frame, _ = score(model, batches, device)
    cut = state["validation_thresholds"]
    frame.to_csv(path / "peaks.csv", index=False)
    out = {"best_epoch": state["best_epoch"], "thresholds": cut}
    events = frame.is_event_label.eq(1)
    for phase in ("p", "s"):
        delta = (frame[phase + "_pred_sample"] - frame[phase + "_true_sample"]).abs()
        report = frame[phase + "_max_prob"] >= cut[phase]
        stats = {
            "mae_ms": float(delta[events].mean() * 10),
            "noise_reports": int((report & ~events).sum()),
        }
        for ms in (50, 100, 200, 500):
            hits = (report & events & (delta <= ms // 10)).sum()
            stats[f"f1_{ms}"] = float(2 * hits / (events.sum() + report.sum()))
        assert abs(stats["f1_500"] - metric_track(frame, cut)[phase]["f1"]) < 1e-10
        out[phase] = stats
    result = json.dumps(out, indent=2, allow_nan=False)
    (path / "test.json").write_text(result + "\n", encoding="utf-8")
    print(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["smoke", "train", "test"])
    parser.add_argument("--variant", choices=PARAMS, default="Original")
    parser.add_argument("--seed", type=int, choices=[41, 42, 43], default=42)
    parser.add_argument("--waveforms", type=Path)
    parser.add_argument("--output", type=Path, default=Path("local_runs"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.action == "smoke":
        return smoke()
    if not args.waveforms or not args.waveforms.is_file():
        parser.error("Supply --waveforms pointing to the STEAD HDF5 file.")
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    index = ROOT / "data" / "stead_50k_50k_index.csv"
    path = args.output / args.variant / f"seed{args.seed}"

    def data(split):
        ds = RoundedDataset(index, args.waveforms, split=split)
        return loader(ds, split == "train", args.seed)

    model = TensorAdapter(make_model(args.variant)).to(device)
    if args.action == "train":
        fit(model, data, device, path)
    else:
        evaluate(model, data("test"), device, path)


if __name__ == "__main__":
    main()
