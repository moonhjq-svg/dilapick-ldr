# LEQNet-V2B reproduction

This is the study's PyTorch adaptation of the LEQNet recipe of [Lim et al.
(2022)](https://doi.org/10.3389/feart.2022.848237). The model layers and
initialization order follow the archived training implementation. The runner
uses the repository's STEAD reader directly in place of the original training
cache. For the separate single-checkpoint comparison see [Table 2](TABLE2.md).

## Run from the repository root

Use Python 3.10+, PyTorch 2.5 or later, NumPy, pandas and h5py.
For a CPU check of parameter counts, tensor shapes and gradients, run

```sh
python reproduction/run.py smoke
```

Obtain the SeisBench-format STEAD waveform HDF5 matching the bucket and row
identifiers in [the split index](../data/stead_50k_50k_index.csv). See
[DATA.md](../DATA.md). Keep component order as stored. A different repacking
requires a verified mapping of record identifiers.

```sh
python reproduction/run.py train --variant LDR --seed 42 --waveforms /path/to/waveforms.hdf5
python reproduction/run.py test --variant LDR --seed 42 --waveforms /path/to/waveforms.hdf5
```

Run the training command for each combination of Original, Linear and LDR with
seeds 41, 42 and 43 before evaluating the nine selected fits. Training uses
CUDA when available. Each run needs a fresh output directory under
`local_runs/<variant>/seed<seed>` (change the root with `--output`).
Training selects `best.pt` on validation only. Testing reads that checkpoint
and writes `peaks.csv` and `test.json`. Keep local runs private.

## Model and evaluation

| Decoder | Parameters | Recovery per task from 32 channels at 56 positions |
|---|---:|---|
| Original | 89,671 | Five nearest-neighbour stages with separable convolutions, resize and an 11-tap head |
| Linear | 80,725 | One logit per position, then linear interpolation to 6,000 |
| LDR | 91,318 | 108 ordered logits per position, reshape to 6,048 and resize to 6,000 |

Both direct decoders use a nine-tap depthwise residual correction on the three
task channels and linear resizing with `align_corners=False`. The tensor adapter
maps [batch, 3, 6000] to detection, P and S logits of the same shape.

- [Model](leqnet_v2b.py) and [rounded labels](references.py). References use
  nearest-sample rounding with ties to even. Phase targets have a ten-sample
  Gaussian standard deviation. The clipped detection interval is [P−100, S+500).
- [Training](run.py) and [selection](scoring.py). Each fit starts from scratch
  and uses equal-weight task BCE, 20 epochs of AdamW, batch 32, weight decay
  1e-4, gradient norm clipping at 1 and cosine decay from 1e-3 to 1e-5.
  Training uses FP32 without augmentation. Validation maximizes each task's
  F1 over 0.05 to 0.95 by 0.05, resolving ties by recall and then lower
  threshold. Rank epochs by mean detection/P/S F1, mean P/S F1, S recall,
  lower validation loss and earlier epoch.
- F1 uses the selected thresholds and inclusive phase tolerances. MAE includes
  every event peak regardless of the reporting decision. Average the three
  seed-level results equally for Table 3. Hardware and software differences
  can affect retraining.

For exact rescoring of the published fits, run `python reconstruction/verify.py`.
The [archived results](../reconstruction/runs.csv) use the prefix
`leq108_`. This release distributes code and derived evidence. Original training
checkpoints and waveforms are excluded.
