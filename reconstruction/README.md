# Coarse-grid reconstruction evidence

**Logit-Domain Reconstruction for Precise Seismic Phase Picking on Coarse Temporal Grids**

This package contains derived P- and S-wave predictions for 39 independently fitted models. For each fit it preserves the peak offset from the reference and the decision to report each pick on 5,000 event windows. Reports on 5,000 noise windows are counted by task. No waveform, station, trace name, original source identifier, absolute arrival time or training checkpoint is included.

## Reproduce the reported numbers

Run with Python 3.10+ and NumPy 1.26+ from this directory. No model execution, network connection or GPU is needed.

```sh
python verify.py
```

The script verifies the evidence hashes, recalculates MAE and F1, checks the paired intervals and verifies the S-wave distance bins. It prints mean MAEs in milliseconds. The scope is prediction rescoring. It does not rerun training, time hardware or select thresholds.

| Evidence | Configurations | Use |
|---|---|---|
| leq108 | LEQNet-V2B Original, Linear, LDR, three seeds each | Figure 2 and LEQNet-V2B rows in Table 2 |
| grid8, grid16, grid32, grid64 | DilaPick Linear and LDR, three seeds each | Figure 3 and the 64× row with the shallow path in Table 3 |
| followup64 | DilaPick Linear and LDR without the shallow path, three seeds each | Table 3 and follow-up contrasts |
| factorial_8.csv | Earlier DilaPick factorial series, seed-level MAE only | Both 8× rows of Table 3 |

The 8× grid reference was retrained. Its P MAEs of 30.98 and 32.53 ms are distinct from 32.93 and 31.67 ms for the earlier factorial fits with the shallow path. The 8× factorial rows are included as summaries only. They are outside the 39 prediction sets.

## Design and interpretation

All series use STEAD, 100 Hz, 6,000 samples, seeds 41–43 and the same record-level test split. Sources and stations may overlap training. Within DilaPick, pooling after the context blocks gives 750, 375, 188 or 94 positions. The backbone still processes 750 steps. The LDR projection width increases with expansion. All rows here retain local correction. LEQNet-V2B has 56 native steps. Its LDR branch emits 108 logits per step and resizes 6,048 scores to 6,000.

The prespecified comparison is grid_s_interaction, the change in LDR minus Linear S MAE from 8× to 64× with the shallow path. The direct 64× comparison without the path and the change upon path removal were added after the grid results. In paired.csv, followup_*_off_minus_on is the signed change in LDR minus Linear. The manuscript expresses widening of the advantage with the opposite sign. Intervals use 10,000 paired percentile bootstrap draws over 4,955 sources, seed 42, conditional on the fitted models.

## Files and units

- runs.csv contains the run key, validation probability threshold, noise report count, MAE in ms and F1 fractions at ±50, 100, 200 and 500 ms. Thresholds are fixed across tolerances.
- picks.npz contains numeric arrays only. For each run key, suffix _residual gives the signed peak sample minus the reference sample, including unreported peaks. Multiply by 10 for ms. Suffix _report is a binary reporting decision. The same permuted event order is used throughout. The cluster array groups records from the same source using integer codes local to this release.
- LEQNet-V2B arrays with suffix _bin and refbin_p or refbin_s give zero-based distance bins for predicted peaks and references, respectively. Bin width is five samples. Distance is measured to the nearest half-pixel interpolation centre. s_bins.csv gives reference-bin sample counts and hit percentages across 15,000 event–seed pairs, regardless of reporting.
- paired.csv contains mean differences and pointwise 95% limits in ms. LEQNet-V2B keys list the minuend before the comparator.
- For F1, count only reported peaks within the inclusive tolerance as true positives. Divide twice that count by the sum of the 5,000 events and all event and noise reports. Mistimed reports count as a miss and a false positive.
- sha256.json authenticates file contents against the recorded checksums. See the repository for the original inference code and the earlier releases.

[Repository](https://github.com/moonhjq-svg/dilapick-ldr) · [STEAD](https://github.com/smousavi05/STEAD) · [Previous release](https://github.com/moonhjq-svg/dilapick-ldr/releases/tag/v1.1.0)
