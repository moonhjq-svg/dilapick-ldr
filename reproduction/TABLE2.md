# Table 2 | STEAD evaluation and timing protocol

Run `python reproduction/table2.py` from the repository root with Python 3.10+.
The script computes F1 from [counts](table2_counts.csv) and medians from
[individual TensorRT timings](table2_ms.csv). The parameter counts are reported
model metadata. This check needs neither data access nor a GPU.

## Comparability

Each row uses one set of weights and the same [10,000 test windows](../data/stead_50k_50k_index.csv)
(split = test, 5,000 events and 5,000 noise records, 100 Hz, 60 s, three channels).
The comparison provides context at a 0.5 s tolerance. Training histories and
inference pipelines differ. Either pretrained model may have encountered test
records during STEAD pretraining. For controlled decoder comparisons, use the
three-seed results in Table 3.

| Model | Weights | P threshold | S threshold |
|---|---|---:|---:|
| PhaseNet | SeisBench stead v2 | 0.35 | 0.40 |
| EQTransformer | SeisBench stead v2 | 0.05 | 0.10 |
| LFTNet-inspired | Retrained study implementation | 0.20 | 0.30 |
| DilaPick Original | Seed 42 | 0.40 | 0.20 |
| DilaPick-LDR | Seed 42 | 0.20 | 0.20 |
| LEQNet-V2B Original | Seed 42 | 0.30 | 0.15 |
| LEQNet-V2B-LDR | Seed 42 | 0.15 | 0.15 |

## Inputs and weights

- PhaseNet and EQTransformer used SeisBench 0.11.7 pretrained weights without
  fine-tuning. With the corresponding SeisBench model class, use
  `from_pretrained("stead", version_str="2")` and evaluation mode.
- PhaseNet (P, S, noise) takes raw components in three 3,001-sample windows
  starting at zero-based indices 0, 1501 and 2999. For each component of each
  window, subtract its mean and divide by its maximum absolute centred value
  plus 1e-10. Discard the first and last 250 output samples per window. Place
  the retained probabilities at their original indices and average across
  contributing windows. Uncovered outer edges have zero scores. Select one
  maximum per phase after reassembly. The thresholds above were selected on
  validation windows with this adapter, maximizing F1, then recall, then
  preferring the lower threshold on the 0.05 to 0.95 grid in steps of 0.05.
- All other models use one 6,000-sample window. Subtract each component mean
  and divide by its population standard deviation floored at 1e-6.
  EQTransformer uses Z, N, E input order and its direct forward outputs
  (detection, P, S) without additional annotate preprocessing. The study models
  use sigmoid probabilities from their respective task logits.
- LFTNet-inspired is the authors' retrained implementation based on Guo et al.
  (2025), [doi:10.1029/2025EA004548](https://doi.org/10.1029/2025EA004548).
  Its checkpoint is specific to this comparison. The release includes no
  third-party weights or LFTNet-inspired training implementation.

Archived checkpoint file identities (SHA-256)

| Model | SHA-256 |
|---|---|
| PhaseNet | `761c46496139e9917a7480ff56f660914124c806511ea794f0005518358b09ec` |
| EQTransformer | `a7c0dead4bfc07df2e316e9230c28250f356841135ef13ccd4db33ed1a15c62e` |
| LFTNet-inspired | `4831221eb210d930e4e54821e36d6548324528118408ad84e545fec71fed0d75` |

## Scoring

Use the fixed validation thresholds above without test-set tuning. For each phase
independently, report the first global maximum if its probability reaches the
threshold. Detection does not gate a pick. A hit is an event report within
50 samples of the rounded reference, endpoints included. Noise reports are false
positives. A mistimed event report contributes one false positive and one miss.

`F1 (%) = 200 × hits / (5000 + event reports + noise reports)`

The counts use the archived TensorRT FP32 peak outputs and references rounded to
the nearest sample (ties to even). The earlier PhaseNet and DilaPick Original
logs truncated fractional reference samples. Rescoring both with rounded
references left all four hit counts unchanged at this tolerance.

## Latency

Jetson Orin NX, MAXN_SUPER, fixed clocks, batch one, TensorRT FP32, TF32
disabled. GPU inputs were resident. After 200 warm-up calls, CUDA events timed
10 blocks of 100 calls per model. Report the median of all 1,000 individual
times in milliseconds. PhaseNet includes window normalisation, the three native
evaluations and reassembly. The other rows time a single forward pass on
preprocessed input. Host transfers and peak picking are excluded throughout.
Columns in the timing file represent separate measurement sequences. Row
indices do not imply pairing between models.
