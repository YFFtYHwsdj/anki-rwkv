# AD50 frozen Language transfer

## Execution plan

1. Audit all three files in scripts/text/ad50.py and lock a chronological encoding budget before inference.
2. Test eligibility and grade handling in check_core.py. Encode locally with qwen.py and replay the four frozen arms.
3. Verify paired summaries, run the text checks and Ruff, and record the evidence in the ledger.

## Locked before scoring

Use the first 1,500 valid events per learner L01–L08, selected to bound single-machine Qwen time as in the prior Language screen. Score every event, with no training or selection. The [audit](../../artifacts/text-pilot/ad50-language/audit.json) pins the three sources, schemas, counts and ordered text digest. Keep grades 1–4 and types 0–3, sort by ascending timestamp_ms with stable file order. Reject ties in this fixed panel if detected and require strict earlier timestamps for evidence. Use grade >1 for success and the original grade for state. Reset all five streams and histories per learner. Keep KARL card and surrogate note indexing, shared deck, preset and user, seed 0 codes and masked duration. Exclude same card, same actual learner-scoped note, identical normalized text and direct character trigram set Jaccard ≥0.8 from evidence and behavior. Short strings use the whole string. No transitive expansion.

Join fields in order with spaces, apply NFKC, replace tags and sound references with spaces, HTML unescape, casefold and collapse whitespace. The notes are retrospective snapshots without historical edit timestamps. Encode sorted unique texts locally with pinned Qwen3-Embedding-8B Q4_K_M, last pooling and unit normalization, up to 8192 tokens including special tokens, retaining the prefix if necessary. No other metadata or templates.

Base uses the release. For folds 2–4 × seeds 2041–2043 average probabilities after individual inference. Off keeps the learned bias and sets delta to zero. On uses the spec. Perm additionally averages probabilities across seeds 501–503, independently shuffling visible similarities inside each historical first/repeat group per query, shared across checkpoints. No other arms. Separate first Instant, repeat Instant and repeat Curve. Report natural log loss first, then AUC with half credit for ties. Aggregate per-learner measures by label count and equally, omitting undefined AUC only. Report On minus each comparator, signs in learner order and paired 95% percentile intervals from 10,000 learner resamples (seed 20261208). Describe a stratum as directionally favorable only if all three LL contrasts are negative under both weightings. No promotion decision.

## Panel and limitations

The three files contain 678,382 reviews, 96,259 cards and 66,224 notes with 2–46 fields. All learner-scoped keys joined. Filtering removed 6,461 reviews, leaving 671,921 events with 43,772 distinct nonempty normalized texts. L08 had one adjacent inversion. No valid timestamps tied within learners. Logged timestamps proxy presentation times. The selected 12,000 events have no empty texts. After same-card removal, the history mask excluded 3,570 sibling pairs (L07), zero further exact pairs and 2,095 further near pairs (L01). [Coverage by learner](../../artifacts/text-pilot/ad50-language/coverage.json)

The early prefixes emphasize onboarding. First means first observed in the release. The screen cannot establish later retention, scheduling benefit, historical field availability or generalization to the full population. AUC is a weighted mean of within-learner rankings. A negative sign favors On for LL, a positive sign for AUC. Intervals are descriptive, without multiplicity correction. The eight learners are the sampling units.

Use `data/text-data/mps-env/bin/python -m scripts.text.ad50 encode` then the same command with `score` from the repository root with the [audit manifest](../../artifacts/text-pilot/ad50-language/audit.json) present. Preserve the original output directory before a fresh run. [Locked protocol](../../artifacts/text-pilot/ad50-language/lock.md) · [Runner](../../scripts/text/ad50.py) · [Scores and checkpoint hashes](../../artifacts/text-pilot/ad50-language/results.json) · [Predictions](../../artifacts/text-pilot/ad50-language/pred.npz)

Qwen used local Metal, batches of at most 24, and FP32 unit vectors. The [first encoding process](../../artifacts/text-pilot/ad50-language/encode.log) ran about 487 s from log creation to error, including preparation. It cached 1,888 vectors before llama-server rejected an 8,192-token request at exactly its context capacity. The [restart](../../artifacts/text-pilot/ad50-language/resume.log) increased server capacity to 16,384 while keeping the 8,192 input cap and encoded the remaining 691. [Both source records and matrix digest](../../artifacts/text-pilot/ad50-language/encoded.json). The resumed timer includes model hashing and server startup and shutdown, excluding the data scan. Evaluation uses the AD49 CPU replay in FP32, eight lanes, chunks of 64 and FP64 logit arithmetic and summaries. Evaluation time includes provenance, data preparation, model loading, inference, prediction export and bootstrap. Training seconds and training presentations/s are inapplicable. No updates.

## Measured results

On had the lowest LL and highest AUC in all three strata under both weightings. All three strata meet the locked directional criterion. First Instant has the clearest evidence. Off already accounts for 0.100970 of the 0.119562 sample LL reduction versus Base. The remaining gain survives the within-group permutation comparison, with lower LL for six learners. Both repeat heads improve for six learners but all repeat LL intervals include zero. These data leave the magnitude and even the direction of repeat transfer uncertain. The comparison cannot separate the intercept from fine-tuning.

All 13 [text tests](../../artifacts/text-pilot/ad50-language/checks.log) passed. Independent calculations from saved probabilities using average ranks and direct negative log probabilities matched every learner metric within 1e-12. Both weighted contrasts matched subtraction of the corresponding arm scores within 1e-12.

### First Instant (2,839 events, 1,723 successes)

| Arm | LL sample | LL equal | AUC sample | AUC equal |
|---|---:|---:|---:|---:|
| Base | 0.687244 | 0.744605 | 0.576174 | 0.590178 |
| Off | 0.586274 | 0.615250 | 0.579915 | 0.593623 |
| Perm | 0.581970 | 0.611503 | 0.582187 | 0.595334 |
| On | 0.567682 | 0.592571 | 0.598103 | 0.614504 |

| On minus | Metric | Sample Δ [95% CI] | Equal Δ [95% CI] | L01–L08 |
|---|---|---:|---:|---|
| Base | LL | -0.119562 [-0.223448, -0.046345] | -0.152034 [-0.228998, -0.071008] | `-+------` |
| Off | LL | -0.018592 [-0.040583, -0.004967] | -0.022679 [-0.048713, -0.004803] | `--+----+` |
| Perm | LL | -0.014288 [-0.035196, -0.003406] | -0.018933 [-0.043957, -0.002772] | `--+----+` |
| Base | AUC | +0.021929 [+0.010635, +0.033505] | +0.024326 [+0.011095, +0.038210] | `++++++-+` |
| Off | AUC | +0.018187 [+0.008221, +0.033757] | +0.020881 [+0.007455, +0.037275] | `++-++++-` |
| Perm | AUC | +0.015916 [+0.005927, +0.031817] | +0.019170 [+0.005152, +0.036690] | `++-++++-` |

### Repeat Instant (9,161 events, 7,146 successes)

| Arm | LL sample | LL equal | AUC sample | AUC equal |
|---|---:|---:|---:|---:|
| Base | 0.415568 | 0.403118 | 0.754674 | 0.752898 |
| Off | 0.415182 | 0.402724 | 0.756035 | 0.754615 |
| Perm | 0.415911 | 0.403418 | 0.755424 | 0.754038 |
| On | 0.414739 | 0.402388 | 0.757369 | 0.755891 |

| On minus | Metric | Sample Δ [95% CI] | Equal Δ [95% CI] | L01–L08 |
|---|---|---:|---:|---|
| Base | LL | -0.000829 [-0.002335, +0.000890] | -0.000730 [-0.002278, +0.001008] | `++------` |
| Off | LL | -0.000443 [-0.001906, +0.000931] | -0.000336 [-0.001731, +0.000933] | `++------` |
| Perm | LL | -0.001172 [-0.003311, +0.000457] | -0.001030 [-0.003046, +0.000438] | `++------` |
| Base | AUC | +0.002695 [+0.000706, +0.005344] | +0.002993 [+0.000695, +0.005852] | `+++++++-` |
| Off | AUC | +0.001334 [-0.000414, +0.003055] | +0.001276 [-0.000348, +0.002963] | `--+-++++` |
| Perm | AUC | +0.001945 [-0.000173, +0.004226] | +0.001853 [-0.000127, +0.004023] | `--++++++` |

### Repeat Curve (9,161 events, 7,146 successes)

| Arm | LL sample | LL equal | AUC sample | AUC equal |
|---|---:|---:|---:|---:|
| Base | 0.437450 | 0.426719 | 0.727763 | 0.726029 |
| Off | 0.437083 | 0.426353 | 0.729223 | 0.727511 |
| Perm | 0.437903 | 0.427166 | 0.728640 | 0.727111 |
| On | 0.436578 | 0.426023 | 0.731277 | 0.729557 |

| On minus | Metric | Sample Δ [95% CI] | Equal Δ [95% CI] | L01–L08 |
|---|---|---:|---:|---|
| Base | LL | -0.000872 [-0.003663, +0.002012] | -0.000697 [-0.003514, +0.002180] | `++------` |
| Off | LL | -0.000505 [-0.002598, +0.001421] | -0.000330 [-0.002359, +0.001505] | `++------` |
| Perm | LL | -0.001325 [-0.003906, +0.000516] | -0.001143 [-0.003572, +0.000517] | `++------` |
| Base | AUC | +0.003514 [+0.001087, +0.006214] | +0.003528 [+0.001252, +0.006007] | `-+++++++` |
| Off | AUC | +0.002054 [-0.000752, +0.004710] | +0.002046 [-0.000580, +0.004523] | `-++-++++` |
| Perm | AUC | +0.002636 [-0.000372, +0.005898] | +0.002447 [-0.000299, +0.005548] | `-+++++++` |

## Reproduction and timing

Resumed encoding took 243.58 s. Revision `e1875e957be2f7f61cb0f4a536b6d90bc234ffa8`, dirty=True. [Source snapshot](../../artifacts/sources/experiment-sources/e7692b79bcab6fb1ffc0c49a5aca054c2af21136b6aed97476cc2031d043199e/source.zip)

Evaluation took 102.61 s. Revision `e1875e957be2f7f61cb0f4a536b6d90bc234ffa8`, dirty=True. [Source snapshot](../../artifacts/sources/experiment-sources/e7692b79bcab6fb1ffc0c49a5aca054c2af21136b6aed97476cc2031d043199e/source.zip)

Long inputs truncated: 1
