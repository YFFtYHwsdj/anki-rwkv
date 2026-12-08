# Anki Language Learning: cross-learner sensitivity screen

## Predeclaration (written before scoring)

Question: does a text residual transfer beyond calibration of a frozen memory model to another learner's later repeats of content not seen among the training learners? This is the independent domain sensitivity check in [TXT02](TEXT_DECISION_PROTOCOL.md), not a policy experiment, deployment validation, or authorization to collect sketches. No hyperparameter search, outcome-based learner selection or replacement of empty folds.

- Use all eight release learners, each held out once. Scan all three JSONL files. For each learner take the first 1,500 graded reviews (or all if fewer), ascending shifted `timestamp_ms`, breaking ties by file order. Keep Anki ratings 1..4 and review types 0..3; binary success is 2..4. Use the logged event timestamp as a proxy for presentation, not inferred start time. Reset backbone and history by learner. Use all repeats in the other seven prefixes to fit; test repeats in the latter half (zero-based index >= floor(n/2)) only. This is within-learner time, not a cross-learner calendar split.
- Join cards and notes on learner-scoped keys. Join released fields in source order; normalize NFKC, strip tags and sound references, unescape HTML, casefold, collapse whitespace. Use only nonempty normalized text for matched fit and score rows; replay even when text is absent. Exclude from test any normalized exact match or character-trigram-set Jaccard >= 0.8 against **any** nonempty note text presented in any training prefix, including first sightings. For strings shorter than three use the whole string. Report exact and additional near exclusions; not a guarantee against translations, paraphrases, or shared fragments. No card state, interval, tags, deck, file names as separate features or profile metadata in the design.
- All note fields are **retrospective snapshots**. Schema inspection across all notes found `created_at_ms` but no modification timestamp or field version history. Creation cannot establish immutability. Templates and actual displayed sides are unknown. Even chronological history features are causal only conditional on the supplied snapshots.
- Frozen pinned NumPy two-head RWKV as in `text_backbone.py`, real four grades for state updates. Separate float64 logistic residual fits with the pilot objective: offset = clipped backbone logit, intercept and offset slope correction, mean loss and L2 coefficient 0.02 on every non-intercept coefficient, no learner weighting during fit. Primary contrast adds just the 64 signed v1 sketch bits. Separate arm adds only three coarse statistics (normalized character and whitespace-word counts in bins 1, 2..3, 4..7, 8..15, 16+; vocabulary diversity in quartiles; bin indices scaled to [0,1]); no fingerprint in that arm. Coarse statistics are not an anonymity guarantee.
- Secondary device-local history: preceding 16 events, excluding same note and missing text, two features (eligible count and signed success sum, /16), versus those same features plus summed signed-bit cosine and success-sign-weighted cosine (/16). Match the count arm's eligibility exactly. No raw bits or global identifiers fit in either history arm. Instant takes the current pre-answer design, Curve uses the design cached at the previous presentation of the card; backbone Curve is still evaluated at the current lag. No held-out learner participates in fitting.
- Measure natural-log binary loss separately on both heads. Publish label-weighted and equal-nonempty-learner differences (arm minus calibrated; history also minus counts), with paired percentile 95% intervals for both from 10,000 learner-cluster resamples, NumPy seed 20261206. Report fold directions without real IDs, and zero coverage explicitly. Intervals condition on fitted folds, not repeated retraining. Descriptive only with eight overlapping training sets. Use the TXT02 investment bar for the primary contrast: equal-user reduction >=0.002 on both heads, upper paired interval below zero and no label-weighted reversal. No selection among secondary arms to rescue the primary.

## Results

**The 64-bit sketch did not meet the investment bar.** Relative to calibrating the frozen backbone alone, it increased equal-learner log loss by 0.002716 nats/repeat on Curve and 0.002979 on Instant. The same six of eight held-out learners got worse on both heads. Weighting by labels also favored the no-text control. The Curve equal-learner interval narrowly includes zero: this is a failure to demonstrate improvement, not evidence of universal harm. Neither coarse statistics nor local similarity showed a gain close to the target.

**Coverage.** The complete release contained 678,382 reviews, 96,259 cards and 66,224 notes. Before taking prefixes, 6,461 reviews were excluded for being ungraded or manual/rescheduled. All eight learners reached the 1,500-event cap. In 12,000 replayed events there were no missing joins or empty normalized texts. Of 9,161 repeats, 4,883 fell in the test halves; 239 matched training text exactly and another 32 met the near-match threshold. The remaining 4,612 labels (3,615 successes) were identical across every comparison and head. The eight test counts in anonymous fold order were 577, 558, 653, 593, 462, 495, 596 and 678. Each fit used 7,860 to 8,382 repeat labels from the other seven learners. The unfiltered rows still updated state; filtering prevents direct training-content matches at the scored item, not incidental exposure in prior history.

The calibrated no-text control's absolute **label-weighted / equal-learner** losses in nats/repeat were **0.436399 / 0.433216** for Curve and **0.416596 / 0.413176** for Instant. Below, differences and paired 95% intervals are in **thousandths of a nat per repeat**. Negative favors the first arm. Signs follow the same eight anonymous folds throughout, not sorted by effect. `Calibration` means the matched no-text intercept and slope, not the uncalibrated checkpoint.

| Head | Contrast | Label-weighted difference [95%] | Equal-learner difference [95%] | Fold signs |
|---|---|---:|---:|---|
| Curve | 64 bits vs calibration | +2.833 [+0.089, +5.745] | +2.716 [-0.030, +5.693] | `+-++-+++` |
| Instant | 64 bits vs calibration | +3.140 [+0.513, +6.191] | +2.979 [+0.370, +6.041] | `+-++-+++` |
| Curve | Coarse stats vs calibration | +0.099 [-0.197, +0.400] | +0.096 [-0.191, +0.380] | `-+++++-+` |
| Instant | Coarse stats vs calibration | +0.016 [-0.187, +0.196] | +0.005 [-0.187, +0.180] | `--++++-+` |
| Curve | Counts vs calibration | +0.051 [-0.359, +0.480] | +0.077 [-0.363, +0.537] | `---++++-` |
| Instant | Counts vs calibration | -0.019 [-0.119, +0.093] | -0.013 [-0.118, +0.103] | `--+-++--` |
| Curve | History vs calibration | +0.051 [-0.355, +0.476] | +0.077 [-0.359, +0.528] | `---++++-` |
| Instant | History vs calibration | -0.030 [-0.132, +0.082] | -0.023 [-0.131, +0.092] | `--+-+++-` |
| Curve | History vs matched counts | +0.001 [-0.018, +0.020] | ~0 [-0.018, +0.019] | `-++---+-` |
| Instant | History vs matched counts | -0.011 [-0.024, +0.001] | -0.011 [-0.024, +0.002] | `----+-+-` |

**Interpretation.** On Instant the similarity terms improved on matched counts for six learners, but the equal-learner difference was only -0.000011 nats/repeat and its interval included zero. Curve showed essentially no separation. These are early capped histories of eight language learners, not a representative population. With no historical field versions, even a positive result could reflect later note edits or undisplayed answer text. The local-history arm simulates a device with one learner's past events; actual device boundaries are not observed. This screen supplies no case for collecting a global fingerprint and does not test whether changing a scheduling policy helps learners.

## Reproduction

<a id="archived-source"></a>

**Historical sources** · Run the scripts, commands and batch jobs on this page in a separate copy of the [complete archive](../../artifacts/sources/experiment-sources/9e90cd4efd0125d388fed2a46c811e5a6708832bd1708ef0ea2d08eceef35a03/source.zip) with the original `scripts/text/` layout. Each section and [experiment-sources](../../artifacts/sources/experiment-sources/) identify the original revision. See the [specification](SEMANTIC_ARCHITECTURE_SPEC.md) for current commands.

Run from the repository root with the three authorized local release tables and the pinned research weights already installed as described in `scripts/text/text_backbone.py`. No network, GPU, learner selection flag, or fit-time tuning is needed. Use a fresh output path for a repeat; the runner refuses to overwrite evidence.

```sh
/var/folders/f0/dh90nqcx6rsgf1558f91wmz40000gn/T/opencode/semantic-venv/bin/python -B -m scripts.text.text_language_screen --output artifacts/text-pilot/anki-language-loo.json
```

[Aggregate JSON](../../artifacts/text-pilot/anki-language-loo.json) (local, Git-ignored): release revision and all three full input SHA-256 hashes, weight hashes, versions, fold counts/losses, both bootstrap summaries and unrounded fold deltas. `capture_source` ran before reading reviews; its scoped source ZIP including manifest is embedded as base64 to avoid a separate workspace artifact. Tested base commit `ce093612ecf1b232ace6c7c46cd8abb8630e9fc5`, dirty tree; actual source fingerprint `3d53aae3a446f3baf873e568f2fe89a20248721af59fb78db8d69bb9cdfc209c`. SHA-256 of the report bytes preceding the Results heading: `a50f6fc5f5e43008aa68717fdaea9fe132f14b2f44a38facd69db0849ee95b65`.

Measured 31.95 seconds from before source capture through aggregation, excluding final JSON serialization. CPU arm64, Python 3.9.6, NumPy 1.26.4, SciPy 1.13.1, PyArrow 21.0.0. Synthetic checks covered near-match detection, hidden current grade, hidden suffix, Curve's prior cached design, and Hard counting as a success in the history. The embedded source manifest and all reported weighted point differences were independently checked against the files and fold aggregates. No participant rows, identifiers, text, learned coefficients or reusable content sketches were exported.
