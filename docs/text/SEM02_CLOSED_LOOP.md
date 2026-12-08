# SEM02 closed-loop retention study

## Slice 0 decision

The personal inventory gate failed. Counting distinct card IDs at their first appearance, before any family exclusions, AD49 has 13–599 cards per user. Even zero warm-up leaves 28 of 46 users short of 120. AD50 has 199–721 cards. At warm-up lengths of 0, 20, 50, 100 and half the observed events, respectively, 18/15/13/10/6 KARL users and 8/8/8/8/4 Language users qualify. The half-history boundary is user-specific. These counts are upper bounds for stricter exclusions. No labels or subsequent review counts enter inventory eligibility.

The user approved within-domain supplementation to retain all 54 users. Freeze each observed inventory as a text catalog. Exclude the first 20 events' text IDs, rank remaining personal text IDs by SHA-256 of SEM02/panel/id, then fill without replacement from the similarly ranked domain catalog. The catalog draws on frozen panel text availability, not response values, later frequency or review order. This assumes inventory availability at time zero. It cannot support an inference about previously unobserved organic deck adoption. Text IDs are the uniqueness unit here. Family exclusions for semantic evidence remain separate. [Locked decks](../../artifacts/text-pilot/sem02-closed-loop/decks-locked.json) contain 120 unique texts for each user. 31 KARL users require 2,342 supplemental placements in total. No Language user requires a supplement. The earlier decks.json was a diagnostic using observed introduction order and is superseded.

## Cached diagnostic

Pair the first encounter with the actual next occurrence of that card in the full sequence. Require both predictions to exist. A later scored repeat cannot replace an unscored first repeat. AD49 therefore inherits score selection. Use the difference in logits of nine-checkpoint mean On and Off Instant probabilities at first exposure. The outcome is binary success at first repeat. Fit a descriptive linear probability slope within user × first outcome × elapsed bin × Off Curve bin. Interval cuts are 600, 86400 and 604800 seconds and probability cuts are 0.5, 0.75 and 0.9. Adjust continuously for log(1 + seconds), Off Curve, log(1 + prior event count) and smoothed prior success (successes + 1)/(events + 2) before initial exposure. These history summaries are proxies. This analysis cannot establish conditional independence given all history.

Resample users with replacement 10,000 times with seed 3201, refitting nuisance coefficients via weighted within-cell cross-products. All draws were full rank. Slopes describe probability change per logit unit. Partial R² measures incremental in-sample explained residual variance. The intervals are exploratory and unadjusted for multiple comparisons.

| Panel | First result | Pairs in non-singleton cells / available | Slope (95% interval) | Partial R² |
|---|---|---:|---:|---:|
| AD49 | All | 497 / 549 | 0.362 (−0.009, 0.752) | 1.442% |
| AD49 | Incorrect | 306 / 348 | 0.594 (0.103, 1.094) | 2.858% |
| AD49 | Correct | 191 / 201 | −0.006 (−0.675, 0.268) | 0.00094% |
| AD50 | All | 2525 / 2535 | 0.313 (0.066, 0.504) | 0.804% |
| AD50 | Incorrect | 1093 / 1095 | 0.567 (0.181, 0.779) | 1.852% |
| AD50 | Correct | 1432 / 1440 | 0.105 (−0.040, 0.314) | 0.156% |

Additional signal is negligible for correct KARL first answers and weak for correct Language answers. Incorrect first answers show a positive association in both domains. Language has only eight clusters. Do not tune a policy or oracle from these findings. The diagnostic supplies no estimate of review savings.

## Reproduction and remaining gates

Run from the repository root with the existing CPU environment.

```sh
py=data/text-data/mps-env/bin/python
"$py" -m unittest scripts.text.check_sem02
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$py" -W error::RuntimeWarning -m scripts.text.sem02
bash scripts/text/run.sh check
ruff check scripts/text
ruff format --check scripts/text
git diff --check
```

[Gate output](../../artifacts/text-pilot/sem02-closed-loop/gate.json) records revision 089f1be40fe31fd3df877e41821cbedfd53276af, dirty, [source snapshot](../../artifacts/sources/experiment-sources/f50435fbec01b481865480de6a433288aaa76fdb511ee50301c15cd7c1829237/source.zip), timing and per-user counts. Adjacent pairs arrays store panel-local user index, first outcome, elapsed seconds, raw Curve, first logit shift, repeat outcome, log history size and smoothed accuracy. No training or calibration occurred.

## Replay and resource gate

The [direct recurrent scan](../../artifacts/text-pilot/sem02-closed-loop/parity.json) compared Release and nine individual checkpoints against the existing CPU 64-event offline scan on each panel. It failed the strict absolute error gate. AD49 Curve/Instant maxima were 1.3113e-6 and 8.3447e-7 with 12 and 0 violations. AD50 maxima were 2.3246e-6 and 1.1325e-6 with 241 and 3 violations. AD17 uses the existing archived QA head check across six domain/fold combinations. The direct scan comparison covers raw outputs. It does not certify corrected ensemble outputs.

The alternative retains the completed 64-event boundary state, recomputes the currently visible prefix in the original scan order and discards candidate states after a query. The scheduler batches the 90 candidate days, extracting only the selected card and shared streams, with identical within-search history and permutation. The probability gate uses Release Instant at each candidate. Candidate intervals are integer days. A no-crossing result is censored beyond the horizon. The linear interpolation between adjacent grid points is descriptive only.

The [O1 development fit](../../artifacts/text-pilot/sem02-closed-loop/o1.json) uses 164 KARL fold 2 training users, 14,488 cards and 22,941 events. The first fit hit the growth bound of 100 (repeat NLL 6364.83). Raising that bound to 10,000 produced an interior estimate of 265.37 (NLL 6328.03), initial stability 0.357 days and first success probability 0.5833. Growth at this scale warrants a development calibration check before formal use. No final-panel outcome entered fitting.

## CPU cost probe

The [paired timing](../../artifacts/text-pilot/sem02-closed-loop/throughput.json) uses one CPU thread, FP32 models, development Qwen 8B texts, synthetic user dev, seed 0, O1, Policy B On, threshold 0.90, Release plus all nine frozen R50 checkpoints. No training or weight updates occurred. Setup took 0.156 s, excluded from event timing. Day 1 through 4 introduce two cards daily, followed by two review-only days. The cost fixture uses distinct families and no warm-up. Success maps to Good and failure to Again. One extra learning event follows introduction and one follows a failed review, one second later. This fixture exercises the computing path and cannot estimate treatment effects.

For the same 27 events and 17 interval searches, sequential search took 2.866 s of 5.767 s total (4.68 events/s). Batched search took 0.254 and 0.248 s of 3.102 and 3.143 s (8.70 and 8.59 events/s). All event times, outcomes and scheduled days agreed. The direct recurrence achieved 34.02 events/s but failed the panel gate above. Exclude it from accepted performance claims. These are single-fixture observations, with no uncertainty estimate.

The nominal matrix has 54 × 32 × 5 × 6 × 3 × 4 = 622,080 trajectories before daily re-estimation and any second-stage encoder. Identical controls could reduce this to 311,040 unique trajectories if equality is proven. An implementation can reuse Base and Off across policies and Off for the semantic arms of Policy A. Checkpoint batching, causal reuse of intermediate scan products and matched-control reuse are unmeasured.

All evidence uses dirty revision 089f1be40fe31fd3df877e41821cbedfd53276af. The individual JSON records pin distinct source archives. [Direct replay source](../../artifacts/sources/experiment-sources/90c98ebd7ed86dec6049e9df58bbf520b7dc923282421df5d6697187ec926350/source.zip), [O1 source](../../artifacts/sources/experiment-sources/78e480704854e9f701e7ba619f417cacc78da460180bd43498299f26f043b4d1/source.zip) and [paired timing source](../../artifacts/sources/experiment-sources/d01a564951e9f9bb69cee7da396d66ebe9e4f4806e765de52c2dc8ee16e935b1/source.zip) are preserved.

```sh
py="$PWD/data/text-data/mps-env/bin/python"
"$py" -c 'from scripts.text.sem02_loop import calibrate; calibrate()'
"$py" -c 'from scripts.text.sem02 import parity; parity(exact=False)'  # Expected gate failure
"$py" -c 'from scripts.text.sem02 import parity; parity()'
python3 scripts/r01_queue.py run --owner sem02 --claim cpu-heavy --timing --purpose "SEM02 paired CPU probe" --expected-minutes 3 -- "$py" -c 'from scripts.text.sem02_loop import benchmark; benchmark()'
python3 scripts/r01_queue.py run --owner sem02 --claim cpu-heavy --timing --purpose "SEM02 long CPU probe" --expected-minutes 10 -- "$py" -c 'from scripts.text.sem02_loop import benchmark; benchmark(full=True)'
```

## Pending

Formal runs await a budget decision. Complete corrected prediction parity, teacher isolation, four-grade scheduling, daily re-estimation, natural family masks, warm-up, development Monte Carlo precision, paired-user analysis and independent review before making a savings claim.

## Long-history budget probe

The [90-day development run](../../artifacts/text-pilot/sem02-closed-loop/cost90.json) used the same CPU, student, models, text and decision settings with 120 introductions in 60 days, then 30 review-only days. It also caches first occurrence indices. [Source archive](../../artifacts/sources/experiment-sources/1310374046be9263384e76a39818e4a8e788a5fd48b01d4c0c4884484ae81999/source.zip), dirty revision 089f1be40fe31fd3df877e41821cbedfd53276af. Setup took 0.174 s separately. In 205.856 s the simulator processed 762 events including introductions, 120 learning steps, 450 reviews and 72 relearning steps. The 570 searches took 10.586 s and the answer path took 195.263 s. This is 3.70 events/s with 94.9% spent on answers. Only 378/450 reviews were successful at a 0.90 predicted threshold. This single cost fixture has no comparison arm and cannot establish matched retention or review savings.

At this rate 54 users × 32 replicates × 5 thresholds for one B On oracle would cost approximately 494 single-thread hours. Multiplying the same rate by 622,080 nominal trajectories yields 35,572 hours. This is a scale illustration only. Costs differ across policies and oracles, especially for Base. Calibration, repeated daily estimates, transfer and encoder extensions require separate budgeting. At 205.86 seconds per trajectory, a 24-hour single-thread budget covers about 419 such trajectories. Optimizing only candidate search could remove at most about 5% of current time. Prioritize the answer recurrence, then benchmark multiple independent lanes before allocating the formal compute budget.

## Stage close

The user deferred the formal matrix after the cost probe. The long [prefix replay](../../artifacts/text-pilot/sem02-closed-loop/prefix.log) was interrupted before completing the first model. No full prefix error bound is available. [13 focused tests](../../artifacts/text-pilot/sem02-closed-loop/unit.log) and [24 existing checks](../../artifacts/text-pilot/sem02-closed-loop/check.log) passed. Ruff lint, format and Git diff whitespace checks passed. Full independent acceptance remains pending with the formal study. No commit was made.

## SEM02-Fast-01 protocol

This follow-up is a single-checkpoint exploratory screen. It keeps the original parity failure on record. The preselected checkpoint is AD46 R50 fold 3 seed 2042. CPU inference uses FP32, one Torch thread per process, three workers and batches of at most 32 independent lanes. The opt-in [Fast entry](../../scripts/text/sem02_fast.py) leaves the original replay, training and scoring paths unchanged. No new training occurs. The parent starts the clock before numerical imports and kills the child process group at 594 seconds. The child includes model loading, calibration probes, simulation, resampling and output in this budget. Queue admission and separate regression tests are outside the experimental clock.

Run from the repository root with a fresh output directory. Reuse the existing frozen assets, O1 calibration and locked text inventories. The supervisor refuses existing output directories.

```sh
py="$PWD/data/text-data/mps-env/bin/python"
dest="$PWD/artifacts/text-pilot/sem02-closed-loop/fast-01-reproduction"
python3 scripts/r01_queue.py run --owner sem02 --claim cpu-heavy --timing --expected-minutes 10 --purpose "SEM02 Fast 01 controlled CPU screen" --launched-by "agent, SEM02 Fast" -- "$py" -m scripts.text.sem02_fast "$dest"
"$py" -m unittest scripts.text.check_sem02
bash scripts/text/run.sh check
ruff check scripts/text
ruff format --check scripts/text
git diff --check
```

### Decision validation and scheduling

Use the 14-day development fixture for paired trajectory digests across anchored full search, direct full search and direct pruned search at 0.95. The anchored path recomputes the visible prefix at each step, carrying only completed 64-event boundaries. Compare all 90 candidate probabilities before fallbacks in both exhaustive executions. Shadow the first crossing at four thresholds. Require maximum deviation below 1e-5, zero off-band shadow divergences and identical event, outcome and due-day digests. Require equal Policy A On, Perm and Off digests on the same fixture. The engineering gate only covers the checked decisions. It does not supersede the stricter original offline FP32 test.

The B gate is in [0,1]. For evidence E, the two endpoints of the possible semantic probability interval are the raw probability and sigmoid(logit(raw) + E). Evaluate the Release query only when that interval intersects the threshold band or at the raw crossing for diagnostics. A midpoint value at excluded candidates preserves the crossing decision and is never reported as a measured semantic probability. The guard recomputes the visible history in reference chunks for a candidate within 1e-5 up to and including the first crossing. Diagnostic shifts are evaluated at the raw crossing or day 90 when censored. Day 91 denotes no crossing within 90 days, beyond the experimental horizon. The scheduler fixes the due day after the answer or its immediate learning step. The event order within each day places older due dates first, then lower card IDs and finally introductions. No workload cap is imposed.

### Selection and inference

The development fixture uses a synthetic O1 learner with 20 warm events and 120 development text vectors, each assigned a separate family. Test 0.90, 0.95, 0.975 and 0.99 and select the narrowest pair that brackets 90% in increasing order for all five arms. If none does, lock the two extreme thresholds. The daily review probe diagnoses reachability. Final results never select thresholds. Rank KARL user IDs by SHA-256 of SEM02-Fast-01/user. The included cohorts are nested at 4, 8 and 12 users with seed 0, then 12 with seeds 0 and 1. L3 is the planned maximum in this run. A stop at 510 seconds drops any incomplete increment. Four users at seed 0 also receive B-Perm and wrong-only C-Perm at both thresholds. Permutation is addressed by user, seed, card and review index, with one within-group permutation shared across candidate times.

Use the locked deck and first 20 real events to initialize each user's frozen states. The simulation starts on the next calendar day. Only the fixed catalog, families and prefix are available to the simulation. Binary success maps to Good and failure to Again. At first exposure store the response before the separate one-second learning step. C-On applies the first Instant shift with unit coefficient to the first scheduled interval. C-Wrong applies it only after an incorrect first exposure. B-On recomputes evidence from all visible non-family events using the latest Release recall curve per card. O1 receives only its own elapsed time and simulated outcomes. Its parameters are shared across users. The CRN address uses the deck position as the simulated card identifier. Wrong-group review counts include all later reviews of the corresponding cards.

Average seed counts within user, then average user-specific event retention and fractional savings. Also report the pooled ratio. Percentile intervals use 10,000 paired user resamples with seed 3202 and recompute arm-specific interpolation per draw. Refuse unsupported interpolation and record coverage. Matched inference requires increasing brackets for both arms. A draw missing a bracket cannot certify the acceptance gate. Stock is the mean O1 probability over introduced cards at day + 0.9, endpoint is the last daily stock. The first change denominator is the number of initial schedules and the subsequent denominator is the number of review-triggered schedules, including those due beyond the horizon. Each change compares semantic and raw intervals on the same realized history. Treatment contrasts compare independently evolving histories.

## Fast-01 results

**Actual 90% retention was outside the common range.** The [development probe](../../artifacts/text-pilot/sem02-closed-loop/fast-01/dev.json) selected predicted thresholds 0.95 and 0.975. Its five actual rates ranged from 88.50% to 88.93% and from 91.22% to 91.95%, respectively. The daily probe achieved 99.02%. The final panel's common observed interval was 86.7751%–89.2423%. All 90% matched estimates remain unavailable. Do not extrapolate or use final results to retune thresholds. This screen has a single synthetic development learner, one final seed, one checkpoint and no independent test of concept transfer.

The [run manifest](../../artifacts/text-pilot/sem02-closed-loop/fast-01/run.json) records dirty revision 089f1be40fe31fd3df877e41821cbedfd53276af, [experiment source](../../artifacts/sources/experiment-sources/b50739a3338cf40f00f4a4ff38fc71f1b19b8ed18f0576e63683e87f9ac21e80/source.zip), weight and input hashes. [Wall time](../../artifacts/text-pilot/sem02-closed-loop/fast-01/wall.json) was 511.085 seconds. The live queue output for ticket 000017-sem02 recorded these intermediate timestamps (run.json retains the final elapsed time and per-increment durations). Decision checks completed at 48.97 s and threshold selection at 164.69 s. L0 finished at 259.39 s, permutation at 306.93 s, L1 at 392.06 s and L2 at 492.53 s. L3 was incomplete at the 510 s cutoff and contributes no rows. The 120 complete primary trajectories used 12 users and seed 0. Their 118,872 events ran in 280.162 s of main cohort processing, or 424.30 events/s including feature work, Oracle, guard replays and scheduling. This excludes the 20-event prefixes from the event numerator. The primary search evaluated 32,284 of 1,697,940 candidate gates, skipping 98.10%. These counters describe pruning before fallback. There were 631 guard replays across the five arms, including 131 B-On full grids. Including all such additional B-On queries gives 44,074 queries or a net reduction of 97.40% against one full grid per B-On search. The additional 16 permutation trajectories processed 16,030 events in 47.54 s.

All 592 short-run decisions agreed across the three execution paths. Maximum candidate probability difference was 3.266e-7. No shadow interval diverged, and the three Policy A trajectory digests matched. This supports conditional Fast use with guards. It does not certify unrestricted equivalence.

### Fixed predicted thresholds

[Primary rows](../../artifacts/text-pilot/sem02-closed-loop/fast-01/rows.json) retain daily stock and trajectory digests. [Summary](../../artifacts/text-pilot/sem02-closed-loop/fast-01/summary.json) includes both equal-user and pooled estimates. Rates, counts and savings in the main table use equal user weights. Schedule changes divide the total number changed by the total number of decisions in that category across users. Counts are per user over 90 days. Every arm has 120 introductions, 120 learning steps, 120 first reviews and zero backlog. Savings are means of paired fractions, so they can differ from ratios of displayed means. CI denotes an unadjusted paired 95% percentile interval.

| Target | Arm | Event % | Mean stock % | End % | Reviews | Relearn | Initial / later schedule changes % | Saved vs Off %, CI | Saved vs Base %, CI |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| .950 | Base | 86.78 | 98.24 | 99.84 | 601.58 | 79.75 | 0 / 0 | −2.33 [−3.32, −1.27] | — |
| .950 | Off | 86.58 | 98.21 | 99.82 | 588.00 | 79.08 | 0 / 0 | — | 2.24 [1.23, 3.20] |
| .950 | B-On | 86.43 | 98.20 | 99.82 | 587.33 | 79.92 | 0 / 20.20 | 0.12 [−0.43, 0.63] | 2.36 [1.34, 3.33] |
| .950 | C-On | 86.58 | 98.21 | 99.82 | 588.00 | 79.08 | 0 / 0 | 0 [0, 0] | 2.24 [1.23, 3.20] |
| .950 | C-Wrong | 86.58 | 98.21 | 99.82 | 588.00 | 79.08 | 0 / 0 | 0 [0, 0] | 2.24 [1.23, 3.20] |
| .975 | Base | 89.62 | 98.35 | 99.93 | 773.08 | 80.50 | 0 / 0 | −3.76 [−4.53, −2.97] | — |
| .975 | Off | 89.28 | 98.33 | 99.92 | 745.42 | 80.33 | 0 / 0 | — | 3.61 [2.86, 4.32] |
| .975 | B-On | 89.24 | 98.33 | 99.93 | 744.83 | 80.50 | 0 / 14.07 | 0.04 [−0.87, 0.92] | 3.66 [2.87, 4.50] |
| .975 | C-On | 89.28 | 98.33 | 99.92 | 745.42 | 80.33 | 0 / 0 | 0 [0, 0] | 3.61 [2.86, 4.32] |
| .975 | C-Wrong | 89.28 | 98.33 | 99.92 | 745.42 | 80.33 | 0 / 0 | 0 [0, 0] | 3.61 [2.86, 4.32] |

### Mechanism and incorrect first answers

The 12 users produced 627 incorrect introductions among 1,440 distinct user-card exposures per threshold. For these 627, the mean absolute C-Wrong probability change at the raw crossing was 2.44 and 2.45 percentage points. None changed the initial scheduled day. C-On also changed no first interval. Both C arms produced the same complete digests as Off for all 24 user-threshold pairs. This establishes loss of the measured first-interval signal under this grid and flow. It does not identify the share caused by the one-day minimum separately from other rounding effects.

| Target | Arm | First repeats correct / 627 | Reviews of initially incorrect cards | Correct reviews | First schedule changes |
|---|---|---:|---:|---:|---:|
| .950 | Base | 371 | 3,825 | 3,211 | 0 |
| .950 | Off, C-On, C-Wrong each | 370 | 3,779 | 3,163 | 0 |
| .950 | B-On | 370 | 3,795 | 3,177 | 0 |
| .975 | Base | 367 | 4,875 | 4,247 | 0 |
| .975 | Off, B-On, C-On, C-Wrong each | 367 | 4,735 | 4,105 | 0 |

On realized B-On histories, 1,015 subsequent intervals lengthened and 409 shortened at .950, versus 880 and 378 at .975. Across independent trajectories B-On saved only 8 and 7 reviews in total versus Off. Relearning increased by 10 and 2 events. Interval changes can fall after day 90 or alter later outcomes and intervals. Their count cannot be interpreted as reviews saved. At .975 the lower endpoint of the B-On minus Base event-retention CI was −0.622 percentage points, below the −0.5 point margin.

In the [four-user control](../../artifacts/text-pilot/sem02-closed-loop/fast-01/control.json), B-Perm saved 1.21% and 0.20% versus Off, while corresponding B-On savings were 0.46% and 0.36%. C-Perm matched Off. These small [paired controls](../../artifacts/text-pilot/sem02-closed-loop/fast-01/perm.json) provide no consistent ordering favoring real text.

There is no evidence here for 2% incremental semantic savings. A larger identical O1 run is low priority. First check the unusually strong O1 stability growth and its transport to new learners, then bracket actual retention using a larger independent development panel. An O2 study can test deliberately hidden concept effects, with an independent transfer mechanism and unchanged scheduler. It would be sensitivity evidence only.

### Post-run diagnostics

The original run compared guarded semantic probabilities with direct raw probabilities in mechanism diagnostics. This produced small numerical residuals even for Base and Off, with aggregate absolute probability differences of about 1.23e-5 and 1.37e-5 across all subsequent schedules. The archived JSON is unchanged. A subsequent diagnostic-only fix uses the reference raw curve and its crossing when a guard fires. The scheduled probability calculation is unchanged. A forced-guard regression verifies exactly zero control shifts and identical trajectories. Counts, paired savings and retention calculations do not use diagnostic shifts. The full timing above belongs to the archived source, before this fix.

### Acceptance

[19 focused checks](../../artifacts/text-pilot/sem02-closed-loop/fast-01/units-reviewed.log) passed after the diagnostic correction. [24 existing checks](../../artifacts/text-pilot/sem02-closed-loop/fast-01/regression.log) passed separately. Ruff lint, format and whitespace checks passed. Two independent read-only reviewers verified the causal path and independently reproduced the fixed-threshold paired estimates, including the 10,000 draws for each weighting. They identified the diagnostic residual, table rounding and denominator descriptions. Both reported zero Blocker, zero Major and zero Minor after rechecking the fixes. No second full simulation was performed. The experiment and the post-run fixes remain uncommitted.
