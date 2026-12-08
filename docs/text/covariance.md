# TXT16–43 · Relative similarity, covariance and retraining

<a id="archived-source"></a>

**Historical sources** · Run the scripts, commands and batch jobs on this page in a separate copy of the [complete archive](../../artifacts/sources/experiment-sources/9e90cd4efd0125d388fed2a46c811e5a6708832bd1708ef0ea2d08eceef35a03/source.zip) with the original `scripts/text/` layout. Each section and [experiment-sources](../../artifacts/sources/experiment-sources/) identify the original revision. See the [specification](SEMANTIC_ARCHITECTURE_SPEC.md) for current commands.

TXT16–31 test pairing, windows, scales and readouts. TXT32–38 test full-parameter training. TXT39–43 examine residuals, history groups and weighting.

## Contents

- [TXT16 · Relational input only](#txt16)
- [TXT17 · Raw cosine similarity and response covariance](#txt17)
- [TXT18 · Response covariance alone and learnable time scales](#txt18)
- [TXT19 · Uniform weighting, short-term history and dual states](#txt19)
- [TXT20 · Masking recent semantic history](#txt20)
- [TXT21 · Stability of history older than 7 days](#txt21)
- [TXT22 · Retesting multiscale response covariance](#txt22)
- [TXT23 · Nonlinear cosine transforms and response covariance](#txt23)
- [TXT24 · Similarity compression and piecewise ablation](#txt24)
- [TXT25 · Which historical signals should similarity weight?](#txt25)
- [TXT26 · Pre- and post-response representations and linear projections](#txt26)
- [TXT27 · Interaction between responses and pre-response state](#txt27)
- [TXT28 · Input scaling for response covariance](#txt28)
- [TXT29 · Symmetric scaling of three history signals](#txt29)
- [TXT30 · Lightweight similarity with independent encoding](#txt30)
- [TXT31 · Exploring the predictive ceiling of full-history associative readouts](#txt31)
- [TXT32 · Relational features in the full RWKV model](#txt32)
- [TXT33 · Freezing versus unfreezing with the same associative readout](#txt33)
- [TXT34 · Joint fine-tuning after mixed-event pretraining](#txt34)
- [TXT35 · Fine-tuning RWKV with the TXT31 readout fixed](#txt35)
- [TXT36 · Out-of-fold intercept calibration and prediction ranking](#txt36)
- [TXT37 · Multi-seed verification of fine-tuning with a fixed readout](#txt37)
- [TXT38 · Exposure to similar cards and response pairing](#txt38)
- [TXT39 · Responses and prediction residuals on related cards](#txt39)
- [TXT40 · Associative signals from first and repeat responses](#txt40)
- [TXT41 · Related responses before and after the last review](#txt41)
- [TXT42 · Actual review boundaries and recent windows](#txt42)
- [TXT43 · Weighting repeat reviews by event or by card](#txt43)

## Experiment log

These records retain each round’s original sample, criteria, timing scope and statistical conventions.

<a id="txt16"></a>

## TXT16 · Relational input only

[Original evidence](../../artifacts/text-pilot/txt16/)

### Prespecified plan

Freeze Qwen3-Embedding-8B Q4_K_M and RWKV without KARL fine-tuning. Offline, center on the mean of distinct training stems in each fold and renormalize. Content enters only through scalar cosines between the current stem and strictly earlier stems from other families. The network receives no absolute vectors, stem regressions, fingerprints, text IDs, topic coordinates or trainable vector projections. RWKV entity states and text-free calibration stay unchanged. All additions summarize history. Reuse TXT12 warm/cold replay, KARL user folds 0/2/3/4, warm-family training and second-half cold-family repeat queries. Seal bucket 1, exclude 38 and cap histories at 800. The primary aggregate again covers folds 2/3/4 with 139 users and 3058 events. Report bucket 0 separately. This rechecks the mechanism on the same development sample.

Apply exponential decay over 1 hour, 1 day and 30 days. All variants retain four global statistics (count, signed response, repeat flag and repeat prediction error). A uses only these. B weights all four by centered cosine. C permutes stems separately within train and test before computing cosines, independently per seed. D substitutes the weighted mean similarity for each event within each scale and first/repeat group, preserving total and repeat similarity while breaking individual response matches. E adds only similarity-weighted counts and repeat volume. F adds only B minus D, the within-group covariation of similarity with responses and errors. G uses raw cosine. B, A and G must match their TXT12 diagnostics.

Train only the TXT12 diagnostic 24-dimensional history readout on CPU fp32 with batch 256, 8 epochs, AdamW 0.002, equal-weight dual-head BCE, final-step scoring and seeds 2026–2028. Average metrics over seeds and draw 5000 paired user bootstrap samples. Require positive lower bounds on Instant event accuracy gains and lower loss for B against both A and C. For matching, B versus D must also improve loss consistently across all three primary folds with the pooled difference interval below zero. Equal-user metrics, query-time Curve and other arms are secondary. No new users confirm this result. Do not extrapolate to scheduling or lightweight models.

### Results

**Relative information alone improved Instant prediction on this sample.** B gained 0.665 percentage points [0.177,1.212] in event accuracy over A and 0.774 points [0.279,1.357] over C. Event loss fell by 0.003227 [0.000488,0.006258] and 0.003364 [0.000565,0.006480], respectively. Both comparisons passed. Equal-user accuracy rose by 0.625 points [0.129,1.138] versus A, but the equal-user loss difference −0.003858 [−0.009518,+0.001686] still spanned zero. A, B and G reproduced every TXT12 prediction for matching folds and seeds. The controls are new, the sample is reused.

**Individual responses to related cards carried more information.** B minus D gave an Instant event loss difference of −0.003439 [−0.006427,−0.000783], with −0.003731, −0.002956 and −0.003590 in folds 2/3/4. Equal-user loss differed by −0.005286 [−0.010524,−0.000380]. Event accuracy changed by +0.480 points [−0.010,1.026], an inconclusive result. Legacy fold 0 gave a loss difference of −0.006002. Holding exposure to similar content fixed still leaves potential confounding by question type and practice order and cannot separate response and prediction-error effects. F retained only within-group covariation and had the highest point estimate of event accuracy, but its equal-user accuracy fell slightly below A. Superiority to B remains unproven.

Each pair shows Instant / query-time Curve for event accuracy, event loss and equal-user loss in order. Metrics are averaged across seeds without ensembling probabilities. See [statistics](../../artifacts/text-pilot/txt16/metrics.json) for full intervals and equal-user accuracy.

- A Global history, 83.27% / 83.28%, 0.369496 / 0.377935, 0.438750 / 0.451695.
- B Centered similarity paired with historical responses, 83.93% / 83.53%, 0.366269 / 0.374743, 0.434892 / 0.447661.
- C Shuffled matches, 83.16% / 82.98%, 0.369632 / 0.378372, 0.439284 / 0.453356.
- D Within-group mean similarity, 83.45% / 82.95%, 0.369708 / 0.377615, 0.440178 / 0.451411.
- E Similar-content exposure only, 83.28% / 83.24%, 0.369648 / 0.378062, 0.440239 / 0.453002.
- F Within-group covariation only, 84.10% / 83.34%, 0.366191 / 0.375130, 0.436040 / 0.451137.
- G Uncentered cosine, 83.38% / 83.27%, 0.369814 / 0.376520, 0.437895 / 0.446139.

### Reproduction and limitations

[Training script](#archived-source) (`txt16.py`) · [Scoring script](#archived-source) (`score_txt16.py`) · [Tests](#archived-source) (`check_txt07_16.py`) · [Training log](../../artifacts/text-pilot/txt16/run.json) · [Predictions and logs](../../artifacts/text-pilot/txt16/) · [Source snapshot](../../artifacts/sources/experiment-sources/6293ffe92a23d54b9840b4c3d72ae8c931f02590a61e23908ae0f62faecab852/source.zip). Base ce093612ecf1b232ace6c7c46cd8abb8630e9fc5 with uncommitted changes. Run VECLIB_MAXIMUM_THREADS=1 data/text-data/mps-env/bin/python -m scripts.text.txt16 then -m scripts.text.score_txt16 with the same interpreter. Folds 0/2/3/4 had 9,333/8,453/8,999/9,620 training labels and 296/272/288/304 steps per arm and seed. The 84 fits took 11.85 seconds. The main pipeline took 23.35 seconds excluding existing Qwen caches, text-free replay and separate scoring. RWKV was frozen. Raw training review throughput —. All 27 targeted tests passed. Recomputed Instant losses for every arm and both aggregations differed by less than 1e-12.

Qwen serves only to compute pairwise similarity, as does the training mean. The extra inputs comprise 3 scales × 4 relational summaries plus matching global controls, totaling 24 scalars. None enter RWKV’s native hidden state. This prototype still requires a large offline model and individual history. Lightweight work is paused and scheduling stays unchanged.

<a id="txt17"></a>

## TXT17 · Raw cosine similarity and response covariance

[Original evidence](../../artifacts/text-pilot/txt17/)

### Prespecified protocol

Reuse [TXT16](covariance.md#txt16) with frozen untuned RWKV, raw Qwen3-Embedding-8B Q4_K_M unit vectors, text-free calibration, the first 800 KARL events per user and folds 0/2/3/4. Seal bucket 1 and exclude 38. Pool folds 2/3/4 for 139 users and 3,058 second-half cold-family repeat targets. Report fold 0 separately (55 users, 908 events). Train only on warm families from the other three folds. Readouts receive history summaries only, with no card text, vectors or text IDs. Research only.

Exclude the target family and use strictly earlier events. For first and repeat responses separately, compute time-weighted population covariance over 1 hour, 1 day and 30 days as the weighted mean product minus the product of weighted means. Code responses 0/1 and repeat errors as actual response minus pre-response Instant. Set covariance to zero for effective group weight below 1e-8 or a singleton. The four slots per scale hold first-response covariance, repeat-response covariance, an empty slot and repeat-error covariance. Multiply by 16 before TXT16 asinh to cancel the readout’s history divisor. Every arm also has the same four global statistics.

A (global), B (direct raw cosine weighting) and C (direct TXT16 centered cosine weighting) reuse TXT16 A/G/B exactly. D uses raw cosine covariance with responses, E with errors, F with both and G permutes F’s stems within each partition using seed+6100. H uses unnormalized raw-cosine covariation as in TXT16 F. I applies F’s covariance to centered vectors. J reuses TXT16 F. F/G/H need no training or user corpus mean. Only C/I/J use the frozen training mean. Require positive paired 95% lower bounds on Instant event accuracy and lower loss for both F−A and F−G. Report differences from C without inferring equivalence from intervals spanning zero. H−J and F−I isolate centering. Resample users 5,000 times after averaging seeds 2026–2028. Retain CPU fp32, batch 256, 8 epochs, AdamW 0.002, equal-weight dual-head BCE and final-step scoring. Keep the primary arm fixed regardless of results.

### Results

The primary sample had 654 failures. Instant event accuracy was A 83.268%, B 83.377%, C 83.933%, D 83.802%, E 83.464%, F 83.846%, G 83.213%, H 83.987%, I 83.900%, J 84.096%. F gained 0.578 points over A (95% CI −0.040 to +1.266) and 0.632 over G (−0.037 to +1.400). Neither passed. Gains over A in folds 2/3/4 were +0.471, +0.568, +0.740 and separately +0.661 in fold 0. Equal-user accuracy was A 81.451%, F 81.609%, with a decline in fold 2.

Instant event loss was A 0.369496, F 0.367013, G 0.369561. F−A was −0.002483 (−0.005228 to −0.000386) and F−G −0.002549 (−0.005353 to −0.000433). Equal-user loss was A 0.438750 and F 0.432988. Curve event loss was A 0.377935 and F 0.376020, with difference interval −0.004821 to +0.000494. Event accuracy fell 0.120 points and equal-user loss fell from 0.451695 to 0.448125. These results do not establish better long-term memory.

F gained 0.044 points and reduced loss by 0.000115 against response-only D. Both intervals spanned zero. F trailed C by 0.087 points (−0.527 to +0.364). With identical covariance definitions, F’s loss exceeded centered I by 0.001020 (+0.000100 to +0.001959). H−J accuracy differed by −0.109 points (−0.488 to +0.260). H pooled groups with signed responses while F split groups with 0/1 responses, so normalization alone cannot explain F−H. Exploratory comparisons lack multiplicity correction. Independently recheck D with permutation controls first. Defer deployment.

### Implementation and verification

[Training](#archived-source) (`txt17.py`) sums directly. Only control I computes the training-vector mean on demand. The [independent recurrence audit](#archived-source) (`audit_txt.py`) decays scalar and vector sums for first weights, first correct responses, repeat weights, repeat correct responses and repeat errors. Read before writing at tied timestamps and subtract self-contributions using cached family and stem coefficients. No deck scan or neighbor search is needed. Main fp64 state costs about 480 KiB per user plus vector cache and family coefficients. Across 3,966 targets in four folds, the maximum absolute discrepancy against direct double-precision sums was 2.56e−15. Adding 0.5 to every cosine changed results by at most 1.78e−15 and training’s single-precision dot products by at most 4.30e−7. Mixed-precision dot products initially raised runtime warnings in the audit. Switching to einsum passed with warnings treated as errors. Training stayed unchanged.

Base ce093612ecf1b232ace6c7c46cd8abb8630e9fc5 with uncommitted changes. [Source snapshot](../../artifacts/sources/experiment-sources/d51fccc486decdc79750cb21a7e918c561d9063373948f1a4177023095a4788c/source.zip). Training labels in folds 0/2/3/4 numbered 9,333, 8,453, 8,999 and 9,620. The 72 new fits took 20,880 steps and 5,242,320 cached target presentations. Optimization took 10.851 seconds at about 483,139 targets/s. Raw review replay throughput —. The script took 25.166 seconds including snapshot, loading, construction, calibration, fitting, prediction and per-fold writes, excluding interpreter startup, prior encoding and replay, separate scoring and audit. Run python -m scripts.text.txt17, python -m scripts.text.score_txt17 and python -m scripts.text.audit_txt txt17 in order. See [run log](../../artifacts/text-pilot/txt17/run.json), [both heads by fold](../../artifacts/text-pilot/txt17/metrics.json), [recurrence checks](../../artifacts/text-pilot/txt17/audit.json) and [scoring code](#archived-source) (`score_txt17.py`).

<a id="txt18"></a>

## TXT18 · Response covariance alone and learnable time scales

[Original evidence](../../artifacts/text-pilot/txt18/)

Retain the [TXT17](covariance.md#txt17) data, folds, statistics and training settings. Seeds 2031/2032/2033 and permutation offset 7100 repeat the experiment on the same development set. A is global, B uses response-only fixed decay, C permutes B, D learns decay and E permutes D. Each first/repeat slot starts at its original scale and linearly mixes its covariance with covariance at 1/8 or 8 times that scale. The absolute tanh parameter sets mixing strength, its sign selects direction and zero uses the right derivative. Learning rates are 0.02 for six parameters and 0.002 elsewhere. Freeze the backbone and global history scales. No corpus mean is used. For B versus A/C and D versus B/E require positive paired-user 95% lower bounds on primary Instant accuracy differences and lower event loss. Bucket 1 remains sealed.

### Results

KARL folds 2/3/4 contained 139 users, 3,058 cold-family repeat targets and 654 failures. Instant event accuracies for A/B/C/D/E were 83.213%, 83.791%, 83.301%, 83.639%, 83.268%. B−A was +0.578 points (95% CI −0.023 to +1.212) and B−C +0.491 (−0.103 to +1.108). B−A by fold 2/3/4 was +0.665, +0.534, +0.506 and separately +0.257 for fold 0 (55 users, 908 events). B−A and B−C reduced Instant event loss by 0.002490 and 0.002554 with difference intervals [−0.004979, −0.000433] and [−0.005053, −0.000480]. Equal-user accuracies for A/B/D were 80.896%, 81.508%, 81.452%. Fixed response associations reproduced probability gains but missed the accuracy criterion.

D−B Instant accuracy was −0.153 points (−0.368 to +0.032), declining in all three primary folds. Instant loss differed by −0.000175 (−0.000667 to +0.000304) and Curve loss by −0.000218 (−0.000701 to +0.000273). D−E accuracy was +0.371 points (−0.250 to +1.023). The evidence does not support adding these six parameters. Curve event losses for A/B/C/D/E were 0.377796, 0.375632, 0.378032, 0.375413, 0.378043 and Instant losses were 0.369410, 0.366920, 0.369473, 0.366744, 0.369479.

All nine primary fits shifted the first-response 30-day slot toward 240 days, with mean mixing weight +0.954 versus −0.222 under permutation. Mixing covariances across scales does not imply memory lasts 240 days. Next replace the longest slot with uniform history to test whether long-run within-group differences suffice. Keep production unchanged.

### Reproduction

Reuse TXT17 frozen raw Qwen unit vectors, the first 800 events per user, strictly earlier other-family history, warm-family training and text-free calibration. Use CPU fp32, batch 256, 8 AdamW epochs, equal-weight dual-head BCE and final-step predictions. Average seed metrics before 5,000 paired user draws. Training targets in folds 0/2/3/4 numbered 9,333, 8,453, 8,999 and 9,620. The 60 fits took 17,400 steps and 4,368,600 cached target presentations. Optimization took 10.138 seconds at 430,926 targets/s. Raw replay throughput —. The script took 25.710 seconds including snapshot, loading, features, calibration, training, prediction and writes, excluding startup, prior encoding and replay, separate scoring.

Base ce093612ecf1b232ace6c7c46cd8abb8630e9fc5 with uncommitted changes. [Source snapshot](../../artifacts/sources/experiment-sources/5b224b9293538b6d5b580494eee942fd38cd7ef010bda308a72ccb7ab1e8180d/source.zip). Run python -m scripts.text.txt18 then python -m scripts.text.score_txt18. See [training](#archived-source) (`txt18.py`), [scoring](#archived-source) (`score_txt18.py`), [run log and coefficients](../../artifacts/text-pilot/txt18/run.json) and [metrics by fold](../../artifacts/text-pilot/txt18/metrics.json).

<a id="txt19"></a>

## TXT19 · Uniform weighting, short-term history and dual states

[Original evidence](../../artifacts/text-pilot/txt19/)

Retain [TXT18](covariance.md#txt18) data, frozen backbone, raw Qwen cosine, text-free global history, calibration, training, permutations and statistics. Use the first 800 KARL events per user and strictly earlier history from other families. Separate first and repeat responses. Change only semantic covariance time weights. A is global. B uses 1 hour/1 day/30 days. C uses only uniform slot three. D uses only the 1-hour first slot. E combines the 1-hour first and uniform third slots. F replaces only B’s 30-day slot with uniform weighting. G/H/I/J permute C/D/E/F. K moves the single uniform slot to position one to check initialization effects against D. Uniform weighting gives each eligible observed response equal weight.

Pool folds 2/3/4, separate fold 0 and seal bucket 1. C−A and C−G test uniform weighting, E−C and E−D test incremental effects, and F−B tests replacing the longest slot. Require a positive paired-user bootstrap 95% lower bound for Instant event accuracy gains and reduced loss. Other comparisons aid interpretation. Intervals crossing zero cannot establish equivalence.

### Results

The primary sample had 139 users, 3,058 events and 654 failures. A/B/C/D/E/F Instant event accuracies were 83.213%, 83.791%, 83.573%, 83.442%, 83.584%, 83.748% and losses 0.369410, 0.366920, 0.367773, 0.368837, 0.367362, 0.366807. Curve event losses were 0.377796, 0.375632, 0.375925, 0.377232, 0.375797, 0.375504. Both baselines matched every TXT18 prediction across four folds.

C−A accuracy was +0.360 points (95% CI −0.026 to +0.795), C−G +0.305 (−0.074 to +0.718). C−A for folds 2/3/4 was +0.360, +0.334, +0.389 and separately +0.294 for fold 0 (55 users, 908 events). Instant loss differences for C−A and C−G were −0.001637 [−0.003282, −0.000217] and −0.001650 [−0.003313, −0.000221]. Curve C−A was −0.001871 [−0.003713, −0.000286]. Instant equal-user accuracy was A 80.896%, C 81.357%. C retained about 62% of B’s accuracy gain over A based on point estimates alone.

E−C accuracy was +0.011 points (−0.315 to +0.327), E−D +0.142 (−0.198 to +0.529). Adding the uniform slot (E−D) changed loss by −0.001475 [−0.003090, −0.000070] and adding the hourly slot (E−C) by −0.000411 [−0.001455, +0.000443]. Moving the uniform slot left K and C tied on accuracy. F−B accuracy was −0.044 points (−0.170 to +0.076) and loss difference −0.000113 [−0.000446, +0.000208]. No primary comparison passed the accuracy criterion. Keep B as reference.

A post hoc [history-span check](../../artifacts/text-pilot/txt19/span.json) found a median of 7.51 days since the earliest eligible other-family event. Only 882 targets exceeded 30 days and 36 exceeded 240 days. Uniform history includes recent events, so this cannot isolate the value of months-old records. Next mask the most recent 24 hours or 7 days on identical targets with sufficient history and pair with equally masked permutations.

### Reproduction and timing

Base ce093612ecf1b232ace6c7c46cd8abb8630e9fc5 with uncommitted changes. [Training snapshot](../../artifacts/sources/experiment-sources/1c00eb9fcd20ce5cef2b2881d160a8b4e1118ca63e84a05756b166f9e76ce7c0/source.zip). Warm-family training targets for folds 0/2/3/4 numbered 9,333, 8,453, 8,999 and 9,620. Cold-family testing was user-disjoint. Seeds 2031–2033, permutation offset 7100, CPU fp32, batch 256, AdamW 0.002, 8 epochs of equal-weight dual-head BCE and final-step scoring. Average seed metrics before 5,000 paired user draws. The 132 fits took 38,280 steps and 9,610,920 cached target presentations. Optimization took 18.073 seconds at 531,774 targets/s. Raw replay throughput —. The script took 28.370 seconds including snapshot, loading, features, calibration, training, prediction and writes, excluding startup, prior encoding and replay, separate scoring and span checks.

Run python -m scripts.text.txt19, python -m scripts.text.score_txt19 and python -m scripts.text.audit_txt txt19 in order. See [training](#archived-source) (`txt19.py`), [scoring](#archived-source) (`score_txt19.py`), [span audit](#archived-source) (`audit_txt.py`), [run log](../../artifacts/text-pilot/txt19/run.json) and [both heads by fold](../../artifacts/text-pilot/txt19/metrics.json).

<a id="txt20"></a>

## TXT20 · Masking recent semantic history

[Original evidence](../../artifacts/text-pilot/txt20/)

Retain [TXT19](covariance.md#txt19) folds, training, permutations and statistics. A has no semantics. B/C/D/E use only other-family responses strictly older than 0 seconds, 1 hour, 24 hours and 7 days respectively, using TXT19 C’s uniform third-slot covariance. F/G/H/I are matching stem permutations. Truncate only semantic slots during training and scoring. Global history, calibration and frozen RWKV update normally. Empty semantic slots are zero.

Fix common targets in folds 2/3/4 with at least two other-family first or repeat records in one group older than 7 days. Do not filter by answer or similarity. Also report window-specific eligible sets, all targets, individual folds and separate fold 0. Test E−A and E−I first, then corresponding C and D contrasts. Require positive paired-user bootstrap 95% lower bounds for Instant event accuracy gains and lower loss. Pair with B to measure removal of recent information. Intervals spanning zero establish neither absence of effect nor equivalence. Seal bucket 1.

### Results

The primary sample had 55 users, 1,606 events and 379 failures, covering 52.5% of 3,058 development events. A/B/C/D/E Instant accuracies were 83.479%, 84.060%, 83.998%, 83.790%, 83.811%, event losses 0.366283, 0.365731, 0.365944, 0.366106, 0.365988 and Curve event losses 0.370829, 0.370076, 0.370358, 0.370498, 0.370379. Global, full uniform and full permutation controls matched every TXT19 A/C/G prediction in four folds.

E−A accuracy was +0.332 points (95% CI +0.103 to +0.593) and E−I +0.270 (+0.102 to +0.448), passing the primary criterion. Instant loss differences of −0.000295 [−0.000722, +0.000119] and −0.000281 [−0.000700, +0.000121] did not confirm probability gains. Equal-user accuracy was A 82.488%, E 82.885%. Filtering on column four of eligible in each fold’s prediction array and comparing E against A at threshold 0.5 gave 2/7/10 corrections and 2/0/1 new errors across the three seeds. Only 10 users and 19 unique events ever changed. Intervals capture user sampling variation conditional on fixed fits.

E−A accuracy by fold 2/3/4 was +0.314, +0.265, +0.412 points. Loss rose in fold 4. Separate fold 0 (17 users, 288 events) gained +0.347 points with loss up 0.000875. Across all 139 users E−A accuracy was +0.174 points and loss −0.000128. These observations establish neither causality nor memory duration.

On common targets C−A and C−G were +0.519, +0.477 points and D−A and D−H +0.311, +0.291. C/D/E versus B gave −0.062, −0.270, −0.249 points, all intervals spanning zero. On eligible windows C−A was +0.162 points for 107 users and 2,875 events, D−A +0.169 for 87 users and 2,569 events. Both intervals included zero. Secondary comparisons lacked multiplicity adjustment. Next check threshold sensitivity and concentration by user across more seeds. Leave production architecture unchanged.

### Reproduction and timing

Base ce093612ecf1b232ace6c7c46cd8abb8630e9fc5 with uncommitted changes. [Training snapshot](../../artifacts/sources/experiment-sources/71ff752711f2c7184f665ad1cefdca5d6ec5b4685b54cfaf96b10fbe9dde92e2/source.zip). Use the first 800 KARL events per user and frozen raw Qwen cosine. Warm-family training targets for folds 0/2/3/4 numbered 9,333, 8,453, 8,999 and 9,620. Cold-family testing was user-disjoint. Seeds 2031–2033, permutation offset 7100. Use CPU fp32, batch 256, 8 epochs of AdamW 0.002, equal-weight dual-head BCE and final-step predictions. Average seed metrics before paired user resampling with 5,000 draws. The 108 fits took 31,320 steps and 7,863,480 cached target presentations. Optimization took 16.636 seconds at 472,668 targets/s. Raw replay throughput —. The script took 28.583 seconds including snapshot, loading, features, calibration, training, prediction and writes, excluding startup, prior encoding and replay, separate scoring. Run python -m scripts.text.txt20 then python -m scripts.text.score_txt20. See [training](#archived-source) (`txt20.py`), [scoring](#archived-source) (`score_txt20.py`), [run log](../../artifacts/text-pilot/txt20/run.json) and [both heads by fold](../../artifacts/text-pilot/txt20/metrics.json).

<a id="txt21"></a>

## TXT21 · Stability of history older than 7 days

[Original evidence](../../artifacts/text-pilot/txt21/)

Freeze [TXT20](covariance.md#txt20) A without semantics, B with full uniform history, E with history older than 7 days and I with history older than 7 days permuted. Use fresh seeds 2041–2052 plus 2031 for exact reproduction only. Primary folds 2/3/4 still cover 55 users and 1,606 events. Separate fold 0 and seal bucket 1. At threshold 0.50 require positive paired-user 95% lower bounds on Instant event accuracy gains and lower loss for E versus both A and I. Users and training data are unchanged, precluding external validation.

Also report accuracy differences at 0.40, 0.45, 0.475, 0.525, 0.55, 0.60 without selecting a winner. Count wins/ties/losses per seed and positive/zero/negative net corrections per user across seeds. Remove the top one and three users by net corrections and report remaining event differences. Include equal-user metrics, loss and full-history controls.

### Results

Primary Instant accuracy differences were E−A +0.026 points (95% CI −0.119 to +0.177) and E−I +0.031 (−0.110 to +0.175). Loss differences were −0.000265 [−0.000731, +0.000173] and −0.000262 [−0.000714, +0.000169]. TXT20 accuracy gains did not replicate. A/B/E/I accuracy was 83.785%, 84.096%, 83.811%, 83.780%, Instant loss 0.366590, 0.366245, 0.366325, 0.366588 and Curve loss 0.371152, 0.371178, 0.370855, 0.371212. E matched TXT20 after rounding while A rose from 83.479% to 83.785%.

Over 12 new seeds E−A had 6 wins, 1 tie and 5 losses. E−I had 5 wins, 2 ties and 5 losses. Against A, 41 targets changed at least once. Of 55 users, 6 improved, 44 tied and 5 worsened on net. Equal-user accuracy changed +0.119 points, but removing the top one and three contributors gave event differences of −0.011, −0.059 points. At thresholds 0.40, 0.45, 0.475, 0.50, 0.525, 0.55, 0.60, E−A gave +0.042, +0.223, +0.078, +0.026, +0.156, −0.088, −0.067 points. This sensitivity check did not select a threshold.

E−A for folds 2/3/4 was +0.112, −0.110, 0.000 points. Separate fold 0 (17 users, 288 events) gave +0.637 points with Instant loss up 0.001233. Primary full-history B−A was +0.311 points [−0.035, +0.735] with 9 wins, 1 tie and 2 losses. Across all 139 users and 3,058 events E−A tied on accuracy, B−A gave +0.191 points [−0.162, +0.609] and B−A event loss −0.001408 [−0.003102, −0.000018]. The equal-user loss interval spanned zero. B lacked its own permutation control this round. Keep full history as a research reference and pause extensions based on an independent signal older than 7 days. Next test probability gains from multiscale response covariance against matched permutations.

### Reproduction

Base ce093612ecf1b232ace6c7c46cd8abb8630e9fc5 with uncommitted changes. [Training snapshot](../../artifacts/sources/experiment-sources/2e267bcaf5d1f431b6dfcc2ab107a7e4e17c60a0687a457a09aca10b4bb1dad0/source.zip). Use the first 800 KARL events per user and strictly earlier history from other families. Freeze Qwen and RWKV. Warm-family training targets for folds 0/2/3/4 numbered 9,333, 8,453, 8,999 and 9,620. Cold-family testing was user-disjoint. The primary sample had 379 failures. Permutation offset 7100. Use CPU fp32, batch 256, 8 epochs of AdamW 0.002, equal-weight dual-head BCE and final-step predictions. Average seed metrics before paired user resampling with 5,000 draws. Seed 2031 reproduced every prediction across four folds and four arms. Including checks, the 208 fits took 60,320 steps and 15,144,480 cached target presentations. Optimization took 27.615 seconds at 548,420 targets/s. Raw replay throughput —. The script took 52.101 seconds including snapshot, loading, features, calibration, training, prediction and writes, excluding startup, prior encoding and replay, separate scoring. Run python -m scripts.text.txt21 then python -m scripts.text.score_txt21. See [training](#archived-source) (`txt21.py`), [scoring](#archived-source) (`score_txt21.py`), [run log](../../artifacts/text-pilot/txt21/run.json) and [both heads by fold](../../artifacts/text-pilot/txt21/metrics.json).

<a id="txt22"></a>

## TXT22 · Retesting multiscale response covariance

[Original evidence](../../artifacts/text-pilot/txt22/)

Retain [TXT21](covariance.md#txt21) training, folds, paired-user statistics and twelve seeds 2041–2052, reserving 2031 for reproduction. Pool folds 2/3/4 (139 users, 3,058 events), report fold 0 separately and keep bucket 1 sealed. A excludes semantics. B uses raw cosine and response covariance at 1 hour, 1 day and 30 days. C uses uniform full history. P and G permute B and C with identical stem permutations per seed. Separate first and repeat events and retain global history. Freeze Qwen and RWKV.

Prespecify B−A and B−P for multiscale semantic gains, B−C for additional scales and C−A and C−G as references. Test separately whether the paired-user 95% lower bound on Instant event accuracy differences exceeds zero and whether the event loss upper bound falls below zero. Fix threshold 0.5 and include TXT21 threshold sensitivity and seed/user distributions. Development retest only.

### Results

The primary sample had 654 failures. A/B/C/P/G Instant event accuracies were 83.369%, 83.579%, 83.560%, 83.336%, 83.347%, event losses 0.369570, 0.367541, 0.368162, 0.369584, 0.369574 and Curve event losses 0.377790, 0.376144, 0.376155, 0.377820, 0.377798. Accuracy differences were B−A +0.210 points (95% CI −0.307 to +0.795), B−P +0.243 (−0.271 to +0.836) and B−C +0.019 (−0.209 to +0.243). B−C loss differences were Instant −0.000621 [−0.001822, +0.000432] and Curve −0.000012 [−0.001183, +0.001095]. Multiple scales showed no consistent added benefit.

B’s accuracy wins/ties/losses against A/P/C across seeds were 10/2/0, 11/1/0 and 6/1/5. B−A net corrections by user gave 19 wins, 96 ties and 24 losses, leaving −0.156 points after removing the top three contributors. Equal-user accuracies for A/B/C were 81.092%, 81.156%, 81.337%. B−A at thresholds 0.40, 0.45, 0.475, 0.50, 0.525, 0.55, 0.60 was +0.436, +0.777, +0.469, +0.210, +0.474, +0.376, −0.199 points. Fold 2/3/4 differences were +0.104, +0.209, +0.360 and separate fold 0 (55 users, 908 events) gave +0.395. Results did not influence threshold selection.

In the prespecified 5,000 paired user draws, B−A and B−P Instant event loss differences were −0.002029, −0.002044 with 95% upper bounds −0.000004 and −0.000035. With bounds so close to zero, a post hoc check sampled user indices directly 100,000 times from the same bootstrap distribution. Intervals [−0.004488, +0.000068] and [−0.004485, +0.000044] show sensitivity to resampling error. C−A and C−G differences were −0.001408, −0.001413 with 100,000-draw intervals [−0.003094, −0.000029] and [−0.003089, −0.000038], both just below zero. All equal-user loss intervals spanned zero. Comparisons lacked multiplicity adjustment. Separate baseline intervals cannot rank two arms by whether each crosses zero. Keep uniform weighting as a simple research reference without adding production state.

### Reproduction

Base ce093612ecf1b232ace6c7c46cd8abb8630e9fc5 with uncommitted changes. [Training snapshot](../../artifacts/sources/experiment-sources/2e569a74c727d70996ca18a5b81d9fbdb42ed2dfa771707b5e21ac5affb74e34/source.zip). Use the first 800 KARL events per user and strictly earlier history from other families. Warm-family training targets for folds 0/2/3/4 numbered 9,333, 8,453, 8,999 and 9,620. Cold-family testing was user-disjoint. Permutation offset 7100. Use CPU fp32, batch 256, 8 epochs of AdamW 0.002, equal-weight dual-head BCE and final-step predictions. Average seed metrics before paired user resampling. Maximum discrepancy against matching TXT18/19/21 predictions was zero. Including verification, the 260 fits took 75,400 steps and 18,930,600 cached target presentations. Optimization took 39.969 seconds at 473,635 targets/s. Raw replay throughput —. The script took 65.967 seconds including snapshot, loading, features, calibration, training, prediction and writes, excluding startup, prior encoding and replay, separate scoring and verification. Initial scoring referenced a removed filter variable. After correction all original predictions were rescored. Scoring and audit sources accompany their respective results.

Run python -m scripts.text.txt22, python -m scripts.text.score_txt22, python -m scripts.text.audit_txt txt22. See [Training](#archived-source) (`txt22.py`), [Scoring](#archived-source) (`score_txt22.py`), [verification](#archived-source) (`audit_txt.py`), [Run log](../../artifacts/text-pilot/txt22/run.json), [Both heads by fold](../../artifacts/text-pilot/txt22/metrics.json), and [resampling checks](../../artifacts/text-pilot/txt22/audit.json).

<a id="txt23"></a>

## TXT23 · Nonlinear cosine transforms and response covariance

[Original evidence](../../artifacts/text-pilot/txt23/)

Fix [TXT22](covariance.md#txt22) uniform slot three, data, training and statistics. A excludes semantics. L uses raw cosine s, S uses s², Q uses s⁴ and E uses exp(8(s−1)). The l/s/q/e arms use the same stem permutations. Even powers retain negative cosine magnitude, so record the negative fraction among real training pairs. Transform each cosine before computing response covariance. Align first and repeat slots separately to linear scale by ratios of real training covariance RMS within each fold. Freeze these factors for testing and permutations. No user corpus mean is needed. With the prespecified exponential coefficient, every 0.1 drop in cosine multiplies weight by about 0.45.

Use twelve seeds 2041–2052 and 2031 for reproduction only. Pool folds 2/3/4, separate fold 0 and seal bucket 1. Compare S/Q/E against L and their own permutations on Instant event accuracy and loss, reporting paired-user 95% intervals and Bonferroni 98.33% intervals for the three nonlinear contrasts with L. Replace linear weighting only with a positive adjusted accuracy lower bound, lower loss and a win against the matched permutation. Fix threshold 0.5. Freeze Qwen and RWKV. Prediction research only, with no deployment change.

### Results

The primary sample had 139 users, 3,058 events and 654 failures. A/L/S/Q/E Instant event accuracies were 83.369%, 83.560%, 83.521%, 83.352%, 83.303%, event losses 0.369570, 0.368162, 0.368390, 0.369087, 0.369322, Curve event losses 0.377790, 0.376155, 0.376316, 0.376912, 0.377179 and equal-user Instant accuracies 81.092%, 81.337%, 81.202%, 81.143%, 81.112%. No real training history pair had negative cosine in any of the four folds.

Against linear weighting, squared, fourth-power and exponential transforms changed Instant accuracy by −0.038, −0.207, −0.256 points with 98.33% paired intervals [−0.157, +0.053], [−0.604, +0.100], [−0.693, +0.084]. Across 12 seeds the win/tie/loss counts were 2/2/8, 2/0/10 and 2/1/9. All three increased Instant loss in folds 2/3/4 and separate fold 0, with primary differences +0.000228, +0.000925, +0.001160. Unadjusted 95% loss intervals for fourth-power and exponential weighting exceeded zero, but all three adjusted intervals spanned zero. No replacement qualified.

L/S/Q/E gained +0.213, +0.174, +0.003, −0.055 accuracy points against their permutations, all 95% intervals spanning zero. Loss differences were −0.001413, −0.001185, −0.000490, −0.000257. Only linear weighting had a 95% interval below zero [−0.003093, −0.000045]. Against A, linear accuracy changed +0.191 points [−0.158, +0.612] and loss −0.001408 [−0.003098, −0.000037]. TXT22 data and seeds were reused, precluding independent validation. Keep linear weighting. Next use piecewise ablation to investigate moderate similarity, since transform comparisons alone cannot localize the useful range.

### Reproduction and verification

Base ce093612ecf1b232ace6c7c46cd8abb8630e9fc5 with uncommitted changes. [Rerun snapshot](../../artifacts/sources/experiment-sources/26b667da6ada468b36e1cfa74dcbb278fbc80b6acca2cbf3b5638e6ae88987f9/source.zip). Use the first 800 KARL events per user and strictly earlier history from other families. Test cold families on disjoint users. Warm-family training targets in folds 0/2/3/4 numbered 9,333, 8,453, 8,999 and 9,620. Permutation offset 7100. Use CPU fp32, batch 256, 8 epochs of AdamW 0.002, equal-weight dual-head BCE and final-step predictions. Average seed metrics before paired user resampling. Use 100,000 draws for primary event differences and 5,000 for individual folds and equal-user metrics. Reuse nonsemantic A from [TXT22](../../artifacts/text-pilot/txt22/run.json). L/l matched every corresponding prediction.

[Initial](../../artifacts/text-pilot/txt23/first/run.json) matrix multiplication raised floating-point warnings. Rerunning with einsum and runtime warnings treated as errors produced finite predictions with maximum absolute difference 0. Rerun only, including checks. The 416 fits took 120,640 steps and 30,288,960 cached target presentations. Optimization took 50.833 seconds at 595,849 targets/s. Raw replay throughput —. The script took 64.775 seconds including snapshot, loading, features, calibration, training, prediction and writes, excluding startup, prior encoding and replay, separate scoring and verification. Run python -m scripts.text.txt23 then python -m scripts.text.score_txt23. For python -m scripts.text.audit_txt txt23 also retain initial predictions under first. See [training](#archived-source) (`txt23.py`), [scoring](#archived-source) (`score_txt23.py`), [item checks](#archived-source) (`audit_txt.py`), [run log](../../artifacts/text-pilot/txt23/run.json), [both heads by fold](../../artifacts/text-pilot/txt23/metrics.json) and [between-run errors](../../artifacts/text-pilot/txt23/audit.json).

<a id="txt24"></a>

## TXT24 · Similarity compression and piecewise ablation

[Original evidence](../../artifacts/text-pilot/txt24/)

Retain [TXT23](covariance.md#txt23) frozen raw Qwen cosine, uniform response covariance, training-fold RMS alignment per slot, readout, folds, seeds and permutations. A excludes semantics. L is linear, R signed square root and D signed log(1+10|s|). Estimate median a and 90th percentile b per fold from all valid cosine pairs between real training targets and strictly earlier other-family events. Freeze both for testing and permutations. W/M/H flatten differences within the bottom 50%, middle 40% and top 10% via max(s,a), s−clip(s−a,0,b−a) and min(s,b). Transforms remain continuous and all records contribute to covariance. Lowercase denotes matched same-seed permutations. Band widths and coverage differ, so ablations cannot identify independent contribution shares.

Pool folds 2/3/4, report fold 0 separately and seal bucket 1. Compare R/D/W/M/H with L using 100,000 paired user draws and five Bonferroni 99% intervals. Replacement requires a positive Instant accuracy lower bound, lower loss and a win against the arm’s own permutation. Include loss differences, folds, seeds and matched permutations. Fix classification threshold 0.5.

### Results

Folds 2/3/4 had 139 users, 3,058 events and 654 failures. A/L/R/D/W/M/H Instant event accuracies were 83.369%, 83.560%, 83.554%, 83.543%, 83.418%, 83.483%, 83.562%, event losses 0.369570, 0.368162, 0.368122, 0.368118, 0.368890, 0.368572, 0.368045 and Curve event losses 0.377790, 0.376155, 0.376141, 0.376149, 0.376709, 0.376582, 0.376121. No replacement qualified.

Against L, R and D changed Instant accuracy by −0.005, −0.016 points with 99% intervals [−0.059, +0.044] and [−0.087, +0.055]. W, M and H gave −0.142, −0.076, +0.003 points with 99% intervals [−0.533, +0.154], [−0.238, +0.070] and [−0.108, +0.111]. W and M each trailed L on 9 seeds. H had 7 wins, 1 tie and 4 losses with only 1 additional correct prediction across seeds. Its equal-user accuracy was 0.115 points below L. All five adjusted loss intervals spanned zero.

W flattened the low band and lost 0.021, 0.100, 0.360, 0.229 accuracy points across folds 2/3/4 and separate fold 0 (55 users, 908 events), increasing Instant loss by 0.000383, 0.001277, 0.000573, 0.001322. H reduced primary loss only in fold 3. L/R/D/W/M/H versus their permutations gained +0.213, +0.210, +0.199, +0.063, +0.123, +0.210 accuracy points with all 95% intervals spanning zero. Loss differences were −0.001413, −0.001453, −0.001457, −0.000686, −0.001005, −0.001527.

Training medians ranged from 0.344 to 0.355 and 90th percentiles from 0.460 to 0.484. Test pairs exceeding their fold’s upper threshold accounted for 6.9%, 4.9%, 26.8% in folds 2/3/4. Preserving differences at low similarity deserves further study. Flattening the high band still distinguishes its members from other records, leaving the value of highly similar cards unresolved. Band width, coverage and training-fold scaling also matter. Retain linear weighting without new deployment dependencies. Next compare bands using one readout and controlled coverage.

### Reproduction

Base ce093612ecf1b232ace6c7c46cd8abb8630e9fc5 with uncommitted changes. [Training snapshot](../../artifacts/sources/experiment-sources/f2ff39fbccbee16f6f4a835326cf695dd4ce36b987a0512c0f97b5dcd9a62420/source.zip). Use the first 800 KARL events per user and strictly earlier history from other families. Test cold families on disjoint users and freeze Qwen and RWKV. Warm-family training targets for folds 0/2/3/4 numbered 9,333, 8,453, 8,999 and 9,620. Seeds 2041–2052, check seed 2031, permutation offset 7100. Use CPU fp32, batch 256, 8 epochs of AdamW 0.002, equal-weight dual-head BCE and final-step predictions. Average seed metrics before paired user resampling. Use 100,000 draws for primary event differences and 5,000 for individual folds and equal-user metrics. Reuse A from [TXT22](../../artifacts/text-pilot/txt22/run.json). A/L/l matched all TXT23 predictions.

Including checks, the 624 fits took 180,960 steps and 45,433,440 cached target presentations. Optimization took 79.444 seconds at 571,892 targets/s. Raw replay throughput —. The training script took 97.424 seconds including snapshot, loading, quantiles, features, calibration, training, prediction and writes, excluding startup, prior encoding and replay, separate scoring and audit. Run python -m scripts.text.txt24, python -m scripts.text.score_txt24 and python -m scripts.text.audit_txt txt24. See [training](#archived-source) (`txt24.py`), [scoring](#archived-source) (`score_txt24.py`), [audit](#archived-source) (`audit_txt.py`), [run log](../../artifacts/text-pilot/txt24/run.json), [both heads by fold](../../artifacts/text-pilot/txt24/metrics.json) and [test band coverage](../../artifacts/text-pilot/txt24/audit.json).

<a id="txt25"></a>

## TXT25 · Which historical signals should similarity weight?

[Original evidence](../../artifacts/text-pilot/txt25/)

Retain [TXT24](covariance.md#txt24) data, frozen backbone, uniform linear raw cosine and separate first/repeat slots. Use strictly earlier history outside the target family. KARL offers only binary response data, precluding tests with actual four-level ratings. A is global, Y historical correctness, G expected pre-response four-level rating, D pre-response Instant failure probability, S frozen post-response Curve recall at 86400 seconds, H a learned linear projection of the 64-dimensional post-response prehead output and J response plus learned hidden-state residual. G/D/S are proxies because the model lacks separate difficulty and stability scalars. Lowercase arms are matched permutations. Only covariance reaches the readout, excluding card vectors, absolute hidden states and text.

Pool folds 2/3/4 (139 users, 3,058 events), report fold 0 separately and keep bucket 1 sealed. Use twelve seeds 2041–2052 and check seed 2031. Compare G/D/S/H/J against Y on Instant accuracy via 100,000 user draws and five Bonferroni 99% intervals. Require a positive lower bound, lower event loss and a win against the corresponding permutation. Threshold 0.5. Align individual scalars to Y by training-fold RMS per slot and H/J by channel RMS of training-fold hidden-state covariance. Each slot has a bias-free 64→1 linear projection with default random initialization for H and zeros for J. Train branches jointly with the readout and freeze the backbone.

### Results

The primary sample had 654 failures. A/Y/G/D/S/H/J Instant event accuracies were 83.369%, 83.560%, 83.366%, 83.352%, 83.516%, 83.837%, 83.821%, event losses 0.369570, 0.368162, 0.369505, 0.369486, 0.368344, 0.367302, 0.367308 and Curve event losses 0.377790, 0.376155, 0.377609, 0.377616, 0.376340, 0.375407, 0.375431. G and D showed no useful gains. S approached Y without surpassing it.

H−Y accuracy was +0.278 points (99% CI −0.248 to +0.855), Instant loss difference −0.000860 [−0.003679, +0.001934]. J−Y gave +0.262 points [−0.255, +0.833], loss difference −0.000853 [−0.003670, +0.001899]. Both beat Y and their own permutations on all 12 seeds, which share users. H’s accuracy differences from global and matched permutation controls were +0.469, +0.510 points with paired-user 95% intervals [−0.176, +1.201] and [−0.134, +1.247]. None of the five comparisons qualified for replacement.

H−Y accuracy in folds 2/3/4 was +0.021, +0.735, +0.107 points and loss −0.000470, −0.001545, −0.000610. Separate fold 0 (55 users, 908 events) gave +0.670 points and −0.001492. Accuracy differences were positive at all seven thresholds 0.40, 0.45, 0.475, 0.50, 0.525, 0.55, 0.60. Net corrections improved for 27 users, tied for 87 and worsened for 25. Removing the top three contributors left only +0.023 points. Equal-user accuracy was Y 81.337%, H 81.292% and equal-user loss H−Y −0.001248. Hidden state combines past ratings, cards and shared context. To isolate sources next compare fixed random projections and projections stripped of linear correctness effects. Leave production unchanged.

### Reproduction and verification

Use the first 800 KARL events per user. Warm-family training targets for folds 0/2/3/4 numbered 9,333, 8,453, 8,999 and 9,620. Cold-family testing was user-disjoint. Replay the frozen text-free backbone with 8 users per batch and 32-step chunks. Warm/cold streams had 32,560 and 47,678 presentations including overlapping histories. Maximum repeat Instant difference from TXT12 cache was 0. Perturbing the final rating in one 16-step prefix per fold left earlier outputs, current expected rating and failure probability unchanged while changing every response state. After native probability safeguards the next-day curve proxy differed from a direct requery by at most 1.20e−7. G averages predicted ratings 1–4 under their distribution. S is the native power-law mixture’s one-day probability, distinct from stability duration.

Projection commutes with covariance. For first and repeat events separately, compute cosine covariance with 64 response channels and project each group to a scalar. H initializes 64 weights per group at standard deviation 1/8, J at zero, adding 128 parameters. Retain the original third slot and global history. Only direct associations exclude the target family, so historical hidden states can carry earlier shared context. A reuses [TXT22](../../artifacts/text-pilot/txt22/run.json). Y and y differ from its C/G predictions by at most 1.20e−7. Permutation offset 7100. Use CPU fp32, batch 256, 8 epochs of AdamW 0.002, equal-weight dual-head BCE and final-step predictions. Average seed metrics before paired user resampling. Use 100,000 draws for primary event differences and 5,000 for individual folds and equal-user metrics.

Replay and training started from ce093612ecf1b232ace6c7c46cd8abb8630e9fc5 with uncommitted changes. [Replay snapshot](../../artifacts/sources/experiment-sources/b10be84befe53fe597950755489948635ad1122441d864be5d1647c482b7db09/source.zip) and [training snapshot](../../artifacts/sources/experiment-sources/a0b8842283d3d03c56355694569ef9e3ee898aa95177bb86fbea18899ba67d66/source.zip). Replay took 54.951 seconds. Including checks, the 624 fits took 180,960 steps and 45,433,440 cached target presentations. Optimization took 99.928 seconds at 454,660 targets/s. Raw replay throughput —. The script took 110.684 seconds including snapshot, loading, features, calibration, training, prediction and writes, excluding startup, prior encoding and replay, separate scoring and audit.

Run python -m scripts.text.replay_txt25, python -m scripts.text.txt25, python -m scripts.text.score_txt25, python -m scripts.text.audit_txt txt25. See [replay](#archived-source) (`replay_txt25.py`), [Training](#archived-source) (`txt25.py`), [Scoring](#archived-source) (`score_txt25.py`), [perturbation checks](#archived-source) (`audit_txt.py`), [replay log](../../artifacts/text-pilot/txt25/replay.json), [Run log](../../artifacts/text-pilot/txt25/run.json), [Results by fold](../../artifacts/text-pilot/txt25/metrics.json), and [verification output](../../artifacts/text-pilot/txt25/audit.json).

<a id="txt26"></a>

## TXT26 · Pre- and post-response representations and linear projections

[Original evidence](../../artifacts/text-pilot/txt26/)

Fix [TXT25](covariance.md#txt25) folds, seeds, uniform linear cosine covariance and dual-slot readout. A is global, Y response, H learned post-response representation, F frozen projection with identical initialization, P learned pre-response representation, D learned post-minus-pre representation and R learned post-response representation after removing the linear response component. J tests complementarity by adding a zero-initialized R projection to Y. Each arm has a lowercase matched permutation. Pre/post representations are normalized prehead query and answer outputs with identical input history. Their difference does not measure the full recurrent state matrix update.

R estimates the 64-dimensional correct-minus-incorrect mean difference β separately for first and repeat events, counting each training-stream event once. Subtract β×historical response from the historical value. Within-group intercepts cancel in covariance. Compute covariance first, subtract linearly and align channel RMS per slot to Y on real training-fold covariance. Freeze factors for testing and permutations. F and H share initialization and training order. F freezes only the projection and trains the readout normally.

Pool folds 2/3/4 (139 users, 3,058 events), report fold 0 separately and keep bucket 1 sealed. Use twelve seeds 2041–2052 and 2031 for reproduction only. Fix threshold 0.5. Compare H−F, D−H, P−H, R−H and J−Y with 100,000 paired user draws and five adjusted 99% intervals. Require a positive lower bound, lower Instant loss and a win over the matched permutation. Secondary comparisons include R against permutation. Users and seeds are reused, precluding external validation.

### Results

The primary sample had 654 failures. A/Y/H/F/P/D/R/J Instant event accuracies were 83.369%, 83.560%, 83.837%, 83.352%, 83.170%, 83.840%, 83.519%, 83.510%, event losses 0.369570, 0.368162, 0.367302, 0.369231, 0.369963, 0.367173, 0.369888, 0.369445 and Curve event losses 0.377790, 0.376155, 0.375407, 0.377252, 0.378039, 0.375365, 0.378250, 0.377579. Adjusted accuracy and loss intervals for all five primary comparisons spanned zero.

H−F accuracy was +0.485 points (99% CI −0.269 to +1.365), loss difference −0.001929. H won on all 12 seeds. Fold 2/3/4 differences were +0.069, +0.969, +0.506 points and separate fold 0 (55 users, 908 events) gave +0.835. F tied its permutation on accuracy. P−H was −0.668 points [−1.662, +0.089] with loss up 0.002662 and declines on all 12 seeds. H and D beat their permutations by +0.510, +0.485 points, each with 12 wins.

D−H gave just +0.003 points [−0.139, +0.150], loss difference −0.000129 [−0.000770, +0.000517]. Across seeds, 7 wins, 2 ties and 3 losses yielded 1 additional correct prediction. Users had 20 wins, 99 ties and 20 losses. Equal-user accuracy was D 81.164%, H 81.292%, Y 81.337%. Folds 2/3/4 gave −0.014, −0.050, +0.088 points and fold 0 gave +0.073. Evidence does not justify caching query representations.

R−H gave −0.319 points [−1.148, +0.446] with loss up 0.002586 and declines on all 12 seeds. J−Y gave −0.049 points [−0.582, +0.392] with loss up 0.001284. Prioritize rechecking learned projections retaining response components. Residualization removes only first/repeat linear mean differences in the training stream. Other answer information can remain. J fixes Y’s initial combination coefficient and differs from H in training scale, initialization and parameterization, so binary answers may still leave other useful hidden-state information. Next test joint projections with trainable response coefficients and hidden-state residuals. Keep production unchanged.

### Reproduction and verification

Use the first 800 KARL events per user and strictly earlier history from other families. Freeze Qwen and text-free RWKV. Warm-family training targets for folds 0/2/3/4 numbered 9,333, 8,453, 8,999 and 9,620. Cold-family testing was user-disjoint. CPU fp32, backbone batches of 8 users, 32-step chunks, 2×64 projections, nonzero initialization standard deviation 1/8, projection seed offset 9000 and permutation offset 7100. Readout batch 256, 8 epochs of AdamW 0.002, equal-weight dual-head BCE and final-step predictions. Average seed metrics first. Use 100,000 draws for primary event differences and 5,000 for individual folds and equal-user metrics. Reuse A/Y/y from [TXT25](../../artifacts/text-pilot/txt25/run.json). H/h and all 80,238 post-response representations across both streams matched TXT25 exactly. Perturbing the last rating in one 16-step prefix per fold left earlier representations and current queries unchanged but changed all response representations. Maximum residual training-group mean difference was below 3e−8.

Replay and training started from ce093612ecf1b232ace6c7c46cd8abb8630e9fc5 with uncommitted changes. [Replay snapshot](../../artifacts/sources/experiment-sources/975ac066bac3de836bbe7ef75cd157fec3e21f5a2461bbc02ae3ef3ccd745fb6/source.zip) and [training snapshot](../../artifacts/sources/experiment-sources/704ca4bd31068d7d8b681959f7f1850c8af75aa83a2fb3861f18c8566cc857fb/source.zip). Separate replay took 49.667 seconds. Including checks, the 624 fits took 180,960 steps and 45,433,440 cached target presentations. Optimization took 113.155 seconds at 401,516 targets/s. Raw replay throughput —. The script took 125.025 seconds including snapshot, loading, features, calibration, training, prediction and writes, excluding startup, prior encoding and replay, separate scoring and audit.

Run python -m scripts.text.replay_txt26, python -m scripts.text.txt26, python -m scripts.text.score_txt26, python -m scripts.text.audit_txt txt26. See [replay](#archived-source) (`replay_txt26.py`), [Training](#archived-source) (`txt26.py`), [Scoring](#archived-source) (`score_txt26.py`), [Audit](#archived-source) (`audit_txt.py`), [replay log](../../artifacts/text-pilot/txt26/replay.json), [Run log](../../artifacts/text-pilot/txt26/run.json), [Results by fold](../../artifacts/text-pilot/txt26/metrics.json), and [audit output](../../artifacts/text-pilot/txt26/audit.json).

<a id="txt27"></a>

## TXT27 · Interaction between responses and pre-response state

[Original evidence](../../artifacts/text-pilot/txt27/)

Retain [TXT26](covariance.md#txt26) frozen RWKV and Qwen, uniform raw cosine covariance, separate first/repeat slots, folds and seeds. Use strictly earlier other-family history. A is global. Y uses binary responses. C adds one free response coefficient per slot initialized to 1. E subtracts pre-response Instant probability from each past response y, including first encounters. H projects the post-response state. I adds a response/query interaction to C. J adds a post-response projection stripped of linear response effects to C. P adds a standard pre-response projection to C to match I’s parameter count. Lowercase denotes permutations. The original readout already learns gains, so C tests the marginal effect of additional coefficients.

Estimate mean text-free query representation μ separately for first and repeat events in each training fold. I adds (2y−1)(q−μ) per event and P adds q−μ, preventing fixed query bias from directly copying answers. μ describes queries rather than card semantics and stays frozen at test time. J uses TXT26 training-group β and adds h−βy. Each of these three projections starts at zero with 128 parameters and matches C’s initial predictions. Align additions and E to Y by real training covariance RMS per slot. Recompute H with TXT26 initialization.

Pool folds 2/3/4, separate fold 0 and seal bucket 1. Use twelve seeds 2041–2052 and check seed 2031. At threshold 0.5 compare C−Y, E−Y, I−C, I−P, J−C, I−H and J−H. Use 100,000 paired user draws with seven Bonferroni corrections. Require a positive accuracy lower bound, reduced Instant loss and a win over the matching permutation. Average seed metrics first. Reused development data preclude independent validation.

### Results

The primary sample had 139 users, 3,058 events and 654 failures. A/Y/C/E/P/I/J/H Instant event accuracies were 83.369%, 83.560%, 83.699%, 83.570%, 83.366%, 83.649%, 83.532%, 83.837%, event losses 0.369570, 0.368162, 0.367565, 0.368300, 0.369284, 0.367643, 0.368915, 0.367302 and Curve event losses 0.377790, 0.376155, 0.375647, 0.376276, 0.377236, 0.376067, 0.376948, 0.375407. All seven adjusted 99.286% accuracy and loss intervals spanned zero.

C−Y accuracy was +0.139 points [−0.062, +0.384] with 11 wins and 1 loss across 12 seeds. Folds 2/3/4 gave −0.055, +0.392, +0.117 points and separate fold 0 (55 users, 908 events) gave +0.340. Loss fell in all four folds. First and repeat coefficients averaged 1.614, 1.442 across 36 primary fits. The readout already learns gains and the added coefficients also alter optimization scale, precluding direct psychological interpretation. Post hoc H−C gave +0.139 points with 95% CI [−0.176, +0.477], 8 wins, 4 losses and loss difference −0.000263 [−0.001707, +0.001196]. Equal-user accuracy was H 81.292%, C 81.259%, Y 81.337%.

I−P gave +0.283 points [−0.234, +0.890] with 11 wins and 1 loss, I−C −0.049 [−0.362, +0.294] with 5 wins and 7 losses, and I−H −0.188 [−0.754, +0.364]. E−Y gave +0.011 [−0.113, +0.117] with loss up 0.000138. J−C gave −0.166 [−0.798, +0.293] and J−H −0.305 [−1.034, +0.317]. Y/C/E/P/I/J/H accuracy gains against their permutations were +0.213, +0.349, +0.218, +0.090, +0.286, +0.196, +0.510 points. No evidence supports explicit interactions. Keep H as an upper benchmark and C as a low-parameter control. Next calibrate Y’s fixed multiplier to separate input scaling from group-specific learning. Leave deployment unchanged.

### Reproduction and verification

Base ce093612ecf1b232ace6c7c46cd8abb8630e9fc5 with uncommitted changes. [Training snapshot](../../artifacts/sources/experiment-sources/ee01b8291522f48a4c06c87a9ded41d01c251cf2cfb5c688ed34d9547d185a4f/source.zip). Use the first 800 KARL events per user with frozen raw Qwen cosine and text-free RWKV. Warm-family training targets for folds 0/2/3/4 numbered 9,333, 8,453, 8,999 and 9,620. Cold-family testing was user-disjoint. Reuse [TXT25](../../artifacts/text-pilot/txt25/replay.json) failure probabilities and [TXT26](../../artifacts/text-pilot/txt26/replay.json) query and response representations, checking every response representation for agreement. A/Y/y reuse [TXT26 predictions](../../artifacts/text-pilot/txt26/run.json). H/h reruns had maximum prediction discrepancy 0. Direct summation of six covariances for each test user’s last target gave maximum absolute error below 1.24e−16.

Projection seed offset 9000, permutation offset 7100. CPU fp32, batch 256, 8 AdamW epochs at 0.002, equal-weight dual-head BCE and final-step predictions. Use 100,000 draws for primary event differences and 5,000 for individual folds and equal-user metrics. Including checks, the 624 fits took 180,960 steps and 45,433,440 cached target presentations. Optimization took 134.629 seconds at 337,470 targets/s. Raw replay throughput —. The script took 149.355 seconds including snapshot, loading, features, calibration, training, prediction and writes, excluding startup, prior encoding and replay, separate scoring and audit.

Run python -m scripts.text.txt27, python -m scripts.text.score_txt27, python -m scripts.text.audit_txt txt27. See [Training](#archived-source) (`txt27.py`), [Scoring](#archived-source) (`score_txt27.py`), [Audit](#archived-source) (`audit_txt.py`), [Run log](../../artifacts/text-pilot/txt27/run.json), [Results by fold](../../artifacts/text-pilot/txt27/metrics.json), and [verification output](../../artifacts/text-pilot/txt27/audit.json).

<a id="txt28"></a>

## TXT28 · Input scaling for response covariance

[Original evidence](../../artifacts/text-pilot/txt28/)

Retain [TXT27](covariance.md#txt27) frozen backbone, linear raw cosine, uniform response covariance and two first/repeat slots. A is global. B/F/Y/T/U/V use multipliers 4/8/16/32/64/128. S learns a shared coefficient, C two coefficients and H a post-response hidden-state projection. S/C start at 16×. All retain MatrixHead’s trainable per-slot gains. Record the combined multiplier before asinh after training to distinguish input scale from final weights. Lowercase denotes matched permutations.

N selects a fixed multiplier within each outer fold’s training users. For outer folds 0/2/3/4 validate on warm-family targets from buckets 2/3/4/0 respectively and fit on warm families from the other two buckets, recalibrating each time. Minimize mean Instant event loss over seeds 2041–2043, favoring the smaller multiplier on ties. Refit on all outer training users. Permutation n reuses the choice. Inner warm families and outer cold families have different distributions. Never select using outer results.

Outer runs use twelve seeds 2041–2052 and 2031 for reproduction only. Pool folds 2/3/4, separate fold 0 and seal bucket 1. Compare N−Y, N−H, S−Y, C−S and N−C at threshold 0.5. Average seed metrics before 100,000 paired user draws with five Bonferroni 99% intervals. Require a positive accuracy lower bound, lower loss and a win over the matched permutation. Crossing zero cannot establish equivalence. Fixed multipliers are exploratory.

### Results

The primary sample had 139 users, 3,058 events and 654 failures. In A/B/F/Y/T/U/V/S/C/H/N order, Instant event accuracies were 83.369%, 83.369%, 83.369%, 83.560%, 83.696%, 83.813%, 83.799%, 83.693%, 83.699%, 83.837%, 83.780%, event losses 0.369570, 0.369473, 0.369183, 0.368162, 0.367278, 0.367123, 0.367116, 0.367499, 0.367565, 0.367302, 0.367135 and Curve event losses 0.377790, 0.377431, 0.377001, 0.376155, 0.375540, 0.375517, 0.375549, 0.375599, 0.375647, 0.375407, 0.375560. Adjusted accuracy and loss intervals for all five primary comparisons spanned zero.

Inner selection gave 128/128/64/128 in folds 0/2/3/4. N−Y accuracy was +0.221 points (99% CI −0.240 to +0.747), loss difference −0.001027 [−0.003778, +0.001601], with 10 wins, 1 tie and 1 loss across 12 seeds. Folds 2/3/4 gave −0.111, +0.635, +0.204 points and separate fold 0 (55 users, 908 events) gave +0.642. Loss fell in all four folds. N’s accuracy gains over nonsemantic and matched permutation controls were +0.411, +0.414 points, each with 11 wins, 1 loss and a 95% interval spanning zero. N versus Y net corrections by user gave 24 wins, 88 ties and 27 losses. Removing the top three contributors left −0.020 points. Equal-user accuracy was Y 81.337%, N 81.192%, H 81.292%.

N−H accuracy was −0.057 points [−0.213, +0.102], Instant loss difference −0.000167 [−0.001150, +0.000680] and Curve loss difference +0.000152. N−C accuracy was +0.082 points [−0.248, +0.469], S−Y +0.134 [−0.070, +0.377] and C−S +0.005 [−0.033, +0.042]. Larger inputs narrowed the event accuracy gap between simple responses and projections. This establishes neither equivalence nor that projections learned only amplification. Keep 64× as a simple research control without changing production from outer rankings.

Across 36 primary fits, the readout’s gains transformed 4/8/16/32/64/128× inputs into mean first/repeat multipliers of 5.23/5.02, 10.55/10.06, 20.99/19.82, 40.27/37.60, 75.51/70.83 and 142.65/135.80. Shared S gave 33.27/31.13 and dual C 33.52/28.10. Equal training steps preserved initial scale differences. S shares only the extra coefficient. Its original per-slot gains remain independent. Next check whether post-response projections still add value under matched scaling.

### Reproduction and verification

Base ce093612ecf1b232ace6c7c46cd8abb8630e9fc5 with uncommitted changes. [Training snapshot](../../artifacts/sources/experiment-sources/64062ae6aa505fb631242e2f9aa0c8d9b778bc14f8abdb15f3a348a101d7e585/source.zip). Use the first 800 KARL events per user and strictly earlier history from other families. Freeze Qwen and text-free RWKV. Test cold families on disjoint users. Outer warm-family labels numbered 9,333, 8,453, 8,999 and 9,620, inner fit labels 5,651, 5,317, 6,484 and 6,818. Inner fitting, selection and outer testing used disjoint users. A/H/h reuse [TXT27](../../artifacts/text-pilot/txt27/run.json). Y/y/C/c differed from previous predictions by at most 1.20e−7. Permutation offset 7100. Use CPU fp32, batch 256, 8 epochs of AdamW 0.002, equal-weight dual-head BCE and final-step predictions. Average seed metrics before paired user resampling. Use 100,000 draws for primary event differences and 5,000 for individual folds and equal-user metrics.

Outer runs including checks had 832 fits, 241,280 steps, 60,577,920 cached target presentations and 124.408 optimization seconds at 486,931 targets/s. Inner runs had 72 fits, 13,968 steps, 3,494,880 presentations and 6.648 seconds at 525,685 targets/s. Raw training replay throughput —. The training script took 142.965 seconds including snapshot, loading, features, calibration, selection, fitting, prediction and writes, excluding startup, prior encoding and replay, separate scoring and audit.

Run python -m scripts.text.txt28, python -m scripts.text.score_txt28, python -m scripts.text.audit_txt txt28. See [Training](#archived-source) (`txt28.py`), [Scoring](#archived-source) (`score_txt28.py`), [Audit](#archived-source) (`audit_txt.py`), [Run log](../../artifacts/text-pilot/txt28/run.json), [Results by fold](../../artifacts/text-pilot/txt28/metrics.json), and [verification output](../../artifacts/text-pilot/txt28/audit.json).

<a id="txt29"></a>

## TXT29 · Symmetric scaling of three history signals

[Original evidence](../../artifacts/text-pilot/txt29/)

Retain [TXT28](covariance.md#txt28) inner and outer folds, training, readout and seeds. Y/T/U/V encode correctness, H/K/L/M project post-response states and D/E/F/G project post-minus-pre differences. Each series uses 16, 32, 64 and 128× with lowercase matched permutations. Projections use [TXT26](covariance.md#txt26) frozen text-free representations and 2×64 linear weights, aligning separate first/repeat slots to response scale by covariance RMS on fitting users at the current level only. Apply multipliers after projection and before learned readout gains and asinh. Keep raw cosine and uniform strictly earlier other-family history. D measures the difference between query and answer outputs, distinct from the recurrent matrix update.

A excludes semantics. N/O/P select response, post-response and difference projection scales within training. For each outer fold fit on two warm-family user buckets and select on the third by lowest mean Instant event loss over 2041–2043, preferring smaller scales on ties. Permutations reuse the corresponding choices. Reselect TXT28’s response baseline over the same four levels without consulting outer cold-family results. Pool folds 2/3/4 (139 users, 3,058 events), report fold 0 separately and keep bucket 1 sealed. Use twelve seeds 2041–2052 and check seed 2031. Compare O−N, P−N and P−O at threshold 0.5. Average seed metrics before 100,000 paired user draws with three adjusted 98.33% intervals. Require a positive accuracy lower bound, lower loss and a win over the matched permutation. Crossing zero cannot prove equivalence.

### Results

The primary sample had 654 failures. In outer folds 0/2/3/4 inner selection gave 128/128/64/128 for responses, 16/32/16/32 for post-response projections and 16/32/16/64 for differences. A/N/O/P Instant event accuracies were 83.369%, 83.780%, 83.788%, 83.775%, event losses 0.369570, 0.367135, 0.367359, 0.367254, Curve event losses 0.377790, 0.375560, 0.375463, 0.375490 and equal-user Instant accuracies 81.092%, 81.192%, 81.322%, 81.061%.

O−N accuracy was +0.008 points (98.33% CI −0.131 to +0.144), Instant loss difference +0.000224 [−0.000568, +0.001120]. P−N accuracy was −0.005 [−0.127, +0.104], loss difference +0.000119 [−0.000699, +0.000983]. P−O accuracy was −0.014 [−0.138, +0.102], loss difference −0.000105 [−0.000689, +0.000501]. None passed. Against N over 12 seeds, O had 7 wins and 5 losses, P had 5 wins, 3 ties and 4 losses. Folds 2/3/4 gave O−N +0.083, +0.100, −0.204 points and P−N +0.028, +0.050, −0.117. Separate fold 0 (55 users, 908 events) gave +0.028, +0.101 respectively.

N/O/P gained +0.411, +0.420, +0.406 accuracy points over the nonsemantic control and +0.414, +0.474, +0.444 over their permutations. All paired-user 95% intervals spanned zero. Removing the top three contributors left event accuracy differences of −0.038, −0.032, −0.065 points against the nonsemantic control. Shared users across seeds limit claims of population gains.

Exploratory fixed-scale results follow 16/32/64/128× order. Response accuracy was 83.560%, 83.696%, 83.813%, 83.799%, Instant loss 0.368162, 0.367278, 0.367123, 0.367116 and Curve loss 0.376155, 0.375540, 0.375517, 0.375549. Post-response accuracy was 83.837%, 83.786%, 83.723%, 83.666%, Instant loss 0.367302, 0.367281, 0.367338, 0.367494 and Curve loss 0.375407, 0.375366, 0.375393, 0.375522. Difference accuracy was 83.840%, 83.791%, 83.756%, 83.658%, Instant loss 0.367173, 0.367183, 0.367269, 0.367476 and Curve loss 0.375365, 0.375365, 0.375394, 0.375548. Uniform 16× exaggerates the apparent projection advantage over simple responses. Inner warm-family loss may select poorly for cold-family accuracy. Keep simple response covariance as the control for lightweight similarity research. Defer production and leave equivalence unresolved.

### Reproduction and verification

Base ce093612ecf1b232ace6c7c46cd8abb8630e9fc5 with uncommitted changes. [Training snapshot](../../artifacts/sources/experiment-sources/d0990e10682f2966ebebcc817fcdbaa1aeec2dc305f2e2b13ab3d9c3e0132115/source.zip). Use the first 800 KARL events per user, frozen Qwen and RWKV and disjoint users. In folds 0/2/3/4 outer warm-family targets numbered 9,333, 8,453, 8,999 and 9,620 and inner fits used 5,651, 5,317, 6,484 and 6,818. Test outer cold families. Inner fitting, selection and outer testing users were mutually exclusive. Reuse [TXT28](../../artifacts/text-pilot/txt28/run.json) nonsemantic and response predictions and inner losses plus [TXT26](../../artifacts/text-pilot/txt26/replay.json) text-free representations. Both projections and permutations at 16× matched TXT26 exactly. Projection seed offset 9000, permutation offset 7100, CPU fp32, batch 256, 8 epochs of AdamW 0.002, equal-weight dual-head BCE and final-step predictions. Use 100,000 draws for primary event differences and 5,000 for individual folds and equal-user metrics.

Added outer runs including checks had 832 fits, 241,280 steps, 60,577,920 cached target presentations and 170.301 optimization seconds at 355,710 targets/s. Added inner runs had 96 fits, 18,624 steps, 4,659,840 presentations and 13.504 seconds at 345,067 targets/s. Raw training replay throughput —. The training script took 199.901 seconds including snapshot, loading, features, calibration, selection, fitting, prediction and writes, excluding startup, prior encoding and replay, reused response fits, separate scoring and audit.

Run python -m scripts.text.txt29, python -m scripts.text.score_txt29, python -m scripts.text.audit_txt txt29. See [Training](#archived-source) (`txt29.py`), [Scoring](#archived-source) (`score_txt29.py`), [Audit](#archived-source) (`audit_txt.py`), [Run log](../../artifacts/text-pilot/txt29/run.json), [Results by fold](../../artifacts/text-pilot/txt29/metrics.json), and [verification output](../../artifacts/text-pilot/txt29/audit.json).

<a id="txt30"></a>

## TXT30 · Lightweight similarity with independent encoding

[Original evidence](../../artifacts/text-pilot/txt30/)

Retain [TXT28](covariance.md#txt28) training-only scale selection over 4/8/16/32/64/128×, uniform correctness covariance, first/repeat slots, user folds and permutations. A is global. Q uses frozen Qwen3-Embedding-8B Q4_K_M. C uses character trigrams (whole strings for shorter texts), W word unigrams and bigrams, M equally concatenated separately normalized character and word features followed by renormalization. H uses signed BLAKE2b hashing of M’s namespaced features into 1024 dimensions and renormalizes. Apply NFKC, casefold and whitespace collapse. Tokenize contiguous Unicode word characters and use raw frequencies without IDF, vector centering or cross-card training. Empty vectors have zero dot product. Sparse batch column IDs only index features. Individual cards can compare feature keys directly. Lowercase arms use matched permutations. Include fixed 64× sensitivity results.

Pool folds 2/3/4, separate fold 0 and seal bucket 1. Score twelve seeds 2041–2052, excluding 2031. Compare C/W/M/H with Q at threshold 0.5 after averaging seed metrics, using 100,000 paired user draws and four Bonferroni 98.75% intervals. Also compare loss and accuracy against global and permutation controls and H against M. No noninferiority margin was set. Intervals spanning zero cannot establish lightweight equivalence. Prediction research only.

### Results

The primary sample had 139 users, 3,058 events and 654 failures. In A/Q/C/W/M/H order, Instant event accuracies were 83.369%, 83.780%, 83.320%, 83.279%, 83.276%, 83.292%, event losses 0.369570, 0.367135, 0.369923, 0.369820, 0.369887, 0.369966, Curve event losses 0.377790, 0.375560, 0.378020, 0.377911, 0.377981, 0.378174 and equal-user Instant accuracies 81.092%, 81.192%, 81.042%, 81.100%, 81.022%, 80.983%.

C/W/M/H versus Q changed accuracy by −0.461, −0.501, −0.504, −0.488 points with 98.75% paired-user intervals [−1.316,+0.256], [−1.510,+0.308], [−1.458,+0.265] and [−1.426,+0.296]. C tied once and lost eleven times. The others lost all twelve times. All four lightweight methods increased Instant loss over Q in every fold 0/2/3/4, with primary differences +0.002788, +0.002685, +0.002752, +0.002831 and adjusted intervals spanning zero. All four narrowly exceeded Q’s accuracy in fold 2 but trailed in folds 3/4 and separate fold 0 (55 users, 908 events). Seeds share users and cannot count as independent populations.

Q/C/W/M/H accuracy differences from their permutations were +0.414, −0.019, −0.071, −0.057, −0.022 points and Instant loss differences −0.002459, +0.000321, +0.000208, +0.000283, +0.000344. All paired-user 95% intervals spanned zero. Lightweight methods showed no advantage over nonsemantic or permutation controls. Q versus A gave +0.411 points [−0.204,+1.126]. This round establishes neither consistent superiority of Q for new users nor universal failure of lexical methods.

In folds 0/2/3/4 Q selected 128/128/64/128 and all four lightweight methods selected 128/64/128/128. At fixed 64×, B/D/E/F/G correspond to Q/C/W/M/H with accuracies 83.813%, 83.339%, 83.301%, 83.317%, 83.333% and Instant losses 0.367123, 0.369832, 0.369763, 0.369815, 0.369889, preserving the ranking conclusion. Hashed H versus uncompressed M changed accuracy by +0.016 points and loss by +0.000078. Uncompressed M itself showed no gain. Next test fixed random dimensionality reduction and binarization of Qwen vectors to distinguish encoder information from representation capacity. This control still requires offline Qwen and stays out of production.

### Verification and reproduction

For 10,736 stems, character, word and mixed sparse features had 14,292, 115,127 and 129,419 distinct keys. Hashing fixes dimension at 1,024. No corpus frequencies or locally fitted parameters are used. Hash UTF-8 keys with c/w/b prefixes using an 8-byte little-endian BLAKE2b digest. The low 10 bits select the bucket and bit 11 the sign. Sparse batch construction took 1.300 seconds, which does not measure device latency. Independently encoding 2,048 random pairs and taking keyed dot products differed from batch similarities including the mixed shortcut by at most 1.67e−16. Testing, selection and fitting users were disjoint and aligned with Qwen by fold.

Base ce093612ecf1b232ace6c7c46cd8abb8630e9fc5 with uncommitted changes. [Training snapshot](../../artifacts/sources/experiment-sources/dda87994602ec7d4d4529fd28b2add7ca4da3e5d4afffb6442bcd16f80be91c5/source.zip). Reuse [TXT28](../../artifacts/text-pilot/txt28/run.json) A/Q/q/B. Use the first 800 KARL events per user and strictly earlier history from other families. In folds 0/2/3/4 warm-family training targets numbered 9,333, 8,453, 8,999 and 9,620 and inner fits used 5,651, 5,317, 6,484 and 6,818. Inner warm-family validation buckets 2/3/4/0 selected minimum mean Instant event loss across 2041–2043. Test outer cold families. Permutation offset 7100, CPU fp32, batch 256, 8 AdamW epochs at 0.002, equal-weight dual-head BCE and final-step predictions. Use 100,000 draws for primary event differences and 5,000 for individual folds and equal-user metrics.

New outer runs including seed 2031 checks had 572 fits, 166,816 steps, 41,916,992 cached target presentations and 83.725 optimization seconds at 500,648 targets/s. Reuse matching predictions when selection gives 64×. Added inner runs had 288 fits, 55,872 steps, 13,979,520 presentations and 28.039 seconds at 498,578 targets/s. Raw training replay throughput —. The training script took 141.151 seconds including snapshot, loading, lightweight encoding, features, calibration, selection, fitting, prediction and writes, excluding startup, prior replay and Qwen experiments, separate scoring and audit.

Run python -m scripts.text.txt30, python -m scripts.text.score_txt30, python -m scripts.text.audit_txt txt30. See [Training](#archived-source) (`txt30.py`), [Scoring](#archived-source) (`score_txt30.py`), [independent encoding check](#archived-source) (`audit_txt.py`), [Run log](../../artifacts/text-pilot/txt30/run.json), [Results by fold](../../artifacts/text-pilot/txt30/metrics.json), and [audit output](../../artifacts/text-pilot/txt30/audit.json).

<a id="txt31"></a>

## TXT31 · Exploring the predictive ceiling of full-history associative readouts

[Original evidence](../../artifacts/text-pilot/txt31/)

Before scoring, prioritize held-out prediction and set compression aside. Retain [TXT29](covariance.md#txt29) four KARL folds, frozen backbone and raw 4096-dimensional Qwen unit vectors. Input only similarity–behavior relationships, excluding same-family, simultaneous and future events. For first and repeat groups use three views each (all history, before the target card’s last review, strictly between that review and now). Events at the last review timestamp enter only full history. Extract mean, standard deviation, maximum and two softmax-weighted similarity means (inverse temperatures 4/16). Outcome channels provide 64× response covariance and the differences between two softmax-weighted correctness rates and the same view’s mean correctness. No top-K selection, text, absolute vectors or text IDs.

Use identical random initialization for a two-layer, 32-unit readout predicting residuals on both calibrated logits. All arms receive TXT29 nonsemantic global history, log counts and accuracy per view, pre-query logits from both heads and time since last review. A excludes semantics. B uses full-history dual-slot 64× covariance, C exposure only, D outcomes only, E full-history exposure and outcomes, F all views and P permuted F. G preserves F’s exposure statistics and permutes only historical similarity–response pairings within user, group and time band. R reuses TXT28 at 64× and N the nonsemantic baseline. Primary contrasts F−A, F−P and F−R plus secondary F−G, F−E, F−B and B−R distinguish semantics, response matching, segmentation and enhanced behavioral readout. Pool folds 2/3/4, separate fold 0 and seal bucket 1. Threshold 0.5, twelve seeds 2041–2052, excluding 2031. Use 100,000 paired user draws and Bonferroni 98.33% intervals for three primary comparisons. Report accuracy and loss separately.

Expand to full-backbone training only if real associations lower Instant event loss against matched nonsemantic, permuted and legacy 64× controls, consistently beat the nonsemantic control on loss in the three primary folds and preserve accuracy. This exploratory rule only determines whether to train further. Statistical confirmation remains separate. Otherwise identify bottlenecks first. Distinguish full random initialization, full fine-tuning from released weights and this round’s readout retraining.

### TXT31 results

The primary sample had 139 users, 3,058 events and 654 failures. A/B/C/D/E/F/P/G Instant event accuracies were 83.429%, 83.783%, 83.265%, 84.001%, 83.985%, 84.028%, 83.200%, 83.224%, event losses 0.370035, 0.367661, 0.370069, 0.367019, 0.367279, 0.367020, 0.370201, 0.370296 and Curve event losses 0.372818, 0.371037, 0.375064, 0.370817, 0.371239, 0.372594, 0.374926, 0.375698. Equal-user accuracy was F 81.856%, D 81.948%, A 81.378%.

F−A, F−P and F−R accuracy differences were +0.600, +0.828, +0.215 points with 98.33% intervals [−0.066,+1.426], [+0.174,+1.650] and [−0.195,+0.678]. Loss differences were −0.003015, −0.003182, −0.000104, all intervals spanning zero. F−A loss differences in folds 2/3/4 were −0.002849, −0.004149, −0.001927 and separate fold 0 (55 users, 908 events) gave −0.003743. The exploratory expansion criterion passed. Superiority over the legacy 64× baseline remains unconfirmed. F−G accuracy was +0.804 points, loss −0.003277 with 95% CI [−0.006729,−0.000161]. Outcome-only D nearly matched F on Instant loss and had lower Curve loss. Prioritize D’s outcome features next. Script changes are for research only.

Base ce093612ecf1b232ace6c7c46cd8abb8630e9fc5 with uncommitted changes. [Training snapshot](../../artifacts/sources/experiment-sources/e8532a753f49142140d53984aff5d9a480beef59caf75ee74162b5adb974a7b2/source.zip). Folds 0/2/3/4 had 9,333, 8,453, 8,999 and 9,620 warm-family training labels. Test cold families, cap KARL at 800 per user and exclude 38. CPU fp32, batch 256, AdamW 0.002, 8 epochs, equal-weight dual-head BCE and final-step scoring. Including checks, the 416 fits took 120,640 steps and 30,288,960 cached target presentations. Optimization took 25.670 seconds at 1,179,956 targets/s. Raw replay throughput —. The script took 73.951 seconds for loading, features, training and prediction, excluding cached backbone replay, encoding, separate scoring and audit. Eventwise direct calculations differed by less than 1e−14 across four folds. Run python -m scripts.text.txt31, python -m scripts.text.score_txt31 and python -m scripts.text.audit_txt txt31. See [training](#archived-source) (`txt31.py`), [scoring](#archived-source) (`score_txt31.py`), [run](../../artifacts/text-pilot/txt31/run.json), [metrics](../../artifacts/text-pilot/txt31/metrics.json) and [audit](../../artifacts/text-pilot/txt31/audit.json).

<a id="txt32"></a>

## TXT32 · Relational features in the full RWKV model

[Original evidence](../../artifacts/text-pilot/txt32/)

Prespecify [TXT31](covariance.md#txt31) development fold 0 for initial feasibility. Train on buckets 2/3/4 with 163 users and 9,333 warm-family repeats. Evaluate bucket 0 second-half cold-family repeats (55 users, 908 events). Exclude 38, seal bucket 1 and cap at 800 events per user. Offline research only. Fix one seed 2041 and three full epochs with batches of 4 users, truncating gradients every 32 steps while carrying forward state. Keep identical user order and one Adam update per group. Score the final epoch without selecting the best. Primary metrics are Instant event loss and accuracy at 0.5. Include original Curve and per-user results.

Cross two starts (full fine-tuning from release or same architecture from scratch) with A without semantics, D real relations and P within-partition stem permutations for six arms. All receive counts and correctness rates for three views × first/repeat. D/P add TXT31’s three outcome features, excluding simultaneous, future and same-family events. For first encounters use all earlier history for the before-last-review view and leave the intervening view empty. Query and answer share pre-response relations added after the input encoder through a zero-initialized projection that affects subsequent state. No absolute text representations or frozen readout logits enter training. Three-head BCE weights are 0.25/0.5/0.25 (original Curve, Instant, query Curve), global gradient clip 1. Released backbone learning rate 3e−5, new layers 0.002, scratch parameters 0.001. Recipes differ by start, so compare D against A and P within start. Expand only if both Instant losses fall without accuracy declines. Short budgets cannot identify ultimate convergence limits.

### TXT32 results

Fold 0 contained 55 users, 908 events and 224 failures. Order is untouched release, scratch A/D/P and full fine-tuning from release A/D/P. Instant event accuracies were 80.176%, 75.220%, 75.661%, 75.220%, 79.956%, 79.956%, 79.736% and event losses 0.402191, 0.550184, 0.534167, 0.551944, 0.394305, 0.392074, 0.394379. Equal-user Instant accuracies were 79.993%, 74.535%, 73.991%, 73.116%, 79.433%, 80.955%, 79.134% and losses 0.444587, 0.556781, 0.561094, 0.557541, 0.415338, 0.411134, 0.414949.

Original Curve event losses were 0.424868, 0.574758, 0.570891, 0.577096, 0.416226, 0.415765, 0.416193 and equal-user losses 0.479643, 0.555042, 0.552127, 0.541325, 0.460383, 0.459995, 0.459937. Query-time Curve event losses were 0.424868, 0.576242, 0.570051, 0.576099, 0.400719, 0.399578, 0.400624. Original Curve uses the curve saved at the previous response. Query corrections are separate.

Fully fine-tuned D reduced Instant loss by 0.002231 versus A (100,000 paired user draws, 95% difference CI [−0.003941,−0.000760]) and 0.002304 versus P [−0.004070,−0.000945]. D−A accuracy tied [−0.557,+0.529] points and D−P gave +0.220 [−0.304,+0.763]. Against untouched release, loss fell 0.010117 but two fewer predictions were correct. On matching fold 0 and seed, TXT31 D scored 732/908, 0.386821, F scored 732/908, 0.387059 and fine-tuned D scored 726/908, 0.392074. Cross-architecture comparisons are contextual. TXT31 also used calibration and a separate readout, so unfreezing alone cannot explain differences. TXT31’s primary three-fold 84.028% is unsuitable for comparing absolute performance on this fold.

Scratch D gained four correct predictions each over A and P, with loss differences −0.016017 [−0.033235,+0.003121] and −0.017777 [−0.036075,−0.000906]. D trailed untouched release by 4.515 points with loss up 0.131976. There were 684 actual successes. Scratch A/D/P predicted 903/843/887 successes. Both starts passed their within-start exploratory rules, but scratch performance remained weak. Fully trained rankings remain unknown. A single fold, seed and repeated development comparisons limit user bootstrap intervals to the current fits and sample. Next pair TXT31’s separate readout with unfreezing from release and compare frozen and unfrozen backbones under the same readout. Defer further short scratch runs and leave production unchanged.

### Training implementation and checks

LongTextRWKV uses 13 stream-step layers, 30 relational inputs (12 nonsemantic statistics and 18 outcome relations) and a zero-initialized 64-dimensional input projection. The optimizer covers the backbone and three heads, totaling 333,495 parameters. Scratch runs overwrite all template parameters using Xavier uniform matrices with gain 0.7, normalization weights 1, uniform random interpolation, zero biases and bonuses, curve time biases equal to natural logs of 1 hour, 1 day and 30 days and exponent bias −1. Responses affect only later steps and queries mask answers before scoring. Replacing all template parameters with NaN before initialization reproduced every standard scratch parameter. Initial and final weight digests were checked for all six arms. Matching starts initialized identically. In each arm 356 of 422 parameter tensors changed, covering inputs, five recurrent streams and both heads. The export template contains unused placeholders. The nonsemantic arm’s 18 semantic input columns retained weight norm 0. Truncating each of 218 streams at its first scored target and flipping its label produced maximum relational input error 1.16e−5 due to different fp32 dot-product reduction sizes. Count training and test streams as loaded, excluding unsupervised users.

CPU fp32, three concurrent processes with one Torch thread each. Per arm, 3 epochs, 123 updates, 72,162 raw review presentations, 27,999 label presentations and 12,310 test replay events. Scratch A/D/P loops took 154.005, 155.236, 155.633 seconds at 469, 465 and 464 reviews/s. Separate evaluation took 8.608, 8.908, 9.253 seconds and scripts totaled 163.397, 164.922, 165.663 seconds. Fine-tuned A/D/P loops took 158.819, 159.546, 159.589 seconds at 454, 452 and 452 reviews/s. Evaluation took 9.961, 9.575, 9.369 seconds and scripts totaled 169.919, 170.042, 169.697 seconds. Script timing includes initialization, loading, training, weight saving and prediction, excluding startup, earlier Qwen encoding, separate relation precomputation (3.520 seconds), statistics and audit. Concurrent process times cannot be summed as wall time. No speed validation.

Base ce093612ecf1b232ace6c7c46cd8abb8630e9fc5 with uncommitted changes. [Feature and scratch sources](../../artifacts/sources/experiment-sources/c3d678f073162f658bea494ad0999e3a374154841b101fda2fb5697056f2309b/source.zip) and [release-start sources](../../artifacts/sources/experiment-sources/a2c57ab6286bbb30f9fc35deeaf977f80e1f57b7828a287301a00293740691ba/source.zip). Run data/text-data/mps-env/bin/python -m scripts.text.txt32 prepare, then pass scratch or release and A, D or P to the same module. The [experiment directory](../../artifacts/text-pilot/txt32/) holds existing weights, predictions and per-arm logs. Use a new output directory for reruns. See [model and training](#archived-source) (`txt32.py`), [scoring](#archived-source) (`score_txt32.py`), [audit](#archived-source) (`audit_txt.py`), [preparation log](../../artifacts/text-pilot/txt32/prepare.json), [paired intervals and parameter checks](../../artifacts/text-pilot/txt32/metrics.json) and [initialization and causality checks](../../artifacts/text-pilot/txt32/audit.json).

<a id="txt33"></a>

## TXT33 · Freezing versus unfreezing with the same associative readout

[Original evidence](../../artifacts/text-pilot/txt33/)

Fix [TXT32](covariance.md#txt32) KARL fold 0. Train on buckets 2/3/4 warm families (163 users, 9,333 events), evaluate 55 users and 908 events, exclude 38 and seal bucket 1. For each of three training scopes run A without semantics, F real all-view features and P shuffled stems. Retain [TXT31](covariance.md#txt31) 75→32→32→2 SiLU readout, frozen full-dimensional raw Qwen cosine and cached behavior. Relations enter only the residual readout. Fit calibration intercept and slope once on frozen release predictions for training users and apply the same transform to live backbone outputs. Both calibrated original Curve and Instant logits enter the readout and receive residuals, with gradients through both paths. Historical prediction errors stay fixed without retroactive updates.

Frozen trains the readout alone. Last-layer unfreezes the last three RWKV blocks in execution order, prehead normalization and native heads. Full opens the entire active backbone. All omit the previous text input projection and extra query_curve layer. Match released weights, initial readout, seed 2041, groups of 4 users, 32-step truncation, chronological order per user and three epochs totaling 123 AdamW updates. Readout rate 0.002 and backbone 3e−5, each clipped separately to 1. Equal-weight dual-head BCE with final-epoch predictions. TXT31 used offline random batches, so this round’s frozen arm is the primary control.

Compare last-layer and full F against frozen F on Instant event loss and accuracy. Expand across folds only with lower loss, preserved accuracy and wins over A/P within scope. Use 100,000 paired user draws and 97.5% intervals for both primary unfreezing comparisons. Also check whether unfreezing helps semantics more than the nonsemantic arm. Single-seed development screen with no epoch selection.

### Results for nine arms

Full unfreezing gave F 5 additional correct predictions, an accuracy gain of 0.551 points with 97.5% CI [−0.271, +1.654] and loss change −0.003135 [−0.005542, −0.001180]. Last-layer F maintained its correct count with loss change −0.000595 [−0.001105, −0.000201]. Full F versus A differed in loss change by +0.000017 with 95% CI [−0.000885, +0.000721]. In both unfrozen scopes F’s loss exceeded A and P, missing expansion criteria. This round fine-tunes from released weights. See TXT32 for random initialization.

Rows give Instant correct count, Instant loss, Curve loss, training seconds, logical reviews/s, evaluation seconds and total seconds. CPU FP32, one thread per process, three concurrent arms within each scope. Each arm saw 3 × 24,054 reviews and 27,999 supervised presentations. Frozen arms reuse predictions across epochs for matching batches, counting cache hits in throughput. Separate preparation took 2.717 seconds, excluding existing Qwen and behavioral cache construction and separate scoring.

- [frozen_A](../../artifacts/text-pilot/txt33/frozen_A.json) 725/908, 0.398622, 0.410149, 35.162, 2052.291, 11.946, 47.930.
- [frozen_F](../../artifacts/text-pilot/txt33/frozen_F.json) 720/908, 0.401546, 0.410656, 35.103, 2055.736, 11.927, 47.853.
- [frozen_P](../../artifacts/text-pilot/txt33/frozen_P.json) 728/908, 0.397177, 0.414514, 34.971, 2063.472, 11.909, 47.714.
- [last_A](../../artifacts/text-pilot/txt33/last_A.json) 727/908, 0.397893, 0.409200, 92.406, 780.920, 10.347, 103.673.
- [last_F](../../artifacts/text-pilot/txt33/last_F.json) 720/908, 0.400951, 0.409699, 92.632, 779.020, 10.377, 103.927.
- [last_P](../../artifacts/text-pilot/txt33/last_P.json) 727/908, 0.396275, 0.414445, 92.361, 781.306, 10.312, 103.614.
- [full_A](../../artifacts/text-pilot/txt33/full_A.json) 725/908, 0.395470, 0.407690, 174.486, 413.569, 9.690, 185.747.
- [full_F](../../artifacts/text-pilot/txt33/full_F.json) 725/908, 0.398411, 0.407712, 175.872, 410.310, 9.500, 186.940.
- [full_P](../../artifacts/text-pilot/txt33/full_P.json) 722/908, 0.393735, 0.413599, 176.255, 409.419, 9.468, 187.240.

[Paired scoring and weight checks](../../artifacts/text-pilot/txt33/metrics.json) verified labels and update scope. Frozen, last-layer and full changed 0, 98 and 354 backbone tensors and opened 0, 90,287 and 331,511 backbone parameters plus 3,554 readout parameters. Spot checks found initial predictions within 1.20e−7 of the cache. Masking current answers left predictions unchanged. Each arm’s JSON source field identifies its snapshot.

### Post hoc diagnostics

[Batching controls](../../artifacts/text-pilot/txt33/batching.json) use frozen predictions, seeds 2041–2052 and P’s fixed 2041 permutation. Per seed and arm train with intact four-user groups, random mixtures matching each step’s sample count and random batches of 256, giving 41, 41 and 37 steps per epoch. Score 108 fits at epochs three and eight of eight, totaling 8,063,712 cached target presentations, 34,272 updates, 13.808 seconds for fitting and prediction and 16.004 seconds overall.

Changing only within-batch composition raised three-epoch F mean accuracy from 79.304% to 80.231%. All 12 seeds improved, with paired-user 95% CI [−0.448, +2.279] points. Loss fell from 0.407637 to 0.393988 with difference CI [−0.025500, −0.002644]. At eight epochs mixed F scored 80.553% with loss 0.391263 and intact-user F scored 79.268% with loss 0.413138. Mixed F’s eight-epoch loss differences against A and P were −0.004889 [−0.009176, −0.000094] and −0.004429 [−0.008869, +0.000475]. The same 55 users recur throughout, so seed agreement cannot replace validation on other users.

TXT34 pending. Pretrain the readout on mixed events, lower its learning rate and fine-tune jointly in user chronology. Retain identically pretrained frozen controls and A/F/P to test whether joint training preserves mixed-batch gains. Offline research only.

<a id="txt34"></a>

## TXT34 · Joint fine-tuning after mixed-event pretraining

[Original evidence](../../artifacts/text-pilot/txt34/)

Reuse [TXT33](covariance.md#txt33) KARL fold 0 cache, released backbone, 75→32→32→2 dual-head residual readout and calibration. Train on warm families for 163 users in buckets 2/3/4 and evaluate bucket 0 cold families (55 users, 908 events, 224 failures). Exclude 38 and seal bucket 1. Seed 2041. A excludes semantics, F uses real Qwen relations and P permutes stems within partitions. Only relative relations enter the readout. Historical errors stay frozen. Qwen and the production prediction path remain unchanged.

Stage one uses cached training histories for 9,333 targets, shuffling targets while matching original user-batch sizes per step. AdamW at 0.002 for 8 epochs gives 328 steps and 74,664 cached target presentations. Check each arm against same-seed TXT33 mixed8 predictions before comparing two paths with identical starts for matching inputs. Stage two resets AdamW, sets readout rate 0.0002 and either freezes the backbone or fully fine-tunes at 0.00003. Replay chronologically in batches of 4 users with truncation 32 and separate clipping at 1. The 3 epochs total 123 steps, 72,162 raw review presentations and 27,999 supervised presentations. Score the final epoch. Both pretraining exposure and stage-two learning rate differ from TXT33.

Compare full F primarily with frozen F, then with full A and P. Report event-weighted 95% difference intervals over 100,000 paired user draws without multiplicity adjustment. This single-fold, single-seed development screen cannot establish generalization across users or a performance ceiling.

The [training entry point](#archived-source) (`txt34.py`) reuses [TXT33 replay](#archived-source) (`txt33.py`). [Scoring](#archived-source) (`score_txt34.py`) checks prediction order, users, labels, weight hashes and parameter changes. Run variants of `python -m scripts.text.txt34 full F` for frozen and full with A, F and P, then `python -m scripts.text.score_txt34`.

### Results

Real relations with full fine-tuning achieved the lowest Instant loss. The frozen backbone achieved the highest accuracy, with 4 more correct predictions than full. Unfreezing improved loss similarly for A and F, leaving enhanced semantic use unconfirmed. The two-stage approach still fell short of same-seed TXT31 fold 0 at 732/908, 0.387059.

Rows give Instant correct count, Curve loss and Instant loss. Training records add pretraining seconds, chronological training seconds, raw review presentations/s, evaluation seconds and total process seconds. CPU FP32 with six concurrent single-thread processes. Frozen arms reuse predictions across epochs, so throughput counts logical presentations. Total time includes initialization, cache loading and weight saving, excluding prior Qwen and behavioral cache construction and separate scoring.

- warm_A 725/908, 0.405669, 0.397051.
- [frozen_A](../../artifacts/text-pilot/txt34/frozen_A.json) 724/908, 0.405316, 0.396716, 0.889, 42.929, 1680.943, 14.707, 59.022.
- [full_A](../../artifacts/text-pilot/txt34/full_A.json) 724/908, 0.403029, 0.394798, 0.880, 188.838, 382.137, 10.042, 200.260.
- warm_F 728/908, 0.406581, 0.394374.
- [frozen_F](../../artifacts/text-pilot/txt34/frozen_F.json) 730/908, 0.404999, 0.393548, 0.895, 44.340, 1627.475, 14.791, 60.565.
- [full_F](../../artifacts/text-pilot/txt34/full_F.json) 726/908, 0.402472, 0.391488, 0.884, 189.425, 380.952, 10.045, 200.865.
- warm_P 724/908, 0.409101, 0.396792.
- [frozen_P](../../artifacts/text-pilot/txt34/frozen_P.json) 725/908, 0.408530, 0.397534, 0.903, 43.446, 1660.957, 15.103, 59.982.
- [full_P](../../artifacts/text-pilot/txt34/full_P.json) 725/908, 0.406370, 0.395555, 0.867, 189.010, 381.789, 10.089, 200.461.

Paired Instant differences give accuracy in percentage points then loss, with intervals in parentheses. interaction is F’s change on unfreezing minus A’s.

- full-frozen_F -0.440529 [-1.522843, +0.332781] -0.002060 [-0.004226, -0.000287].
- full_F-A +0.220264 [-0.654664, +1.156812] -0.003310 [-0.005607, -0.000744].
- full_F-P +0.110132 [-0.882353, +1.013514] -0.004067 [-0.006549, -0.001283].
- interaction -0.440529 [-1.016260, -0.090580] -0.000141 [-0.000547, +0.000272].

Training revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, dirty=True, [source snapshot](../../artifacts/sources/experiment-sources/900f9f8db63194571fc0ad121f644756f1aab516d6790a606be2e36241638dd7/source.zip). [Scoring and weight checks](../../artifacts/text-pilot/txt34/metrics.json).

<a id="txt35"></a>

## TXT35 · Fine-tuning RWKV with the TXT31 readout fixed

[Original evidence](../../artifacts/text-pilot/txt35/)

Reuse [TXT33](covariance.md#txt33) KARL fold 0 and released backbone. Train on 163 users from buckets 2/3/4 and evaluate 55 users from bucket 0 with 908 targets and 224 failures. Exclude 38 and seal bucket 1. Seed 2041. A excludes semantics, F uses real Qwen relations and P permutes stems within partitions. Only relative relations enter. Historical prediction errors and calibration stay fixed. Offline research only.

At the [training entry point](#archived-source) (`txt35.py`) run variants of `python -m scripts.text.txt35 F` for A, F and P. Following [TXT31](covariance.md#txt31), randomly mix 9,333 targets in batches of 256 with AdamW at 0.002 for 8 epochs, 296 steps and 74,664 cached target presentations. Compare both heads eventwise to same-seed TXT31 fold0.npz with tolerance 1e−6. These predictions are the control before fine-tuning.

Remove all 3,554 residual readout parameters from the optimizer and disable their gradients while retaining gradients to the backbone through live logits. Train native heads with the backbone. AdamW rate 3e−5, gradient clip 1, batches of 4 users, chronological replay and 32-step truncation. The 3 epochs total 123 steps, 72,162 raw review presentations and 27,999 supervised presentations. Stage-one batches and update counts and stage-two readout training differ from TXT34.

Run [scoring script](#archived-source) (`score_txt35.py`) via `python -m scripts.text.score_txt35`. Compare final F primarily to its own start and secondarily to matching A/P. Report event-weighted 95% intervals from 100,000 paired user draws without multiplicity adjustment. Reusing a development fold with one seed cannot establish cross-fold generalization.

### Measurements

Rows give Instant correct count, Curve loss and Instant loss. Fine-tuned arms add pretraining seconds, backbone training seconds, raw review presentations/s, evaluation seconds and total process seconds. CPU FP32 with three concurrent single-thread processes. Total time includes model initialization, cache loading and weight saving, excluding prior Qwen and behavioral cache construction and separate scoring.

- warm_A 728/908, 0.395198, 0.390068.
- [full_A](../../artifacts/text-pilot/txt35/full_A.json) 731/908, 0.394658, 0.388940, 0.709, 174.490, 413.559, 9.825, 185.644.
- warm_F 732/908, 0.394698, 0.387059.
- [full_F](../../artifacts/text-pilot/txt35/full_F.json) 727/908, 0.393408, 0.386178, 0.656, 171.400, 421.015, 10.190, 182.927.
- warm_P 720/908, 0.399218, 0.391563.
- [full_P](../../artifacts/text-pilot/txt35/full_P.json) 720/908, 0.398299, 0.390883, 0.690, 175.490, 411.202, 9.654, 186.467.

Paired Instant changes give accuracy in percentage points then loss. interaction is F’s fine-tuning change minus A’s.

- full-warm_F -0.550661 [-1.122449, +0.000000] -0.000881 [-0.003268, +0.001270].
- full-warm_A +0.330396 [-0.154565, +0.673077] -0.001129 [-0.003858, +0.001338].
- full-warm_P +0.000000 [-0.474687, +0.398406] -0.000680 [-0.003114, +0.001414].
- full_F-A -0.440529 [-1.278269, +0.619195] -0.002762 [-0.008189, +0.004014].
- full_F-P +0.770925 [-0.383142, +1.940299] -0.004705 [-0.010096, +0.001293].
- interaction -0.881057 [-1.593625, +0.000000] +0.000248 [-0.000347, +0.000915].

Training revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, dirty=True, [source snapshot](../../artifacts/sources/experiment-sources/814ad4479e7403ac665a70881de39a3044f59bc195788cadf87517cdcdecf924/source.zip). The backbone changed 354 tensors. Every readout tensor remained identical. [Scoring and weight checks](../../artifacts/text-pilot/txt35/metrics.json).

### Interpretation

Both F loss estimates improved, but the Instant interval spanned zero and gains did not exceed A’s. At fixed threshold 0.5 all 11 changed predictions across 7 users went from forgotten to recalled, with probabilities 0.4854–0.4984 before and 0.5007–0.5140 after fine-tuning. The 3 corrections and 8 new errors yielded 5 fewer correct predictions. This describes near-threshold events only and cannot establish overall miscalibration. Keep TXT31 as the accuracy baseline and avoid tuning the threshold on this fold.

<a id="txt36"></a>

## TXT36 · Out-of-fold intercept calibration and prediction ranking

[Original evidence](../../artifacts/text-pilot/txt36/)

### Comparison design

Following [TXT31](covariance.md#txt31) and [TXT35](covariance.md#txt35), fix the primary sample to KARL outer folds 2, 3 and 4 cold-family targets (139 users, 3,058 events). Separate outer fold 0 (55 users, 908 events), exclude 38 and seal bucket 1. A excludes semantics, F uses real relative Qwen relations and P permutes stems. 31 denotes predictions after readout training, 35 after backbone fine-tuning with the readout fixed, and c denotes calibration. Use only seed 2041. Compare Instant 35Fc against 35F, 31Fc and 31F and compare F with A/P at the same stage. Fix threshold 0.5.

Within each outer fold generate three-fold cross-predictions using only warm-family training users from the remaining three buckets. Start from the released backbone each time, refit existing calibration, train the readout and fine-tune the backbone on two buckets. Predict warm-family targets in the third out of fold. Two outer folds may share one two-bucket fit, but each uses predictions only from its own training users. Create separate permutation maps for both withheld buckets, freeze the model during evaluation and isolate user states. Outer evaluation users never influence fitting, intercepts or thresholds. Outer fold 0 reuses TXT35. All outer starts reuse TXT31 with same-seed prediction checks.

Fit a separate constant b per outer fold, model, input and head so mean sigmoid(logit(p)+b) on training users’ out-of-fold predictions matches observed correctness. Keep the slope fixed. Warm and cold families can differ, limiting intercept transfer. A constant shift preserves within-fold ranks but between-fold shifts affect pooled AUC. Count ties as half. Report event-weighted accuracy and loss with unadjusted 95% intervals from 100,000 paired user draws, excluding retraining variation. AUC has point estimates only. Repeated development-fold use makes results exploratory.

### Reproduction

The [batch entry point](#archived-source) invokes the [training script](#archived-source) (`txt36.py`). Then run [scoring](#archived-source) (`score_txt36.py`) via `python -m scripts.text.score_txt36`. CPU FP32 with up to six concurrent single-thread training processes. Train the readout in batches of 256 cached targets for eight epochs with AdamW 0.002. Freeze it and train the backbone in batches of four users with 32-step truncation for three epochs with AdamW 3e−5. Retain raw predictions, weights, training logs and source snapshots for each inner and outer fold.

### Results

Calibrated 31F reached the highest accuracy and uncalibrated 35F the lowest Instant loss. Calibrating 35F added two net correct predictions only in fold 3 and worsened pooled primary loss. In fold 0 the 35F intercept +0.004824 changed the count from 727→726, short of TXT31’s 732. Evidence does not support universal calibration. Uncalibrated 35F beat 35A, 35P and 31F on AUC in every primary fold. Its loss difference interval against 35P still included zero.

For the three primary folds, rows give Instant correct count, accuracy, loss, pooled AUC and Curve loss.

- 31A 2546/3058, 83.257%, 0.370963, 0.853742, 0.372169.
- 31Ac 2545/3058, 83.224%, 0.370396, 0.853731, 0.371973.
- 35A 2543/3058, 83.159%, 0.369646, 0.854732, 0.371807.
- 35Ac 2548/3058, 83.322%, 0.370011, 0.854713, 0.372374.
- 31F 2566/3058, 83.911%, 0.367490, 0.857485, 0.371611.
- 31Fc 2576/3058, 84.238%, 0.366312, 0.857872, 0.371027.
- 35F 2570/3058, 84.042%, 0.366054, 0.858075, 0.370751.
- 35Fc 2572/3058, 84.107%, 0.366433, 0.858198, 0.371134.
- 31P 2546/3058, 83.257%, 0.369898, 0.853974, 0.374750.
- 31Pc 2547/3058, 83.290%, 0.369441, 0.854078, 0.374536.
- 35P 2549/3058, 83.355%, 0.369306, 0.854624, 0.374317.
- 35Pc 2550/3058, 83.388%, 0.369407, 0.854606, 0.374861.

Paired differences give accuracy in percentage points and Instant loss.

- 35F-35A +0.882930 [+0.242887, +1.609199] -0.003592 [-0.007225, -0.000186].
- 35F-35P +0.686723 [+0.027321, +1.405846] -0.003252 [-0.006834, +0.000088].
- 35F-31F +0.130804 [-0.229662, +0.473187] -0.001436 [-0.002803, -0.000135].
- 31Fc-31F +0.327011 [+0.055554, +0.644769] -0.001178 [-0.002122, -0.000293].
- 35Fc-35F +0.065402 [-0.260945, +0.432325] +0.000380 [-0.000262, +0.000969].
- 35Fc-31Fc -0.130804 [-0.500772, +0.208768] +0.000121 [-0.000802, +0.001038].
- 35Fc-31F +0.196207 [-0.137742, +0.540736] -0.001056 [-0.002216, +0.000024].

Instant AUC by fold follows 31F, 35A, 35P and 35F order.

- Fold 0, 55 users, 908 events, 0.859803 / 0.858128 / 0.857835 / 0.860334. Correct predictions before and after 35F calibration were 727→726.
- Fold 2, 53 users, 1204 events, 0.832650 / 0.828581 / 0.828936 / 0.833021. Correct predictions before and after 35F calibration were 995→995.
- Fold 3, 49 users, 998 events, 0.859108 / 0.856897 / 0.855001 / 0.859604. Correct predictions before and after 35F calibration were 833→835.
- Fold 4, 37 users, 856 events, 0.886410 / 0.884339 / 0.884790 / 0.886658. Correct predictions before and after 35F calibration were 742→742.

### Training log

[Raw scores and timing breakdown](../../artifacts/text-pilot/txt36/metrics.json) include all intercepts, both heads by fold and paired differences. The 27 new runs totaled 1,523,448 readout target presentations and 6,096 steps, plus 1,541,754 backbone review presentations, 571,293 supervised presentations and 2,664 steps. Readout training including initial evaluation and saving took 23.999 process seconds. Backbone training took 4860.348 process seconds at 317.21 reviews per process second. Final evaluation took 390.350 process seconds. Runs totaled 5283.410 process seconds including initialization and weight saving. Concurrent wall time differs. Scoring took 3.187 seconds. Separate feature preparation by partition took 81.241 process seconds, excluding cache merging, prior Qwen and behavioral replay.

Training revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, dirty=True, [source](../../artifacts/sources/experiment-sources/9466e28c9ca444159506eb0831bb65f1db14a2a8d78727dacfb814288331480a/source.zip).

Training revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, dirty=True, [source](../../artifacts/sources/experiment-sources/a71a3bb4d8cdaabbc4931412f642f4e267c763f60a0b7e70838caf1845e74317/source.zip).

<a id="txt37"></a>

## TXT37 · Multi-seed verification of fine-tuning with a fixed readout

[Original evidence](../../artifacts/text-pilot/txt37/)

Reuse [TXT35](covariance.md#txt35) without an out-of-fold intercept. Evaluate KARL primary folds 2, 3 and 4 on cold-family targets only (139 users, 3,058 events and 654 failures). Train each fold on warm families from the other three development buckets. Seal bucket 1 and exclude 38. A excludes semantics, F combines Qwen similarity with historical behavior and P independently permutes stems in training and evaluation. No absolute semantics enter the backbone. Production remains unchanged.

Reuse 9 [TXT36](covariance.md#txt36) runs at seed 2041 and add 9 each for 2042 and 2043. Pair arms by using each seed for initial readout weights, event mixing, backbone user batches and P permutations. Check every pretrained readout against both TXT31 heads for the same seed within 1e−6. Start from the released backbone. Mix 256 cached targets per batch and train the readout for 8 epochs with AdamW 0.002. Freeze the readout and fine-tune the active backbone chronologically in batches of 4 users with 32-step truncation for 3 epochs using AdamW 3e−5. Score the final epoch. CPU FP32 with up to six concurrent single-thread processes.

Pool three folds per seed and average the three sets of metrics without ensembling probabilities. Compare Instant F primarily to A and P at threshold 0.5. Resample paired users 100,000 times for accuracy and loss and 10,000 times for AUC. Score positive/negative pairs, count ties as half and give both classes from a user the same sample multiplicity. For each metric report Bonferroni 97.5% intervals for the two controls, without adjustment across metrics or repeated development use. Seeds share users. Intervals reflect user sampling alone and cannot cover all retraining uncertainty.

Run the [batch script](#archived-source) and [scoring script](#archived-source) (`score_txt37.py`) via `bash scripts/text/run.sh txt37` and `python -m scripts.text.score_txt37`. See the training entry point [txt37.py](#archived-source) (`txt37.py`).

### Results

After pooling folds per seed, F beat A and P on all three Instant metrics for each seed. Across 9 seed-fold combinations F won every loss and AUC comparison. Accuracy against A had 8 wins and 1 loss, and against P 7 wins, 1 tie and 1 loss. Seed 2043 fold 2 had 2 fewer correct predictions than A. Training users overlap across folds and evaluation users across seeds, so these cannot count as nine independent validations.

Rows give mean Instant accuracy, loss, AUC and Curve loss.

- A 83.4532%, 0.369174, 0.855011, 0.371692.
- F 84.0310%, 0.365683, 0.858137, 0.371010.
- P 83.3442%, 0.369217, 0.854828, 0.373919.

Correct counts for each seed follow A, F and P order, each out of 3,058.

- 2041 2543 / 2570 / 2549.
- 2042 2555 / 2570 / 2545.
- 2043 2558 / 2569 / 2552.

Instant differences and 97.5% intervals give accuracy in percentage points, loss and AUC.

- F−A +0.577720 [-0.075931, +1.367366] -0.003490 [-0.007380, +0.000060] +0.003127 [+0.000078, +0.007131].
- F−P +0.686723 [+0.052859, +1.430214] -0.003533 [-0.007344, -0.000062] +0.003309 [+0.000324, +0.007109].

Against A only the adjusted AUC interval excluded zero, with a lower bound near zero. Against P all three excluded zero. Initial matrix multiplication raised runtime warnings. After switching to direct sums and einsum, rerunning with warnings treated as errors changed all AUC endpoints for both heads by less than 1e−12. Relative relations warrant continued ranking research on this development set. Accuracy gains for new users remain unconfirmed.

### Run log

[Raw scores and per-arm timings](../../artifacts/text-pilot/txt37/metrics.json) retain training JSON paths and exclude reused 2041 costs. The 18 new runs used 1,299,456 readout target presentations and 5,184 steps in 14.746 process seconds including initial evaluation. The backbone used 1,325,268 reviews, 487,296 supervised presentations and 2,286 steps in 3663.789 process seconds, averaging 361.72 reviews per process second. Final evaluation took 192.817 process seconds. Including initialization, loading and saving, process time totaled 3877.370 seconds. Concurrent wall time differs. Separately, preparation took 27.282 seconds and scoring 2.292 seconds, excluding prior Qwen and behavioral replay construction.

Training revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, dirty=True, [source](../../artifacts/sources/experiment-sources/6ec875ae2e068c64966843985562e384e0c25538a5b5464a32db3795eaa857f0/source.zip).

Training revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, dirty=True, [source](../../artifacts/sources/experiment-sources/b152e799b5f9d6c8fb55b0c137354b538d5a99878d28f0da997ad3502185b460/source.zip).

<a id="txt38"></a>

## TXT38 · Exposure to similar cards and response pairing

[Original evidence](../../artifacts/text-pilot/txt38/)

Follow [TXT37](covariance.md#txt37) without an out-of-fold intercept. Reuse 18 A/F runs and add 27 C/D/G runs. Evaluate cold-family targets separately in KARL primary folds 2, 3 and 4, training on warm families from the other three development buckets. Evaluation totals 139 users, 3,058 events and 654 failures. Exclude 38 and seal bucket 1. Pair seeds 2041, 2042 and 2043 within fold. Leave production unchanged.

### Inputs and research question

Use the same 75-dimensional readout input throughout. Arms share global behavior, timing, backbone predictions, event counts and mean accuracy per history view. Split first and repeat events and consider all prior history, before the target card’s previous review, and between that review and now. Exclude same-family, simultaneous and future events. Retain [TXT31 feature definitions](covariance.md#txt31).

- A uses only shared information.
- C adds similarity mean, standard deviation, maximum and two weighted means. It measures historical exposure without directly testing whether seeing similar cards improves memory.
- D adds similarity–response covariance and two similarity-weighted correctness rates minus the view’s mean accuracy. Computing these requires similarity, but the readout receives no similarity distribution directly.
- F combines C and D.
- G permutes similarities within each query’s eligible history separately for first/repeat events and before, after or exactly at the previous review boundary. It preserves exposure distributions and original behavior. Singleton or homogeneous groups can remain unchanged. This tests the predictive value of specific pairings without distinguishing knowledge transfer from shared difficulty or other mechanisms.

Primary comparisons are C−A, D−A and F−G. Secondary comparisons are D−C, F−D, F−C and G−C. Pool folds per seed then average metrics without ensembling probabilities. Use 100,000 paired user draws for accuracy and LogLoss and 20,000 for AUC, counting ties as half. Report 98.33% intervals per metric for the three primary contrasts and exploratory 95% intervals for secondary contrasts. Threshold 0.5. Users recur across seeds and training folds overlap, so the nine combinations are dependent. Repeated development use leaves model selection and retraining uncertainty outside the intervals.

### Training and verification

The [batch script](#archived-source) calls the [training entry point](#archived-source) (`txt38.py`). Then run [scoring](#archived-source) (`score_txt38.py`) via `python -m scripts.text.score_txt38`. CPU FP32 with up to six single-thread processes. Shuffle cached targets and train the readout in batches of 256 for 8 epochs with AdamW 0.002. Check each matching TXT31 prediction by seed, freeze the readout and fine-tune the active backbone from release for 3 epochs, replaying chronologically in batches of 4 users with 32-step truncation and AdamW 3e−5. Check users, labels, initial backbone hash, original calibration, readout freezing and final updates across controls. Inputs comprise only relative relations and behavior, excluding absolute text vectors.

### Results

F−G gives the clearest evidence. Preserving exposure statistics while shuffling pairings worsened accuracy, loss and AUC across all nine combinations. All three adjusted intervals excluded zero. C−A showed no consistent gains. D−A improved all three metrics across nine combinations but adjusted intervals still covered zero. F−D also showed no reliable added value from exposure statistics. Prioritize modeling which related cards received correct or incorrect answers. Causal effects between cards and equivalence of D and F remain unresolved.

Rows give mean Instant accuracy, loss, AUC and Curve loss.

- A 83.4532%, 0.369174, 0.855011, 0.371692.
- C 83.3224%, 0.369154, 0.854833, 0.374140.
- D 83.9547%, 0.365870, 0.858158, 0.369041.
- F 84.0310%, 0.365683, 0.858137, 0.371010.
- G 83.2570%, 0.369627, 0.854551, 0.374731.

Differences and intervals give accuracy in percentage points, loss and AUC. The first three rows use 98.33% and the rest 95%.

- C−A -0.130804 [-0.456292, +0.188080] -0.000020 [-0.000860, +0.000897] -0.000177 [-0.001095, +0.000628].
- D−A +0.501417 [-0.213579, +1.380111] -0.003303 [-0.007632, +0.000557] +0.003147 [-0.000002, +0.007417].
- F−G +0.773926 [+0.103818, +1.619048] -0.003944 [-0.008146, -0.000323] +0.003586 [+0.000557, +0.007838].
- D−C +0.632221 [+0.033411, +1.314219] -0.003284 [-0.006850, -0.000077] +0.003325 [+0.000713, +0.006803].
- F−D +0.076303 [-0.105597, +0.261252] -0.000187 [-0.000773, +0.000430] -0.000021 [-0.000618, +0.000547].
- F−C +0.708524 [+0.159163, +1.354029] -0.003471 [-0.006810, -0.000449] +0.003304 [+0.000813, +0.006644].
- G−C -0.065402 [-0.265279, +0.124891] +0.000473 [-0.000027, +0.001041] -0.000282 [-0.000796, +0.000161].

### Run log

[Scores by fold and training file paths](../../artifacts/text-pilot/txt38/metrics.json). New readout runs used 1,949,184 cached target presentations and 7,776 steps, taking 21.460 process seconds including initial verification and checkpoint saving. The backbone used 1,987,902 review presentations, 730,944 supervised presentations and 3,429 steps in 5551.227 process seconds, averaging 358.10 reviews per process second. Final evaluation took 311.780 process seconds. Initialization, cache loading, training, weight saving and evaluation totaled 5893.303 process seconds. Concurrent wall time differs. Separately, preparation took 41.765 seconds and scoring 8.908 seconds, excluding prior Qwen, behavioral replay and A/F training.

Training revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, dirty=True, [source](../../artifacts/sources/experiment-sources/4744bcc6187b1285e5afd9a2aa53f92742fa5d102effad2c988536310e880421/source.zip).

Training revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, dirty=True, [source](../../artifacts/sources/experiment-sources/7f32c83de48d6c4030e9cbe1a9e2c1e0fb3a92d5dbc3808aeddc81398bcdd443/source.zip).

<a id="txt39"></a>

## TXT39 · Responses and prediction residuals on related cards

[Original evidence](../../artifacts/text-pilot/txt39/)

### Research question

Retain [TXT38](covariance.md#txt38) KARL development folds 2, 3 and 4 with 139 users, 3,058 cold-family targets and 654 failures. Train on warm families from the other three development buckets. Exclude 38 and seal bucket 1. Pair seeds 2041, 2042 and 2043. Reuse nine D runs and add nine runs each for three new inputs. All share behavioral history, global errors, pre-query predictions, review intervals, exposure counts and correctness rates by view. Only relative relations enter, without absolute semantics.

- D retains TXT38 related responses, modeled with similarity–response covariance and two weighted correctness differences.
- R replaces these responses with observed historical answers minus the frozen released model’s Instant correctness probability at that time. This R is unrelated to the legacy TXT31 reference.
- J retains D and adds R in previously zeroed exposure-distribution slots.
- H retains D and permutes similarity only on the new residual branch. Split by query, user, first/repeat and before, after or exactly at the previous target review. This control also changes correlations between residuals and existing response signals.

Each branch excludes simultaneous, future and same-family events. Split first and repeat records across full history, before the target’s previous review and between reviews. Multiply covariance by 64 before asinh. For inverse temperatures 4 and 16 subtract the group mean from the softmax-weighted mean and multiply by 4. Residuals can be negative. The difference between raw responses and residuals contains model predictions, so any joint gain cannot be attributed solely to unexpected forgetting. First-presentation predictions remain limited by the released model’s scope.

### Reproduction and interpretation

First run [replay](#archived-source) (`replay_txt39.py`) via `python -m scripts.text.replay_txt39`. The released model masks current answer features at query time and replays chronologically. Warm and cold histories have 32,560 and 47,678 potentially overlapping events. All 30,341 existing repeat reviews matched the cache exactly. Then run [batch training](#archived-source) via `bash scripts/text/run.sh txt39` and [scoring](#archived-source) (`score_txt39.py`) via `python -m scripts.text.score_txt39`. See [txt39.py](#archived-source) (`txt39.py`) for inputs.

Retain a 75-dimensional readout. Randomly mix batches of 256 cached targets for 8 epochs with AdamW 0.002. Freeze the readout and fine-tune the released backbone chronologically in batches of 4 users with 32-step truncation for 3 epochs using AdamW 3e−5. CPU FP32 with up to six concurrent single-thread processes. Score the final epoch without an out-of-fold intercept.

Compare R−D, J−D and J−H. Pool three folds per seed and average metrics without ensembling probabilities. Fix threshold 0.5. Resample paired users 100,000 times for accuracy and loss and 20,000 times for AUC. Report 98.33% intervals per metric for the three primary comparisons. J−R and H−D are secondary with 95% intervals. Repeated development use leaves retraining and model selection variation outside these intervals.

### Results and interpretation

R had the best mean Instant loss and AUC estimates but slightly lower accuracy than D. R beat D on loss in just four of nine combinations. J beat D seven times but lowered average loss by only 0.000049. All adjusted intervals for three metrics and three primary comparisons included zero. H reached the highest accuracy and worst loss, insufficient to favor permutation. Retain raw related responses and leave residuals off by default. Different windows, models or samples could still benefit.

Rows give Instant accuracy, loss, AUC and Curve loss.

- D 83.9547%, 0.365870, 0.858158, 0.369041.
- R 83.9329%, 0.365680, 0.858371, 0.369162.
- J 83.9111%, 0.365822, 0.858132, 0.369331.
- H 83.9874%, 0.366287, 0.857850, 0.369855.

Three-seed mean Instant loss follows D, R, J and H order.

- Fold 2, 0.386157 / 0.385385 / 0.385642 / 0.385706.
- Fold 3, 0.385579 / 0.385485 / 0.385481 / 0.386822.
- Fold 4, 0.314357 / 0.314872 / 0.315022 / 0.315030.

Differences give accuracy in percentage points, loss and AUC. The first three rows use 98.33% intervals and the last two use 95% intervals.

- R−D -0.021801 [-0.239234, +0.186284] -0.000191 [-0.001008, +0.000624] +0.000213 [-0.000535, +0.000928].
- J−D -0.043601 [-0.237952, +0.130832] -0.000049 [-0.000541, +0.000447] -0.000026 [-0.000520, +0.000451].
- J−H -0.076303 [-0.313919, +0.123765] -0.000465 [-0.001303, +0.000279] +0.000282 [-0.000359, +0.001030].
- J−R -0.021801 [-0.181683, +0.135122] +0.000142 [-0.000385, +0.000650] -0.000240 [-0.000687, +0.000252].
- H−D +0.032701 [-0.090213, +0.170255] +0.000416 [-0.000197, +0.001108] -0.000308 [-0.000912, +0.000205].

### Run log

[Replay log](../../artifacts/text-pilot/txt39/replay.json), 63.286 seconds. [Scores by fold and training file paths](../../artifacts/text-pilot/txt39/metrics.json). New readout runs used 1,949,184 cached target presentations and 7,776 steps, taking 28.316 process seconds including initial checkpoint saving. The backbone used 1,987,902 review presentations, 730,944 supervised presentations and 3,429 steps in 6221.122 process seconds, averaging 319.54 reviews per process second. Final evaluation took 329.913 process seconds. Initialization, cache loading, training, weight saving and evaluation totaled 6588.843 process seconds. Concurrent wall time differs. Separately, feature preparation took 61.056 process seconds and scoring 6.033 seconds, excluding prior Qwen and D training.

Training revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, dirty=True, [source](../../artifacts/sources/experiment-sources/2aea0cb860eb48c5458dfa06d0cfc5b86a20c65fbb0dc59d7b838d032b2cce59/source.zip).

Training revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, dirty=True, [source](../../artifacts/sources/experiment-sources/b9b7e65881bd03991faeedd740ac7e8e2bc7b081fc2d4fc243209f62fde532a4/source.zip).

<a id="txt40"></a>

## TXT40 · Associative signals from first and repeat responses

[Original evidence](../../artifacts/text-pilot/txt40/)

### Design

Retain [TXT38](covariance.md#txt38) KARL primary folds 2, 3 and 4, evaluating 139 users, 3,058 cold-family targets and 654 failures. Train each fold on warm families from the other three development buckets, exclude 38 and seal bucket 1. Pair seeds 2041, 2042 and 2043. Reuse nine runs each for [TXT37](covariance.md#txt37) nonsemantic A and TXT38 dual-channel D. Add nine each for I and R.

Group earlier events on other cards. All evaluation targets are repeat reviews. I retains only the first observed response to each card in the user’s retained sequence. R retains only later responses. R here denotes repeat reviews, distinct from TXT39 residuals. Sequence checks verified that zero intervals coincide exactly with first card appearances. Learning before the record began is unobserved, so initial knowledge acquisition cannot be dated.

The four arms share backbone inputs, behavioral statistics, history counts and correctness rates. Toggle only covariance between Qwen similarity and historical responses and two weighted correctness differences. Consider all earlier history, before the last target review and between reviews. Exclude same-family, simultaneous and future events. No absolute semantic vectors enter. Production remains unchanged.

[History coverage](../../artifacts/text-pilot/txt40/coverage.json) is measured per target event. Median eligible first and repeat counts were 193 and 184. Histories included both correct and incorrect responses for 2,919 and 2,943 targets respectively, with 2,807 qualifying for both. Coverage cannot replace paired predictive comparisons.

### Evaluation and reproduction

Primary comparisons I−A, R−A and I−R use 98.33% intervals across three contrasts per metric. Secondary D−I and D−R use 95% intervals. Pool folds per seed and average metrics. Accuracy threshold 0.5. Use 100,000 paired user draws for accuracy and loss and 20,000 for AUC, counting ties as half. Shared users across seeds create overlap among the nine combinations. Intervals exclude training and model selection uncertainty.

Run the [batch script](#archived-source), [coverage check](#archived-source) (`coverage_txt40.py`) and [scoring script](#archived-source) (`score_txt40.py`) via `bash scripts/text/run.sh txt40`, `python -m scripts.text.coverage_txt40` and `python -m scripts.text.score_txt40`. [Feature masking](#archived-source) (`txt40.py`) uses TXT38’s 75-dimensional input. CPU FP32 with up to six concurrent single-thread processes. Train the readout with AdamW 0.002 in mixed batches of 256 cached targets for 8 epochs. Freeze it and fine-tune the released backbone chronologically in batches of 4 users with 32-step truncation using AdamW 3e−5 for 3 epochs. Score the final epoch without an out-of-fold intercept.

### Results and interpretation

D led on all three means. R beat A on loss and AUC in all nine combinations and accuracy in seven. I beat A eight times on loss but only three on accuracy. All three primary adjusted intervals included zero, leaving R’s superiority over I unconfirmed. In secondary comparisons D beat I nine times on each metric and R six times on each, with all D versus R intervals including zero. Retain both channels and next study repeat response timing. These results cannot attribute the two signals separately to prior knowledge and learning.

Rows give Instant accuracy, loss, AUC and Curve loss.

- A 83.4532%, 0.369174, 0.855011, 0.371692.
- I 83.4205%, 0.367402, 0.856928, 0.370414.
- R 83.8129%, 0.366863, 0.857093, 0.369584.
- D 83.9547%, 0.365870, 0.858158, 0.369041.

Differences give accuracy in percentage points, loss and AUC. The first three rows use 98.33% intervals and the last two use 95% intervals.

- I−A -0.032701 [-0.529835, +0.467343] -0.001772 [-0.005033, +0.001402] +0.001917 [-0.000693, +0.004903].
- R−A +0.359712 [-0.232070, +1.215683] -0.002311 [-0.005574, +0.000171] +0.002083 [-0.000021, +0.005324].
- I−R -0.392413 [-1.269222, +0.329066] +0.000539 [-0.002549, +0.004080] -0.000166 [-0.003242, +0.002434].
- D−I +0.534118 [+0.098911, +1.100962] -0.001532 [-0.003361, -0.000069] +0.001230 [-0.000014, +0.003013].
- D−R +0.141705 [-0.245765, +0.567473] -0.000992 [-0.003051, +0.001028] +0.001065 [-0.000593, +0.002890].

### Run log

[Scores by fold and training file paths](../../artifacts/text-pilot/txt40/metrics.json). New readout runs used 1,299,456 cached target presentations and 5,184 steps, taking 15.633 process seconds including initial checkpoint saving. The backbone used 1,325,268 review presentations, 487,296 supervised presentations and 2,286 steps in 3744.536 process seconds, averaging 353.92 reviews per process second. Final evaluation took 201.720 process seconds. Initialization, cache loading, training, weight saving and evaluation totaled 3967.627 process seconds. Concurrent wall time differs. Separately, feature preparation took 37.583 process seconds and scoring 6.114 seconds, excluding prior Qwen, behavioral caches and A/D training.

Training revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, dirty=True, [source](../../artifacts/sources/experiment-sources/4212daed194e364b1282354f7d2724759e91ca4563040adf37a2d5dcb842de70/source.zip).

Training revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, dirty=True, [source](../../artifacts/sources/experiment-sources/930589b5f6762a59dd5dca1c78de25ffc4acd33d194c4750669a4d80ef822f97/source.zip).

<a id="txt41"></a>

## TXT41 · Related responses before and after the last review

[Original evidence](../../artifacts/text-pilot/txt41/)

### Design

Retain [TXT40](covariance.md#txt40) KARL primary folds 2, 3 and 4. Each trains on warm families from the other three development buckets. Evaluation covers 139 users, 3,058 cold-family targets and 654 failures. Exclude 38 and seal bucket 1. Seeds 2041, 2042 and 2043. Reuse 18 runs and add 18. Two reviews of the current target card define the time boundaries for grouping repeat responses on other cards.

- I retains TXT40 first-response associations and disables repeat associations.
- B adds to I related repeat responses strictly before the target card’s previous review.
- M adds to I related repeat responses strictly between the previous and current reviews.
- D retains [TXT38](covariance.md#txt38) complete first and repeat associations across full history, before the previous review and between reviews.

B and M use [TXT31](covariance.md#txt31) covariance and two weighted correctness differences computed separately for their respective periods. Write each period’s three values to the full-history repeat slot and clear the two remaining repeat slots to match parameter positions. First associations, counts and ordinary correctness by period, global behavior and history visible to the backbone remain unchanged. This compares incremental information from similarity–response pairings. D adds full-history aggregation, so aggregation itself may explain differences from single-period arms. Every view excludes same-family, simultaneous and future events.

[Coverage statistics](../../artifacts/text-pilot/txt41/coverage.json) show 2,824 targets with other-card repeats before the previous review and 3,034 with intervening records. Median counts were 73 and 53. No eligible event coincided with the previous review timestamp. Both successes and failures occurred for 2,534 and 2,598 targets respectively. The intersection of 2,190 events is descriptive only, without matching history length, similarity or review interval.

### Evaluation and reproduction

Primary comparisons B−I, M−I and M−B use 98.33% intervals across three contrasts per metric. Secondary D−B and D−M use 95% intervals. Pool folds per seed then average metrics without ensembling probabilities. Resample paired users 100,000 times for accuracy and loss and 20,000 times for AUC. Threshold 0.5. Seeds share users and development folds have been explored repeatedly. Intervals omit retraining and model selection variation.

[Input implementation](#archived-source) (`txt41.py`) uses a 75-dimensional readout. Randomly mix 256 cached targets per batch and train with AdamW 0.002 for 8 epochs. Lock the readout and fine-tune the released backbone chronologically in batches of 4 users with 32-step truncation using AdamW 3e−5 for 3 epochs. Score the final epoch without an out-of-fold intercept. CPU FP32 with up to six concurrent single-thread processes. Run [batch training](#archived-source) via `bash scripts/text/run.sh txt41`, then use project Python for [coverage](#archived-source) (`coverage_txt41.py`) `-m scripts.text.coverage_txt41`, [primary scoring](#archived-source) (`score_txt41.py`) `-m scripts.text.score_txt41` and [intersection checks](#archived-source) (`support_txt41.py`) `-m scripts.text.support_txt41` in order.

### Results and interpretation

M beat B on Instant loss across all nine combinations, accuracy seven times and AUC eight times. M beat I nine times on both loss and AUC. B’s mean loss barely changed from I. Adjusted intervals for all three primary comparisons included zero and the nine combinations are dependent. Full D led on average, with loss only 0.000059 below M. The secondary interval included zero, which cannot establish equivalence.

Prioritize associations between reviews. Recent events naturally concentrate in that period. The experiment cannot separate general recency effects from the target card’s review boundary or show that reviewing similar cards caused changes in target memory. Keep full D as reference.

Rows give mean Instant accuracy, loss, AUC and Curve loss.

- I 83.4205%, 0.367402, 0.856928, 0.370414.
- B 83.5077%, 0.367423, 0.856977, 0.370641.
- M 83.8020%, 0.365929, 0.858072, 0.368961.
- D 83.9547%, 0.365870, 0.858158, 0.369041.

Differences give accuracy in percentage points, loss and AUC. The first three rows use 98.33% intervals and the last two use 95% intervals.

- B−I +0.087203 [-0.068470, +0.252446] +0.000021 [-0.000606, +0.000646] +0.000049 [-0.000431, +0.000630].
- M−I +0.381513 [-0.023763, +0.881410] -0.001473 [-0.003268, +0.000059] +0.001144 [-0.000132, +0.002884].
- M−B +0.294310 [-0.075094, +0.728843] -0.001494 [-0.003242, +0.000074] +0.001095 [-0.000198, +0.002669].
- D−B +0.446915 [+0.042571, +0.960680] -0.001553 [-0.003181, -0.000211] +0.001181 [+0.000106, +0.002722].
- D−M +0.152605 [-0.048310, +0.398896] -0.000059 [-0.000770, +0.000567] +0.000086 [-0.000497, +0.000816].

The [intersection check](../../artifacts/text-pilot/txt41/support.json) covered 85 users and 2190 events. Instant loss in I, B, M, D order was 0.386819 / 0.386961 / 0.385650 / 0.385880. M retained its advantage over B.

### Run log

[Scores by fold and training file paths](../../artifacts/text-pilot/txt41/metrics.json). New readout runs used 1,299,456 cached target presentations and 5,184 steps, taking 12.521 process seconds including initial checkpoint saving. The backbone used 1,325,268 review presentations, 487,296 supervised presentations and 2,286 steps in 3440.049 process seconds, averaging 385.25 reviews per process second. Final evaluation took 170.714 process seconds. Initialization, cache loading, training, weight saving and evaluation totaled 3628.361 process seconds. Concurrent wall time differs. Separately, feature preparation took 35.827 process seconds and primary scoring 6.018 seconds, excluding coverage and intersection checks, prior Qwen, behavioral caches and I/D training.

Training revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, dirty=True, [source](../../artifacts/sources/experiment-sources/19c93807b6721cb3f30c3869ea4c2f800f1c503f4f2541eff46e5159cc5cdec9/source.zip).

Training revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, dirty=True, [source](../../artifacts/sources/experiment-sources/2c1ef312762ebf4548f28749d8c98ec09f566dc35de259be5e9df21b780aa77e/source.zip).

<a id="txt42"></a>

## TXT42 · Actual review boundaries and recent windows

[Original evidence](../../artifacts/text-pilot/txt42/)

### Question and controls

Retain [TXT41](covariance.md#txt41) primary folds 2, 3 and 4. KARL evaluation covers 139 users, 3,058 cold-family targets and 654 failures. Each fold trains on warm families from the remaining three development buckets. Exclude 38 and seal bucket 1. Pair seeds 2041, 2042 and 2043. Add nine runs each for K, S and L and reuse nine each for M, I and D. Production remains unchanged.

Arms retain identical first-response associations, global behavior, baseline predictions, target intervals and ordinary counts and accuracy split by true review boundaries. Primary comparisons change only three repeat-response similarity statistics in matching input positions. They identify useful association windows but cannot determine whether removing review boundaries entirely preserves performance.

- M follows TXT41, strictly between the target card’s previous and current reviews.
- K uses the fold’s median actual training target interval. Folds 2, 3 and 4 give 86,377, 95,162 and 94,683 seconds from 8,453, 8,999 and 9,620 training intervals.
- S independently samples with replacement for each target from the fold’s empirical training interval distribution. Training and evaluation random streams are independent and exclude the evaluation user distribution. This matches the training marginal distribution without guaranteeing equal window lengths per user or evaluation set.
- L computes one set of statistics over all eligible history.
- Secondary control I uses first associations alone. D combines full history and two segments split at the true boundary, giving it two additional sets of statistics. Report it separately.

Windows end at the current review and exclude both endpoints. After excluding same-family, simultaneous, future and first events, recompute similarity–response covariance and two softmax-weighted correctness rates minus ordinary correctness within the window. All three values are zero for empty windows. No absolute semantic vectors enter.

### Protocol and reproduction

Primary comparisons M−K, M−S and M−L use 98.33% intervals for the three contrasts per metric. K−I, S−I, L−I and D−L use exploratory 95% intervals. Pool folds per seed and average metrics. Accuracy threshold 0.5. Use 100,000 paired user draws for accuracy and loss and 20,000 for AUC. Seeds reuse users. Intervals omit uncertainty from repeated development-fold use, training randomness and model selection.

[Input construction](#archived-source) (`txt42.py`) uses a 75-dimensional readout. CPU FP32 with up to six concurrent single-thread processes. Train the readout with AdamW 0.002 on mixed batches of 256 cached targets for 8 epochs. Freeze it and fine-tune the released backbone chronologically using AdamW 3e−5 for 3 epochs in batches of 4 users with 32-step truncation. Score the final epoch without an out-of-fold intercept. Run the [batch script](#archived-source) via `bash scripts/text/run.sh txt42` and [scoring script](#archived-source) (`score_txt42.py`) via `python -m scripts.text.score_txt42`.

### Results and interpretation

Among four single windows M had the lowest mean Instant loss and L the highest accuracy and AUC. M’s loss differed from L by only −0.000026 and won four of nine combinations. M beat K and S six and eight times on loss. All adjusted intervals for three primary comparisons included zero. Fold 2 favored true intervals, fold 3 nearly tied M and L and fold 4 favored full history. Neither consistent extra value of actual boundaries nor equivalence across windows was established.

In secondary comparisons L improved accuracy, loss and AUC over I across all nine combinations. D showed no consistent gains over L. Taken with TXT41, weak performance of earlier records alone does not imply a need to exclude them. Keep L as the single-window baseline and defer per-card resets for repeat associations.

[Coverage statistics](../../artifacts/text-pilot/txt42/coverage.json) show median eligible counts of 53, 44 and 184 for M, K and L and 30, 28 and 32.5 for S’s three seeds. Windows included both correct and incorrect historical responses for 2,598, 2,657 and 2,943 targets for M, K and L and 2,413 to 2,476 for S. Different history volumes and S’s added random noise prevent attributing all differences to boundaries.

Rows give Instant accuracy, loss, AUC and Curve loss.

- I 83.4205%, 0.367402, 0.856928, 0.370414.
- M 83.8020%, 0.365929, 0.858072, 0.368961.
- K 83.8675%, 0.366650, 0.857716, 0.369748.
- S 83.7911%, 0.366900, 0.857595, 0.370008.
- L 83.9656%, 0.365955, 0.858167, 0.369050.
- D 83.9547%, 0.365870, 0.858158, 0.369041.

Three-seed mean Instant loss follows M, K, S and L order.

- Fold 2, 0.385796 / 0.387418 / 0.387390 / 0.386781.
- Fold 3, 0.385719 / 0.386573 / 0.386644 / 0.385707.
- Fold 4, 0.314912 / 0.314212 / 0.315061 / 0.313635.

Differences give accuracy in percentage points, loss and AUC. The first three rows use 98.33% intervals and the last four use 95% intervals.

- M−K -0.065402 [-0.440529, +0.257102] -0.000721 [-0.002096, +0.000717] +0.000356 [-0.000937, +0.001623].
- M−S +0.010900 [-0.308114, +0.286407] -0.000971 [-0.002114, +0.000191] +0.000477 [-0.000551, +0.001559].
- M−L -0.163506 [-0.534177, +0.101043] -0.000026 [-0.001296, +0.001359] -0.000095 [-0.001413, +0.001085].
- K−I +0.446915 [+0.041152, +0.990871] -0.000752 [-0.002473, +0.000564] +0.000788 [-0.000477, +0.002535].
- S−I +0.370613 [+0.010329, +0.853267] -0.000502 [-0.002031, +0.000654] +0.000667 [-0.000417, +0.002139].
- L−I +0.545019 [+0.138466, +1.119784] -0.001447 [-0.003329, -0.000052] +0.001240 [+0.000057, +0.003042].
- D−L -0.010900 [-0.169328, +0.143062] -0.000085 [-0.000673, +0.000509] -0.000009 [-0.000531, +0.000522].

### Run log

[Scores by fold and training file paths](../../artifacts/text-pilot/txt42/metrics.json). New readout runs used 1,949,184 cached target presentations and 7,776 steps, taking 23.934 process seconds including initial checkpoint saving. The backbone used 1,987,902 review presentations, 730,944 supervised presentations and 3,429 steps in 5164.468 process seconds, averaging 384.92 reviews per process second. Final evaluation took 299.704 process seconds. Initialization, cache loading, training, weight saving and evaluation totaled 5496.703 process seconds. Concurrent wall time differs. Separately, window and feature preparation took 50.276 process seconds and primary scoring 8.489 seconds, excluding prior Qwen, behavioral replay and I/M/D training.

Training revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, dirty=True, [source](../../artifacts/sources/experiment-sources/95c15b604f88431291d6bbffcd522e552a0bce5198a6b6c573768fd71918b7ef/source.zip).

Training revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, dirty=True, [source](../../artifacts/sources/experiment-sources/a058296f99e2f1c6502c868874758127d70618447cd9c5d2af6831fe5c53d064/source.zip).

<a id="txt43"></a>

## TXT43 · Weighting repeat reviews by event or by card

[Original evidence](../../artifacts/text-pilot/txt43/)

### Control design

Retain [TXT42](covariance.md#txt42) single-window full-history L. KARL primary folds 2, 3 and 4 evaluate cold-family targets totaling 139 users, 3,058 events and 654 failures. Train each fold on warm families from the other three development buckets. Exclude 38 and seal bucket 1. Seeds 2041, 2042 and 2043. Reuse nine L runs and add nine each for N and V.

Retain first-response associations, global behavior, intervals and ordinary segment accuracy with a fixed 75-dimensional readout input. Replace only three repeat-association values (similarity–response covariance and two softmax-weighted response means minus the ordinary mean). First remove same-family, first, simultaneous and future events. Aggregate by card ID within user, checking unchanged card text and strictly increasing review times. Equal weighting gives each card one base observation while retaining Qwen similarity weights.

- L counts every repeat response, giving repeatedly reviewed cards multiple weights.
- N retains only each card’s latest repeat response before the query for associative aggregation.
- V takes the arithmetic mean of all pre-query repeats per card, counting each card once. Relative to L it removes only extra review-count weighting. Relative to N it retains earlier outcomes.

[Eventwise checks](../../artifacts/text-pilot/txt43/coverage.json) covered 12,135 training-pool targets and 3,058 evaluation targets, independently rebuilding each card’s latest position and mean from eligible pre-query events. Evaluation medians were 184 repeats and 116 cards. Of the targets, 2,781 included cards with multiple repeats, 2,779 had unequal card review counts and 2,645 had at least one card whose latest outcome differed from its mean. Backbone and nonsemantic behavior still use full history.

### Evaluation and reproduction

Primary comparisons N−L, V−L and V−N use 98.33% intervals for three contrasts per metric. Pool folds per seed and average metrics across the three seeds without ensembling probabilities. Threshold 0.5. Resample paired users 100,000 times for accuracy and loss intervals and 20,000 for AUC. Users recur across seeds, so the nine combinations cannot serve as independent validations. Intervals exclude training variation and repeated development-set selection.

[Input construction](#archived-source) (`txt43.py`) and [batch training](#archived-source) use CPU FP32 with up to six single-thread processes. Mix cached targets and train the readout with AdamW 0.002 in batches of 256 for eight epochs. Lock it and fine-tune the released backbone chronologically in batches of four users with 32-step truncation and AdamW 3e−5 for three epochs. Score the final epoch without an out-of-fold intercept. Run `bash scripts/text/run.sh txt43`, then [verification](#archived-source) (`coverage_txt43.py`) `python -m scripts.text.coverage_txt43` and [scoring](#archived-source) (`score_txt43.py`) `python -m scripts.text.score_txt43`.

### Results

After pooling folds per seed, N led on Instant loss and AUC for all three seeds. By fold, N beat L seven times on loss, only four times on AUC and twice on accuracy. V and L tied on mean accuracy. All adjusted intervals across metrics and three contrasts included zero. Current data establish neither a higher ceiling from per-card aggregation nor equivalence. Retain L as baseline and use N to begin studying current per-card memory state. Only the association branch changed. These results cannot justify removing history from the RWKV backbone.

Rows give Instant accuracy, loss, AUC and Curve loss.

- L 83.9656%, 0.365955, 0.858167, 0.369050.
- N 83.9111%, 0.365763, 0.858319, 0.368732.
- V 83.9656%, 0.365839, 0.858242, 0.368906.

Instant loss by seed follows L, N and V order.

- 2041, 0.366431 / 0.366283 / 0.366313.
- 2042, 0.365355 / 0.365132 / 0.365222.
- 2043, 0.366080 / 0.365873 / 0.365981.

Differences give accuracy in percentage points, loss and AUC, all with 98.33% intervals.

- N−L -0.0545019 [-0.2241128, +0.1032282] -0.0001922 [-0.0009600, +0.0005594] +0.0001521 [-0.0005105, +0.0007735].
- V−L -0.0000000 [-0.1050420, +0.1089525] -0.0001165 [-0.0005940, +0.0003675] +0.0000752 [-0.0003486, +0.0004575].
- V−N +0.0545019 [-0.0770672, +0.2017036] +0.0000757 [-0.0004110, +0.0005788] -0.0000770 [-0.0004994, +0.0003527].

### Run log

[Scores by fold and training file paths](../../artifacts/text-pilot/txt43/metrics.json). New readout runs used 1,299,456 cached target presentations and 5,184 steps, taking 12.749 process seconds including initial checkpoint saving. The backbone used 1,325,268 review presentations, 487,296 supervised presentations and 2,286 steps in 3560.903 process seconds, averaging 372.17 reviews per process second. Final evaluation took 198.295 process seconds. Initialization, cache loading, training, weight saving and evaluation totaled 3776.905 process seconds. Concurrent wall time differs. Separately, preparation took 37.514 process seconds and primary scoring 4.310 seconds, excluding coverage checks, prior Qwen, behavioral replay and L training.

Training revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, dirty=True, [source](../../artifacts/sources/experiment-sources/240ea5be20abb7a1b7cb99f33809aaad7e02cbc0414642f86f6361c6bdfd86ab/source.zip).

Training revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, dirty=True, [source](../../artifacts/sources/experiment-sources/714283e6b95b3b5ee6dc46787f4efdd948fb4147a6d8a435ee2caf6c0bb21712/source.zip).
