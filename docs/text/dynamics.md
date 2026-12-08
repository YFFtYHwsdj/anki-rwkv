# AD01–30 · Associative memory dynamics

<a id="archived-source"></a>

**Archived source** · The scripts, commands and batch jobs on this page refer to `scripts/text/` in the [full snapshot before consolidation](../../artifacts/sources/experiment-sources/9e90cd4efd0125d388fed2a46c811e5a6708832bd1708ef0ea2d08eceef35a03/source.zip). Use a separate copy with its original directory layout. See each section and [experiment-sources](../../artifacts/sources/experiment-sources/) for the exact revisions used in each round. The [unified specification](SEMANTIC_ARCHITECTURE_SPEC.md) lists current entry points.

The experiments progress from cue competition to real-time retrievability, then to gating and calibration on frozen features. Later feature reproductions use QA from AD16–17 as their reference.

## Contents

- [AD01–07 · Temporal dynamics of associative memory](#ad01)
- [AD09–15 · Cue fan, echoes and matrix memory](#ad09)
- [AD16–17 · Dynamic retrievability and Qwen response associations](#ad16)
- [AD18 · Real-time retrievability versus interval-only decay](#ad18)
- [AD19 · Time baseline and per-card memory deviations](#ad19)
- [AD20 · Time course of response associations and bidirectional transfer](#ad20)
- [AD21 · Persistent association state on AD17 QA](#ad21)
- [AD22 · Separating positive and negative responses](#ad22)
- [AD23 · Memory dynamics with fixed associative evidence](#ad23)
- [AD24 · Can zero anchoring isolate cross-domain associations?](#ad24)
- [AD25 · Saturating readout and fixed gates](#ad25)
- [AD26 · Testing semantic pairing under uncertainty gating](#ad26)
- [AD27 · Association gains after freezing the behavioral model](#ad27)
- [AD28 · Cross-domain comparability and content validity](#ad28)
- [AD29 · Window ablation and evidence reliability](#ad29)
- [AD30 · Minimal readout for six association features](#ad30)

## Experiment log

These records retain each round’s original samples, criteria, timing scope and statistical conventions.

<a id="ad01"></a>
<a id="ad02"></a>
<a id="ad03"></a>
<a id="ad04"></a>
<a id="ad05"></a>
<a id="ad06"></a>
<a id="ad07"></a>

## AD01–07 · Temporal dynamics of associative memory

[Raw evidence](../../artifacts/text-pilot/ad/)

AD01–06 fit and evaluated KARL and XES3G5M separately. AD07 trained all parameters from random initialization on KARL. The sealed buckets and official test sets remained untouched. Deployment was unchanged.

### Main finding

In AD07, Instant AUC rose from 0.538920 for A to 0.622613 for D, but P also reached 0.606168. D reduced Instant loss by 0.002658 relative to P. The adjusted interval crossed zero, and the two Curve heads moved in opposite directions. D predicted only 13 failures against 654 observed. Added behavioral time windows, practice structure retained under random similarity and training variability could all contribute. A short single-seed run cannot attribute the gain to genuine associations. The next priority is a comparison against fine-tuning released weights with identical time windows and similarity disabled.

### Design and limitations

We reused frozen release predictions and held-out user folds 2, 3 and 4 from [KARL-XES01](datasets.md#karl-xes01). KARL had 8,453 / 8,999 / 9,620 warm-family training observations and 139 users with 3,058 cold-family evaluation observations. XES had 54,637 / 54,461 / 54,160 training observations and 7,065 users with 41,057 evaluation observations. Tasks, item types, timing and target selection differ by domain. Results describe conditional predictive relationships only.

Similarity used only character bigram and trigram Jaccard from [XES03](datasets.md#xes03). For target A, we excluded same-family, simultaneous and future events. The main window included only B events after the last A. Permutation P randomly reassigned texts across the domain by unique text with seed 9041, retaining the original exclusion masks, responses, times and users. This preserved each query’s behavioral context without matching item type or difficulty.

Each head had an independent CPU FP64 logistic regression probe with intercept. We standardized on training data with a standard deviation floor of 0.001 and minimized summed loss plus 5 times the sum of squared coefficients, leaving the intercept unpenalized. Newton optimization used backtracking and a gradient convergence check. Differences are event LogLoss for the first model minus the second. Negative favors the first. Instant is primary. Paired influence-function normal intervals clustered by user were adjusted to 99.5% for ten comparisons per domain and head and 98.33% for three in AD07. They omit retraining uncertainty and selection bias across development rounds.

### AD01 Temporal response

B uses frozen prediction logits, global history, intervals, ordinary counts and accuracy, plus counts and mean signed responses in four time windows. T adds mean similarity and mean similarity times response (±1) per window. P builds T with permuted texts. Among targets with exposure history, we compared residuals (outcome minus B prediction) between the upper and lower quartiles of window mean similarity. Targets may recur across windows. Between-group and within-user differences are descriptive and cannot establish interference.

KARL

- 0–5 minutes, 2944 targets with history, high minus low -3.36 percentage points. Equal-weight difference across 76 users in both groups was -7.56 percentage points (SE 3.63).

- 5–60 minutes, 1797 targets with history, high minus low -2.96 percentage points. Equal-weight difference across 53 users in both groups was -9.54 percentage points (SE 5.25).

- 1–24 hours, 1167 targets with history, high minus low -1.48 percentage points. Equal-weight difference across 36 users in both groups was -7.87 percentage points (SE 5.07).

- At least one day, 1918 targets with history, high minus low -0.55 percentage points. Equal-weight difference across 43 users in both groups was -1.77 percentage points (SE 4.14).

XES

- 0–5 minutes, 12368 targets with history, high minus low +0.06 percentage points. Equal-weight difference across 925 users in both groups was -2.30 percentage points (SE 1.28).

- 5–60 minutes, 8635 targets with history, high minus low -0.49 percentage points. Equal-weight difference across 511 users in both groups was +0.42 percentage points (SE 1.74).

- 1–24 hours, 6959 targets with history, high minus low -0.14 percentage points. Equal-weight difference across 462 users in both groups was +2.76 percentage points (SE 1.87).

- At least one day, 9418 targets with history, high minus low -0.36 percentage points. Equal-weight difference across 523 users in both groups was -3.21 percentage points (SE 2.06).

### AD02–06 Controls

- AD02 adds total similarity and the count of similarities at least 0.1 to T. L uses log(1+x) and S uses 1−exp(−x). Both compress large values. S has a fixed ceiling.

- AD03 retains all four L and S terms. F adds a 5-minute exponential trace and D adds a further 1-day trace. Each trace tracks summed similarity and summed signed responses, transformed with log1p and asinh respectively. Coefficients may have either sign, so the channels cannot be identified physiologically as facilitation and inhibition.

- AD04 R adds associations predating the last direct review to D, with exponential decay over a 7-day scale measured from the present. This was the only persistence hypothesis tested.

- AD05 H adds controls for total pairings and repeats to R. A B seen within one hour of A counts once, at most once per distinct B between consecutive A events. C adds temporal proximity traces and sums pair similarities weighted by 1−exp(−repeat count). KARL had 1,069 targets with repeats and XES only 4. Independent segment enumeration confirmed XES fold counts of 1, 1 and 2. XES cannot isolate the effect of repeated pairings.

- AD06 adds log(1+Σ K/(1+age/τ)) to C, excluding events simultaneous with the last A. U0–U6 correspond to 1 minute, 10 minutes, 1 hour, 6 hours, 1 day, 7 days and 30 days. V minimizes the penalized training-fold objective to select a shared scale per head. U4 fixes it at one day. This estimates only a discrete within-domain shared scale, leaving pair-specific lifetimes unknown.

KARL selected scales in seconds of instant [2592000, 2592000, 2592000] and curve [3600, 21600, 3600].

XES selected scales in seconds of instant [60, 60, 60] and curve [60, 60, 60].

Instant selected opposite search boundaries. V showed no reliable improvement over a fixed day. Boundary values do not establish true time constants. On KARL, D increased loss versus F and full V also trailed B. Neither domain shows stable multiscale gains yet.

### AD07 Full retraining

We reused behavior-only A and static similarity N from [KARL-NG01](datasets.md#karl-ng01) and added dynamic D and permuted P. AD07 labels are independent of the probe labels. The first 12 behavioral slots remain intact. The last 30 cover ordinary and similarity statistics in four windows, accumulation, fast and slow traces, pre-review carryover, proximity traces and 10-minute and 7-day power-law basis functions. Trainable projections feed query and response states. The network learns the two decay weights. It uses neither hard-coded AD06 boundaries nor per-pair repeat counts. D−P is the most direct comparison. D−N also changes temporal behavioral features.

Backbone initialization hashes and batches matched. Training used seed 2041, CPU FP32, 4 users per batch, 64-step truncation with state carryover, Adam 0.001, clipping at 1, three epochs and three-head BCE weights of 0.25/0.5/0.25. Updates per fold were 123/123/135. Each arm across three folds saw 220,878 raw review presentations and 81,216 supervised targets. Instant predicted success counts were {'A': 3058, 'N': 3058, 'D': 3045, 'P': 3042} against 2,404 observed.

D trained for 776.154 process seconds at 284.58 raw reviews/process second. Startup took 4.123 and evaluation 36.571, totaling 816.918 process seconds including saving.

P trained for 780.731 process seconds at 282.91 raw reviews/process second. Startup took 4.146 and evaluation 36.310, totaling 821.238 process seconds including saving.

### K · instant · Accuracy, LogLoss, AUC

- B 83.4532% 0.370617 0.853658
- T 83.3878% 0.371560 0.853018
- P 83.5840% 0.370698 0.853627
- L 83.4205% 0.371611 0.852864
- S 83.2897% 0.371928 0.852583
- F 83.5840% 0.373767 0.852078
- D 83.5513% 0.374762 0.851058
- R 83.3878% 0.374783 0.851059
- H 83.3224% 0.374599 0.851126
- C 83.3224% 0.374685 0.850830
- U0 83.3224% 0.374692 0.850712
- U1 83.2897% 0.374545 0.850961
- U2 83.2570% 0.374526 0.850969
- U3 83.2897% 0.374639 0.850865
- U4 83.2243% 0.374636 0.850836
- U5 83.3224% 0.374668 0.850818
- U6 83.3551% 0.374919 0.850719
- V 83.3551% 0.374919 0.850719

- T:B +0.000943 [-0.000340, +0.002226]
- T:P +0.000862 [-0.000476, +0.002199]
- L:T +0.000052 [-0.000407, +0.000510]
- S:L +0.000317 [-0.000475, +0.001109]
- D:F +0.000994 [+0.000003, +0.001985]
- R:D +0.000022 [-0.001424, +0.001467]
- C:H +0.000086 [-0.001836, +0.002008]
- V:C +0.000234 [-0.000462, +0.000930]
- V:U4 +0.000283 [-0.000345, +0.000912]
- V:B +0.004302 [+0.000790, +0.007814]

### K · curve · Accuracy, LogLoss, AUC

- B 82.9627% 0.377311 0.847325
- T 83.1262% 0.378374 0.846539
- P 83.1916% 0.377325 0.847262
- L 83.1916% 0.378163 0.846548
- S 83.1916% 0.378753 0.846042
- F 83.2243% 0.381687 0.844544
- D 83.2243% 0.383405 0.843039
- R 83.0935% 0.383157 0.843365
- H 82.9300% 0.383113 0.843183
- C 82.7338% 0.383512 0.842651
- U0 82.6684% 0.383539 0.842663
- U1 82.8319% 0.382742 0.843270
- U2 82.7338% 0.382904 0.843112
- U3 82.7665% 0.383187 0.842906
- U4 82.7992% 0.383322 0.842786
- U5 82.7338% 0.383498 0.842656
- U6 82.8646% 0.383653 0.842637
- V 82.7338% 0.383095 0.842971

- T:B +0.001063 [-0.000466, +0.002592]
- T:P +0.001049 [-0.000599, +0.002697]
- L:T -0.000211 [-0.001327, +0.000905]
- S:L +0.000589 [-0.000840, +0.002018]
- D:F +0.001718 [-0.000009, +0.003446]
- R:D -0.000248 [-0.001820, +0.001323]
- C:H +0.000399 [-0.001255, +0.002053]
- V:C -0.000416 [-0.001466, +0.000634]
- V:U4 -0.000227 [-0.001028, +0.000573]
- V:B +0.005784 [+0.001604, +0.009965]

### X · instant · Accuracy, LogLoss, AUC

- B 87.7609% 0.316376 0.780286
- T 87.7999% 0.316390 0.780244
- P 87.7609% 0.316412 0.780256
- L 87.8072% 0.316312 0.780358
- S 87.8023% 0.316367 0.780288
- F 87.8169% 0.316032 0.780593
- D 87.8218% 0.316039 0.780615
- R 87.8267% 0.315888 0.780775
- H 87.8145% 0.315973 0.780740
- C 87.8291% 0.316074 0.780677
- U0 87.8462% 0.316010 0.780549
- U1 87.8121% 0.316069 0.780715
- U2 87.8291% 0.316003 0.780877
- U3 87.8316% 0.316015 0.780821
- U4 87.8316% 0.316043 0.780747
- U5 87.8218% 0.316104 0.780626
- U6 87.8096% 0.316103 0.780671
- V 87.8462% 0.316010 0.780549

- T:B +0.000014 [-0.000257, +0.000284]
- T:P -0.000022 [-0.000319, +0.000274]
- L:T -0.000078 [-0.000283, +0.000127]
- S:L +0.000055 [-0.000195, +0.000305]
- D:F +0.000007 [-0.000069, +0.000083]
- R:D -0.000152 [-0.000402, +0.000099]
- C:H +0.000101 [-0.000094, +0.000296]
- V:C -0.000064 [-0.000282, +0.000154]
- V:U4 -0.000033 [-0.000276, +0.000211]
- V:B -0.000366 [-0.001129, +0.000397]

### X · curve · Accuracy, LogLoss, AUC

- B 87.7244% 0.318078 0.776804
- T 87.7536% 0.318033 0.776919
- P 87.7341% 0.318079 0.776846
- L 87.7390% 0.318041 0.776872
- S 87.7414% 0.318007 0.776962
- F 87.8242% 0.317725 0.777257
- D 87.8242% 0.317737 0.777277
- R 87.8242% 0.317545 0.777569
- H 87.8121% 0.317676 0.777507
- C 87.8218% 0.317786 0.777445
- U0 87.8535% 0.317680 0.777371
- U1 87.8145% 0.317792 0.777444
- U2 87.8194% 0.317738 0.777576
- U3 87.8218% 0.317740 0.777544
- U4 87.8169% 0.317737 0.777535
- U5 87.8194% 0.317793 0.777435
- U6 87.8218% 0.317810 0.777418
- V 87.8535% 0.317680 0.777371

- T:B -0.000044 [-0.000339, +0.000250]
- T:P -0.000045 [-0.000374, +0.000283]
- L:T +0.000007 [-0.000105, +0.000120]
- S:L -0.000034 [-0.000217, +0.000150]
- D:F +0.000012 [-0.000072, +0.000096]
- R:D -0.000192 [-0.000470, +0.000086]
- C:H +0.000110 [-0.000116, +0.000336]
- V:C -0.000106 [-0.000359, +0.000147]
- V:U4 -0.000058 [-0.000345, +0.000230]
- V:B -0.000398 [-0.001210, +0.000414]

### rwkv · instant · Accuracy, LogLoss, AUC

- A 78.6135% 0.519356 0.538920
- N 78.6135% 0.516540 0.544744
- D 78.4500% 0.508946 0.622613
- P 78.6789% 0.511604 0.606168

- D:A -0.010410 [-0.024567, +0.003748]
- D:N -0.007594 [-0.022461, +0.007273]
- D:P -0.002658 [-0.007534, +0.002218]

### rwkv · curve · Accuracy, LogLoss, AUC

- A 78.3846% 0.531865 0.549196
- N 78.3846% 0.524661 0.556290
- D 78.5481% 0.515798 0.591742
- P 78.2538% 0.514479 0.594202

- D:A -0.016067 [-0.028374, -0.003760]
- D:N -0.008863 [-0.021017, +0.003291]
- D:P +0.001319 [-0.004194, +0.006831]

### rwkv · query · Accuracy, LogLoss, AUC

- A 78.3519% 0.531403 0.549234
- N 78.4500% 0.522823 0.559021
- D 78.6462% 0.511151 0.604589
- P 78.4827% 0.510271 0.606314

- D:A -0.020252 [-0.033597, -0.006907]
- D:N -0.011672 [-0.024007, +0.000662]
- D:P +0.000880 [-0.004728, +0.006488]

### Timing and reproduction

K fitting and prediction took 2.388 process seconds with 612 Newton updates, totaling 11.399 process seconds with preparation. Cached data required no raw replay.

X fitting and prediction took 20.819 process seconds with 746 Newton updates, totaling 23.177 process seconds with preparation. Cached data required no raw replay.

Base and pairing feature generation took 35.678 process seconds, independent enumeration and within-user checks 4.851 seconds and scoring 0.619 seconds. Summed concurrent times differ from elapsed time. Some CPU work overlapped retraining.

Run the [batch job](#archived-source) from the repository root with upstream caches. See [base features](#archived-source) (`ad_features.py`), [pairings and scales](#archived-source) (`ad_history.py`), [probes](#archived-source) (`ad_probe.py`), [audit](#archived-source) (`ad_audit.py`), [retraining](#archived-source) (`ad_retrain.py`), [scoring](#archived-source) (`score_ad.py`) and [raw metrics](../../artifacts/text-pilot/ad/metrics.json).

All processes started at ce093612ecf1b232ace6c7c46cd8abb8630e9fc5 with uncommitted changes.

- [2041_2_D, 2041_2_P, 2041_3_D, 2041_3_P, 2041_4_D, 2041_4_P](../../artifacts/sources/experiment-sources/a9d6648f290b38f83abff307db5f31aed5d99dc037e1ef117332244a1ac0cf9a/source.zip)
- [K2probe, K3probe, K4probe, X2probe, X3probe, X4probe, history0, history1, history2, history3, history4, historyK](../../artifacts/sources/experiment-sources/460576cec0b01aae53d158c428f0569d3d732acc6b06d7120542e1ca5fb74199/source.zip)
- [audit](../../artifacts/sources/experiment-sources/e87392b4bba24a0cbd54307c669cb6a314f2b018489dd23063a3638ef845e51f/source.zip)
- [build0, build1, build2, build3, build4, buildK](../../artifacts/sources/experiment-sources/4336b7451f6d4d25a6613080376d757a65e3569fa3da1dbdca310dc0eec1c24a/source.zip)
- [metrics](../../artifacts/sources/experiment-sources/9539029741d3c553bd4835296f73ff4062b9761cfe1599ecd530d17e81ece223/source.zip)

<a id="ad09"></a>
<a id="ad10"></a>
<a id="ad11"></a>
<a id="ad12"></a>
<a id="ad13"></a>
<a id="ad14"></a>
<a id="ad15"></a>

## AD09–15 · Cue fan, echoes and matrix memory

[Raw evidence](../../artifacts/text-pilot/fan/)

This offline study left the production model unchanged. The testable approximations below draw on MINERVA 2 and ACT-R. Character fragments serve as cues and accuracy is the observed target. They cannot directly verify response times, memory inhibition or causal transfer.

### Findings

AD13 KARL Curve most merits replication. Static fan, cubic echoes, attention conservation and per-card weighting showed no stable cross-domain advantage. AD15 real readout Instant loss differences were −0.000283 versus no echo and +0.000055 versus permutation. Both adjusted intervals crossed zero. Permutation changed at least one read weight by over 1e−6 for all 3,058 targets. The median maximum single-weight change was 0.022814, and 3,053 Instant predictions differed by over 1e−6. Accuracy was identical. This control retains similarity distributions and history. Results do not support attributing gains to specific card pairings. The single seed needs independent replication.

### Data and common controls

We reused frozen release weights and folds 2, 3 and 4 from [KARL-XES01](datasets.md#karl-xes01). KARL trained on warm families in the other three development buckets and validated on cold families, excluding user 38 and reserving bucket 1. XES trained on the other four train_valid folds, excluding the official test set. Each domain trained separately without parameter transfer. Main evaluation covered 139 users and 3,058 observations on KARL and 7,065 users and 41,057 observations on XES. AD13–14 sampled 320 eligible XES users per fold without replacement using seed 15000 plus fold number and replayed full histories. Three evaluation folds covered 960 users and 5,651 observations. Absolute scores across samples are incomparable.

For each card we extracted character bigram and trigram sets after NFKC normalization, case folding and whitespace removal. We excluded same-family, simultaneous and future events and retained the latest historical state per card. Deduplication by card ID allows identical texts under distinct IDs to count separately. Among m query cues, Mji indicates cue j on eligible historical card i, with row sum Fj giving its fan. Static card weight ki = Σj Mji / Fj / m, with empty rows contributing zero. Row checks verified total weight equals the fraction of query cues covered by history. Both real and permuted readouts preserve coverage. Responses are ±1.

AD09–14 fit independent CPU FP64 logistic regressions for both heads, standardizing on training folds only. As in [AD01–06](dynamics.md#ad01), Newton optimization with backtracking minimizes summed loss plus 5 times the sum of squared coefficients, excluding the intercept. B includes backbone predictions, global behavior, interval, segmented counts and accuracy, historical event and card counts, cue count, coverage, maximum similarity, similarity totals by card and event and mean latest card response. Readouts share behavioral controls. We pooled three folds before scoring at threshold 0.5. Instant is primary and Curve reported separately. Contrasts use event LogLoss only, first minus second, with negative favorable. User-clustered influence-function normal intervals use Bonferroni correction for listed comparisons per group, domain and head at 5% familywise error. They omit training variation and series-wide multiplicity. Rank sums and direct calculation independently checked AUC and loss.

### AD09–12 Full sample

- AD09 F adds mean query-cue log(1+Fj) to B with freely fitted coefficients. E counts fan by historical event. A matched control finds training-fold neighbors by standardized distance in history volume, card count, cue count, coverage, maximum similarity, total density, target interval and Instant logit, then randomly borrows a different observation’s fan. This does not strictly preserve degrees.
- AD10 L adds Σ ki yi to F. Coverage already captures linear intensity. C substitutes Σ ki³ and Σ ki³ yi. Z uses only cubic echo divided by cubic intensity. Raw Jaccard linear and cubic variants were also compared by card ID and by event. Nonnegative inputs cannot test sign preservation for negative cosines.
- AD11 O divides shared cue count by m without fan dilution. U divides L by coverage. W drops division by m. O and W also include corresponding intensities. P permutes ki within each query separately for single and repeated cards, retaining each stratum’s weight distribution.
- AD12 R allocates cue budgets by frequency while retaining the latest card response. Y substitutes mean historical response, equivalent to assigning each response one share. L, R and Y separate repetition effects on mass allocation and response content.

Standardized static fan coefficients for Instant were +0.136, +0.067, +0.196 across KARL folds and −0.094, −0.156, −0.107 on XES. These conditional coefficients control for correlated features and cannot justify a universally negative sign. No primary comparison survived within-group correction. Supplementary cubic Jaccard kernels trailed linear kernels on Instant point estimates in both domains under both weighting schemes.

### AD13–14 Dynamic competition and hidden states

KARL reused 64-dimensional post-response states from [TXT25](covariance.md#txt25) and checked reconstructed forgetting curves against stored one-day probabilities. Sampled XES histories replayed from [XES01](datasets.md#xes01) were checked event by event against cached original Curve and Instant predictions. For historical card i, the power-law mixture saved at its last response gives current recall probability Ri. Dynamic weight is Σj Mji Ri / (Σl Mjl Rl) / m. A cue with one candidate assigns it the same relative share regardless of Ri.

- AD13 L keeps static weights. G adds mean dynamic fan log(1+Σ Ri). D uses both that term and a dynamic response echo. D−G isolates echo reweighting. D−L improved KARL Curve, while the adjusted D−G interval still barely crossed zero. KARL Instant improved in all three folds but the pooled interval crossed zero. Sampled XES did not replicate this.
- AD14 H adds dynamically weighted 64-dimensional historical states to D, compared with static weighting S and stratified permutation of dynamic weights J. No stable gain emerged.
- A post hoc check added controls to L for mean Ri, mean Ri times response, and statically weighted Ri, Ri times response and log interval. T adds dynamic echo and fan. Models 0, 1 and 2 recompute features after three Ri shuffles stratified by single and repeated cards. T improved KARL Curve against all four controls with upper interval endpoints near zero. XES Curve beat only two permutations. Neither domain confirmed Instant gains. This analysis followed inspection of primary results and provides no independent replication.

### AD15 End-to-end matrix memory

KARL jointly fine-tuned the backbone and new readout from release weights. B (no echo), M (real weights) and P (stratified permutation) shared initialization, order and budget. Each query reads the latest prior response states with a static fan budget. Matrix associativity lets us premultiply the cue matrix, inverse fan and latest card write positions into a logically sparse read matrix. Training uses dense batched multiplication with trainable 64-dimensional historical response states. Values project to 16 dimensions, pass through a multiplicative sigmoid gate from the current query and adjust Instant and query Curve logits through a zero-initialized linear layer. Original Curve changes indirectly through the shared backbone only. This tests offline matrix readout. AD15 implements neither constant-memory online indexing nor dynamic Ri.

CPU FP32, seed 2041, 4 users per batch and 64-step truncation. Forward passes retain earlier states. Echo gradients propagate within the current chunk only. Adam learning rates were 0.00003 for the backbone and 0.002 for new projections, gates and query corrections. Three-head BCE weights were 0.25 / 0.5 / 0.25 with clipping at 1 and the final epoch of three fixed for evaluation. Folds trained on 8,453 / 8,999 / 9,620 targets with 123 / 123 / 135 updates. Each arm saw 220,878 raw reviews and 81,216 supervised targets. No net gain comparison was made against randomly initialized AD07.

### Compute and reproduction

B trained for 993.366 process seconds at 222.35 reviews/process second. Startup took 4.185 and evaluation 40.468, totaling 1038.165 process seconds including saving.

M trained for 994.758 process seconds at 222.04 reviews/process second. Startup took 4.271 and evaluation 40.573, totaling 1039.770 process seconds including saving.

P trained for 994.708 process seconds at 222.05 reviews/process second. Startup took 4.184 and evaluation 40.448, totaling 1039.457 process seconds including saving.

Sampled XES replay covered 501,908 events in 482.295 process seconds with maximum absolute probability error 3.58e-07. Feature preparation took 31.091 process seconds.

K full and dynamic training targets were [8453, 8999, 9620] and [8453, 8999, 9620] respectively. Fitting and prediction took 4.045 process seconds with 679 Newton updates, totaling 17.738 process seconds with preparation. Raw kernel and dynamic diagnostics took 19.148 and 27.375 process seconds respectively.

X full and dynamic training targets were [54637, 54461, 54160] and [7640, 7454, 7812] respectively. Fitting and prediction took 17.560 process seconds with 648 Newton updates, totaling 22.364 process seconds with preparation. Raw kernel and dynamic diagnostics took 19.947 and 11.890 process seconds respectively.

Concurrent process times differ from wall time. Retraining overlapped some CPU probes. Probes reused caches. Run the [batch job](#archived-source) from the repository root with caches from XES01, XES03, TXT25, TXT36 and KARL-NG01. See [features](#archived-source) (`fan_features.py`), [probes](#archived-source) (`fan_probe.py`), [dynamic diagnostics](#archived-source) (`fan_diagnostic.py`), [kernel controls](#archived-source) (`fan_raw.py`), [retraining](#archived-source) (`fan_train.py`), [tests](#archived-source) (`check_fan.py`), [probe results](../../artifacts/text-pilot/fan/probes.json) and [retraining results](../../artifacts/text-pilot/fan/train.json).

Started at ce093612ecf1b232ace6c7c46cd8abb8630e9fc5 with uncommitted changes.

- [B2, B3, B4, M2, M3, M4, P2, P3, P4](../../artifacts/sources/experiment-sources/eea7b45b1f24c3bd314ddb81e5b89f7fd74798701b5e470e1f0dbc7f7be3bfda/source.zip)
- [diagnosticK, diagnosticX](../../artifacts/sources/experiment-sources/ff4854cee9b5faecf43da34c70ade3dec8937079412b115d5ca9efcaba9193e6/source.zip)
- [feature0, feature1, feature2, feature3, feature4, featureK](../../artifacts/sources/experiment-sources/4b0926ab1982312cb0ec1e9631ad7671dcd490087d7c0ea4bcfdcfbdb428b0e7/source.zip)
- [h0, h1, h2, h3, h4](../../artifacts/sources/experiment-sources/a088bdb06f79c131bb192971bea2fd555ab48b249a047c1bf160e1bf2e489de9/source.zip)
- [probeK2, probeK3, probeK4, probeX2, probeX3, probeX4, probes](../../artifacts/sources/experiment-sources/665e84f6776216395b55aaeced7bdb701a7671733332ac688904ea32adbd5f3e/source.zip)
- [rawK, rawX](../../artifacts/sources/experiment-sources/ecf3ee39cdcbb2e643e933ec7a66bc889ad57149ddb1ee41b252c9e505441dcb/source.zip)
- [train](../../artifacts/sources/experiment-sources/66186620dddca0015286c54b3db9a0f783a54d825adc5a29010b53225e643f15/source.zip)

### Results by group

Each row lists accuracy, LogLoss and AUC followed by loss differences and intervals. In raw, F is original fan, P a matched substitute, A and C linear and cubic per-card kernels and E and T their per-event counterparts. In diagnostic, B is the expanded behavior and proficiency control.

#### AD15 · instant · 139 users, 3058 observations

- B 83.1262% 0.370590 0.852830
- M 83.1916% 0.370306 0.853522
- P 83.1916% 0.370251 0.853563

- M:B -0.000283 [-0.001081, +0.000514]
- M:P +0.000055 [-0.000098, +0.000207]
- P:B -0.000338 [-0.001131, +0.000455]

#### AD15 · curve · 139 users, 3058 observations

- B 83.1589% 0.382408 0.844536
- M 83.0935% 0.382565 0.844700
- P 83.0935% 0.382573 0.844686

- M:B +0.000157 [-0.000190, +0.000504]
- M:P -0.000008 [-0.000020, +0.000004]
- P:B +0.000165 [-0.000180, +0.000510]

#### AD15 · query · 139 users, 3058 observations

- B 83.5840% 0.373864 0.848771
- M 83.5840% 0.373707 0.848872
- P 83.5186% 0.373706 0.848882

- M:B -0.000157 [-0.000513, +0.000198]
- M:P +0.000001 [-0.000051, +0.000053]
- P:B -0.000158 [-0.000500, +0.000183]

#### fullK · instant · 139 users, 3058 observations

- B 83.1916% 0.371919 0.852948
- F 83.2243% 0.371788 0.852950
- E 83.2243% 0.371763 0.852969
- O 83.1589% 0.372627 0.852062
- L 83.3224% 0.372336 0.852653
- C 83.2570% 0.371660 0.852977
- Z 83.4859% 0.371576 0.853162
- U 83.4532% 0.371867 0.852985
- W 83.1262% 0.372735 0.852209
- P 83.2570% 0.371831 0.852949
- R 83.3551% 0.372123 0.852700
- Y 83.1916% 0.372017 0.852659

- F:B -0.000131 [-0.000477, +0.000214]
- F:E +0.000024 [-0.000137, +0.000186]
- L:O -0.000290 [-0.002188, +0.001607]
- C:L -0.000676 [-0.001824, +0.000472]
- C:Z +0.000085 [-0.000812, +0.000982]
- L:U +0.000469 [-0.000181, +0.001119]
- L:W -0.000399 [-0.001542, +0.000745]
- L:P +0.000505 [-0.000632, +0.001642]
- L:R +0.000213 [-0.000164, +0.000591]
- R:Y +0.000106 [-0.000492, +0.000704]
- L:Y +0.000319 [-0.000373, +0.001012]

#### fullK · curve · 139 users, 3058 observations

- B 83.1262% 0.378525 0.846552
- F 83.0935% 0.378381 0.846559
- E 83.1589% 0.378166 0.846698
- O 83.1916% 0.379250 0.845451
- L 82.8973% 0.379043 0.845952
- C 83.2243% 0.378034 0.846687
- Z 83.1589% 0.378138 0.846718
- U 82.9300% 0.378442 0.846456
- W 82.9627% 0.379355 0.845596
- P 83.1916% 0.378416 0.846512
- R 83.1262% 0.378715 0.846128
- Y 82.9954% 0.378687 0.846204

- F:B -0.000144 [-0.000577, +0.000288]
- F:E +0.000215 [-0.000107, +0.000536]
- L:O -0.000207 [-0.002453, +0.002039]
- C:L -0.001009 [-0.002656, +0.000638]
- C:Z -0.000105 [-0.001196, +0.000987]
- L:U +0.000601 [-0.000287, +0.001489]
- L:W -0.000312 [-0.001642, +0.001019]
- L:P +0.000627 [-0.000738, +0.001992]
- L:R +0.000328 [-0.000242, +0.000897]
- R:Y +0.000028 [-0.000622, +0.000678]
- L:Y +0.000356 [-0.000574, +0.001286]

#### fullX · instant · 7065 users, 41057 observations

- B 87.8462% 0.315983 0.781502
- F 87.8340% 0.316015 0.781337
- E 87.8462% 0.316014 0.781373
- O 87.8535% 0.316006 0.781274
- L 87.8242% 0.315833 0.781771
- C 87.8608% 0.315898 0.781600
- Z 87.8048% 0.315906 0.781655
- U 87.8316% 0.315981 0.781454
- W 87.8048% 0.315553 0.782480
- P 87.8316% 0.316078 0.781221
- R 87.8340% 0.315824 0.781811
- Y 87.8267% 0.315822 0.781767

- F:B +0.000033 [-0.000071, +0.000137]
- F:E +0.000001 [-0.000030, +0.000032]
- L:O -0.000173 [-0.000506, +0.000160]
- C:L +0.000065 [-0.000357, +0.000487]
- C:Z -0.000007 [-0.000395, +0.000380]
- L:U -0.000148 [-0.000345, +0.000049]
- L:W +0.000280 [-0.000085, +0.000644]
- L:P -0.000245 [-0.000597, +0.000107]
- L:R +0.000009 [-0.000020, +0.000037]
- R:Y +0.000002 [-0.000064, +0.000069]
- L:Y +0.000011 [-0.000049, +0.000071]

#### fullX · curve · 7065 users, 41057 observations

- B 87.7439% 0.317642 0.777894
- F 87.7658% 0.317679 0.777712
- E 87.7682% 0.317675 0.777759
- O 87.8145% 0.317595 0.777763
- L 87.7975% 0.317430 0.778327
- C 87.7853% 0.317547 0.778019
- Z 87.7560% 0.317534 0.778117
- U 87.7877% 0.317612 0.777915
- W 87.7560% 0.317224 0.778932
- P 87.7536% 0.317741 0.777617
- R 87.7926% 0.317422 0.778372
- Y 87.7975% 0.317419 0.778341

- F:B +0.000038 [-0.000056, +0.000131]
- F:E +0.000004 [-0.000029, +0.000037]
- L:O -0.000165 [-0.000545, +0.000216]
- C:L +0.000117 [-0.000348, +0.000582]
- C:Z +0.000013 [-0.000405, +0.000431]
- L:U -0.000181 [-0.000399, +0.000037]
- L:W +0.000206 [-0.000169, +0.000581]
- L:P -0.000310 [-0.000703, +0.000082]
- L:R +0.000008 [-0.000023, +0.000040]
- R:Y +0.000003 [-0.000070, +0.000077]
- L:Y +0.000012 [-0.000054, +0.000078]

#### panelK · instant · 139 users, 3058 observations

- L 83.3224% 0.372336 0.852653
- G 83.4859% 0.372239 0.852698
- D 83.3551% 0.371615 0.853166
- H 83.2897% 0.372687 0.851704
- S 83.4859% 0.372820 0.851598
- J 83.5186% 0.374202 0.850521

- D:L -0.000721 [-0.001472, +0.000030]
- D:G -0.000624 [-0.001305, +0.000058]
- H:D +0.001072 [-0.004383, +0.006527]
- H:S -0.000133 [-0.000850, +0.000584]
- H:J -0.001515 [-0.004139, +0.001110]
- H:L +0.000351 [-0.005275, +0.005977]

#### panelK · curve · 139 users, 3058 observations

- L 82.8973% 0.379043 0.845952
- G 82.9300% 0.378898 0.846113
- D 83.2570% 0.377555 0.846943
- H 83.0608% 0.377443 0.846765
- S 83.0608% 0.377181 0.846753
- J 83.0935% 0.377615 0.846605

- D:L -0.001488 [-0.002942, -0.000034]
- D:G -0.001343 [-0.002717, +0.000031]
- H:D -0.000112 [-0.005681, +0.005458]
- H:S +0.000262 [-0.000959, +0.001484]
- H:J -0.000171 [-0.002765, +0.002423]
- H:L -0.001599 [-0.007629, +0.004430]

#### panelX · instant · 960 users, 5651 observations

- L 88.4799% 0.307716 0.774803
- G 88.4622% 0.307738 0.774756
- D 88.4799% 0.307717 0.774892
- H 88.5330% 0.309630 0.770360
- S 88.5330% 0.309464 0.770547
- J 88.5507% 0.308631 0.771887

- D:L +0.000001 [-0.000168, +0.000171]
- D:G -0.000021 [-0.000166, +0.000125]
- H:D +0.001912 [-0.001067, +0.004891]
- H:S +0.000165 [-0.000142, +0.000473]
- H:J +0.000999 [-0.001763, +0.003761]
- H:L +0.001914 [-0.001036, +0.004864]

#### panelX · curve · 960 users, 5651 observations

- L 88.3383% 0.310542 0.768269
- G 88.3383% 0.310568 0.768240
- D 88.3030% 0.310567 0.768300
- H 88.5330% 0.311967 0.764290
- S 88.6215% 0.311777 0.764579
- J 88.6038% 0.310754 0.766857

- D:L +0.000025 [-0.000166, +0.000215]
- D:G -0.000001 [-0.000171, +0.000168]
- H:D +0.001401 [-0.001956, +0.004757]
- H:S +0.000190 [-0.000123, +0.000504]
- H:J +0.001213 [-0.001692, +0.004118]
- H:L +0.001425 [-0.001892, +0.004743]

#### rawK · instant · 139 users, 3058 observations

- F 83.2243% 0.371788 0.852950
- P 83.0935% 0.372058 0.852712
- A 82.9954% 0.373104 0.851484
- C 83.1589% 0.374604 0.850779
- E 83.2243% 0.370957 0.853501
- T 83.3551% 0.372181 0.852459

- F:P -0.000270 [-0.001231, +0.000691]
- C:A +0.001500 [-0.002371, +0.005372]
- T:E +0.001224 [-0.000994, +0.003442]
- C:T +0.002423 [-0.000792, +0.005638]
- C:F +0.002816 [-0.000924, +0.006557]
- T:F +0.000393 [-0.000577, +0.001363]

#### rawK · curve · 139 users, 3058 observations

- F 83.0935% 0.378381 0.846559
- P 82.8973% 0.378625 0.846360
- A 83.0935% 0.379695 0.844892
- C 83.0935% 0.381443 0.844175
- E 83.1916% 0.377134 0.846658
- T 83.0608% 0.378573 0.846048

- F:P -0.000245 [-0.001521, +0.001031]
- C:A +0.001748 [-0.002500, +0.005997]
- T:E +0.001439 [-0.002583, +0.005461]
- C:T +0.002870 [-0.000817, +0.006556]
- C:F +0.003062 [-0.001090, +0.007214]
- T:F +0.000193 [-0.000699, +0.001085]

#### rawX · instant · 7065 users, 41057 observations

- F 87.8340% 0.316015 0.781337
- P 87.8510% 0.316010 0.781372
- A 87.8535% 0.315938 0.781435
- C 87.8340% 0.316011 0.781412
- E 87.8608% 0.315948 0.781388
- T 87.8364% 0.316020 0.781416

- F:P +0.000006 [-0.000084, +0.000095]
- C:A +0.000073 [-0.000130, +0.000276]
- T:E +0.000072 [-0.000133, +0.000277]
- C:T -0.000009 [-0.000061, +0.000042]
- C:F -0.000005 [-0.000182, +0.000173]
- T:F +0.000005 [-0.000179, +0.000188]

#### rawX · curve · 7065 users, 41057 observations

- F 87.7658% 0.317679 0.777712
- P 87.7585% 0.317671 0.777775
- A 87.7975% 0.317518 0.777949
- C 87.7585% 0.317649 0.777839
- E 87.7999% 0.317533 0.777889
- T 87.7560% 0.317660 0.777844

- F:P +0.000008 [-0.000072, +0.000088]
- C:A +0.000131 [-0.000121, +0.000383]
- T:E +0.000127 [-0.000125, +0.000379]
- C:T -0.000011 [-0.000069, +0.000047]
- C:F -0.000030 [-0.000235, +0.000175]
- T:F -0.000019 [-0.000229, +0.000190]

#### diagnosticK · instant · 139 users, 3058 observations

- B 83.4532% 0.372124 0.852637
- T 83.5186% 0.371749 0.852931
- 0 83.5513% 0.372163 0.852599
- 1 83.5840% 0.372139 0.852629
- 2 83.5513% 0.372150 0.852654

- T:B -0.000375 [-0.000834, +0.000084]
- T:0 -0.000414 [-0.000906, +0.000078]
- T:1 -0.000390 [-0.000853, +0.000073]
- T:2 -0.000401 [-0.000910, +0.000107]

#### diagnosticK · curve · 139 users, 3058 observations

- B 83.0608% 0.378407 0.846143
- T 83.3551% 0.377124 0.846930
- 0 83.0281% 0.378492 0.846106
- 1 83.0608% 0.378449 0.846114
- 2 83.0608% 0.378504 0.846111

- T:B -0.001283 [-0.002548, -0.000017]
- T:0 -0.001368 [-0.002675, -0.000061]
- T:1 -0.001325 [-0.002607, -0.000043]
- T:2 -0.001380 [-0.002750, -0.000009]

#### diagnosticX · instant · 960 users, 5651 observations

- B 88.5153% 0.308020 0.773884
- T 88.5153% 0.307889 0.773878
- 0 88.4976% 0.308044 0.773879
- 1 88.5330% 0.308039 0.773894
- 2 88.4799% 0.308085 0.773772

- T:B -0.000131 [-0.000325, +0.000062]
- T:0 -0.000155 [-0.000345, +0.000034]
- T:1 -0.000150 [-0.000387, +0.000087]
- T:2 -0.000196 [-0.000396, +0.000004]

#### diagnosticX · curve · 960 users, 5651 observations

- B 88.3560% 0.310706 0.767745
- T 88.3737% 0.310490 0.767876
- 0 88.3383% 0.310739 0.767696
- 1 88.3383% 0.310732 0.767749
- 2 88.3560% 0.310775 0.767615

- T:B -0.000215 [-0.000451, +0.000020]
- T:0 -0.000249 [-0.000483, -0.000015]
- T:1 -0.000242 [-0.000524, +0.000041]
- T:2 -0.000285 [-0.000529, -0.000041]

<a id="ad16"></a>
<a id="ad17"></a>

## AD16–17 · Dynamic retrievability and Qwen response associations

[Raw evidence](../../artifacts/text-pilot/ad16/)

On KARL the neural readout multiplying Qwen directly by R had the best Instant point estimate, without reliably beating static Qwen or shuffled R. XES Curve improved over static Qwen but differed little from the behavioral arm. No winner generalizes across domains.

### Data and evaluation

We reused [AD13](dynamics.md#ad09) users and frozen release replay. KARL held-out folds 2, 3 and 4 had 139 users with 3,058 cold-family targets. Training used warm families in the other three development buckets. XES sampled a fixed 320 users per fold, evaluating 960 users with 5,651 observations and training on the other four folds. Domains were fit separately. Sealed buckets and official tests stayed closed. XES remained sampled and the backbone frozen.

Each eligible card uses its latest response state strictly before the query and actual elapsed time to compute power-law mixture R. Target-family, simultaneous and future events are excluded. AD16 works per card. AD17 assigns each card’s current R to every historical event on that card. We pooled three outer folds before averaging neural readout metrics across seeds. Contrasts give event LogLoss (first minus second) and user-clustered influence-function intervals. Bonferroni correction for ten comparisons per group, domain and head gives 99.5% intervals. The last four post hoc neural comparisons use separate 98.75% intervals. Intervals omit training variation. Threshold 0.5, primary head Instant.

### AD16

Cues are character bigrams and trigrams. k is AD13 static fan weight and z the ±1 response. Common controls include ordinary AD13 behavior, static fan, mean R, mean Rz, ΣkR and ΣkR(1−R). L adds Σkz and G adds mean dynamic log fan. A, B, C and U retain G’s density terms and replace its echo. A uses ΣkRz, B redistributes by R within each cue, C uses ΣkR(1−R)z and U uses ΣkRz / ΣkR. Empty sets give zero. Static and dynamic echoes and dynamic density were checked row by row against AD13 caches.

V selects A/B/C solely by Instant loss on three random inner user folds within each outer training fold, seed 16016. KARL chose A/C/B and XES A/B/A. U, a separate global normalization diagnostic excluded from selection, had the lowest point estimate for both heads in both domains. No listed AD16 contrast excluded zero.

### AD17

We reproduced [TXT38 D](covariance.md#txt38) with three time views × first or repeated exposure × three response association terms. O uses behavior only, N character Jaccard and Q Qwen3-Embedding-8B cosine. 0 denotes the original static kernel. No absolute vectors enter. We multiply the centered products in the original covariance and the response deviations weighted by two levels of exp(β(s−1)) by g. A uses R and C uses R(1−R), retaining original denominators. B uses R with corresponding normalization, dividing covariance by ΣR and weighted deviations by Σexp(β(s−1))R. B approximates within-view competition and differs from per-character-cue B. V uses the mechanism selected by AD16. P applies V after shuffling current R separately among single and repeated cards, seed 17017. QR permutes A. QM substitutes mean R over all eligible historical events for the query in A.

Both stages began with CPU FP64 logistic regression with intercept, training-fold standardization, a penalty of 5 times summed squared coefficients and Newton optimization. AD17 also checked the original 75→32→32→2 SiLU residual head using CPU FP32, seeds 2041, 2042, 2043, AdamW 0.002, batch 256, 8 epochs, clipping at 1 and equally weighted dual-head BCE. KARL used TXT36 training-fold calibration. XES fit calibration only on sampled training folds. KARL static Qwen predictions matched warmed-up TXT38 D within maximum absolute error 2.39e−7 per event. Post hoc QA versus NA intervals excluded zero for both KARL heads. XES did not replicate this. QA versus QR failed correction in both domains.

### Timing and reproduction

Summed parallel process times differ from wall time. Historical replay was reused, so raw review throughput is unavailable. Run the [batch job](#archived-source) from the root. See [features](#archived-source) (`ad16_features.py`), [selection and probes](#archived-source) (`ad16.py`), [readout](#archived-source) (`ad17_head.py`), [tests](#archived-source) (`check_ad16_29.py`), [AD16](../../artifacts/text-pilot/ad16/metrics16.json), [AD17](../../artifacts/text-pilot/ad16/metrics17.json) and [neural readout](../../artifacts/text-pilot/ad16/head.json).

K AD16 features took 3.891 seconds. Fold targets [8453, 8999, 9620]. Preparation, inner selection and prediction totaled 5.495 process seconds with 396 Newton updates.

K AD17 features took 9.593 seconds. Fold targets [8453, 8999, 9620]. Preparation, inner selection and prediction totaled 6.261 process seconds with 396 Newton updates.

K readouts used [272, 288, 304] updates per model across folds and 7,796,736 cached target presentations. Fitting including prediction took 9.706 process seconds at 803,321 presentations/process second, totaling 14.539 process seconds with preparation and saving.

X AD16 features took 2.569 seconds. Fold targets [7640, 7454, 7812]. Preparation, inner selection and prediction totaled 1.568 process seconds with 378 Newton updates.

X AD17 features took 6.701 seconds. Fold targets [7640, 7454, 7812]. Preparation, inner selection and prediction totaled 1.132 process seconds with 396 Newton updates.

X readouts used [240, 240, 248] updates per model across folds and 6,596,928 cached target presentations. Fitting including prediction took 7.725 process seconds at 853,995 presentations/process second, totaling 8.246 process seconds with preparation and saving.

Started at ce093612ecf1b232ace6c7c46cd8abb8630e9fc5 with uncommitted changes.

- [K2_16, K3_16, K4_16, X2_16, X3_16, X4_16, featuresK16, featuresK17, featuresX16, featuresX17, metrics16](../../artifacts/sources/experiment-sources/3bd92110b564597afda9c966d607aa7d1d3a1b1c27c2be64da43596d28c9decc/source.zip)
- [K2_17, K3_17, K4_17, X2_17, X3_17, X4_17, head, headK2, headK3, headK4, headX2, headX3, headX4, metrics17](../../artifacts/sources/experiment-sources/5737027cf112765eb6c858d41a54b116a163b5db98f04a4ac00d39a5e9ac2a8a/source.zip)

### metrics16 · K · instant · Accuracy, LogLoss, AUC

- L 83.6167% 0.372030 0.852868
- G 83.6494% 0.372008 0.852883
- A 83.4532% 0.371980 0.852850
- B 83.4532% 0.371483 0.853185
- C 83.7802% 0.371738 0.853119
- U 83.5186% 0.371290 0.853277
- V 83.5186% 0.371851 0.852961

- G:L -0.000022 [-0.000083, +0.000038]
- A:G -0.000028 [-0.000377, +0.000321]
- B:G -0.000526 [-0.001197, +0.000146]
- C:G -0.000270 [-0.000826, +0.000285]
- B:A -0.000497 [-0.001243, +0.000248]
- C:A -0.000242 [-0.001044, +0.000560]
- B:C -0.000255 [-0.000920, +0.000409]
- U:A -0.000690 [-0.001637, +0.000257]
- B:U +0.000193 [-0.000308, +0.000694]
- V:G -0.000157 [-0.000664, +0.000350]

### metrics16 · K · curve · Accuracy, LogLoss, AUC

- L 82.9627% 0.378197 0.846580
- G 82.9627% 0.378168 0.846576
- A 83.0608% 0.378032 0.846721
- B 83.4532% 0.376905 0.847276
- C 83.1589% 0.377823 0.846763
- U 83.2897% 0.376694 0.847412
- V 83.1262% 0.377881 0.846559

- G:L -0.000029 [-0.000116, +0.000059]
- A:G -0.000136 [-0.000783, +0.000510]
- B:G -0.001263 [-0.002756, +0.000230]
- C:G -0.000345 [-0.001224, +0.000533]
- B:A -0.001127 [-0.002651, +0.000397]
- C:A -0.000209 [-0.001460, +0.001042]
- B:C -0.000918 [-0.002336, +0.000500]
- U:A -0.001337 [-0.002962, +0.000288]
- B:U +0.000210 [-0.000625, +0.001045]
- V:G -0.000287 [-0.001362, +0.000788]

### metrics16 · X · instant · Accuracy, LogLoss, AUC

- L 88.4445% 0.307967 0.774101
- G 88.4622% 0.307982 0.774101
- A 88.4622% 0.307974 0.774069
- B 88.4976% 0.307929 0.774117
- C 88.4799% 0.307957 0.774096
- U 88.4976% 0.307805 0.774084
- V 88.4799% 0.307954 0.774119

- G:L +0.000015 [-0.000095, +0.000126]
- A:G -0.000009 [-0.000083, +0.000065]
- B:G -0.000053 [-0.000221, +0.000114]
- C:G -0.000025 [-0.000109, +0.000058]
- B:A -0.000044 [-0.000212, +0.000123]
- C:A -0.000017 [-0.000160, +0.000127]
- B:C -0.000028 [-0.000191, +0.000135]
- U:A -0.000169 [-0.000554, +0.000216]
- B:U +0.000125 [-0.000146, +0.000396]
- V:G -0.000028 [-0.000150, +0.000094]

### metrics16 · X · curve · Accuracy, LogLoss, AUC

- L 88.3560% 0.310661 0.767925
- G 88.3207% 0.310682 0.767837
- A 88.3207% 0.310675 0.767827
- B 88.3560% 0.310620 0.767889
- C 88.3207% 0.310650 0.767877
- U 88.3737% 0.310461 0.767901
- V 88.3207% 0.310661 0.767893

- G:L +0.000021 [-0.000085, +0.000127]
- A:G -0.000006 [-0.000095, +0.000082]
- B:G -0.000061 [-0.000264, +0.000141]
- C:G -0.000032 [-0.000133, +0.000069]
- B:A -0.000055 [-0.000281, +0.000171]
- C:A -0.000025 [-0.000200, +0.000149]
- B:C -0.000029 [-0.000203, +0.000144]
- U:A -0.000214 [-0.000683, +0.000254]
- B:U +0.000159 [-0.000136, +0.000454]
- V:G -0.000021 [-0.000166, +0.000124]

### metrics17 · K · instant · Accuracy, LogLoss, AUC

- O 83.4205% 0.371423 0.853259
- N0 83.6167% 0.373323 0.851742
- NA 83.3551% 0.373588 0.851639
- NB 83.3551% 0.374204 0.851188
- NC 83.1262% 0.373461 0.851835
- NP 83.4859% 0.374039 0.851259
- Q0 83.6167% 0.369152 0.855676
- QA 83.6821% 0.368904 0.856161
- QB 83.7475% 0.369349 0.855571
- QC 83.5186% 0.370790 0.854187
- QP 83.4859% 0.369455 0.855192
- NV 83.1916% 0.373934 0.851552
- QV 83.5513% 0.368669 0.855935

- Q0:N0 -0.004171 [-0.010176, +0.001835]
- QV:Q0 -0.000482 [-0.003301, +0.002336]
- QV:QP -0.000785 [-0.004244, +0.002673]
- QV:NV -0.005264 [-0.010828, +0.000299]
- NV:N0 +0.000611 [-0.002769, +0.003991]
- QA:Q0 -0.000248 [-0.002925, +0.002430]
- QB:Q0 +0.000197 [-0.002768, +0.003161]
- QC:Q0 +0.001638 [-0.001203, +0.004479]
- Q0:O -0.002271 [-0.007891, +0.003349]
- N0:O +0.001900 [-0.002190, +0.005989]

### metrics17 · K · curve · Accuracy, LogLoss, AUC

- O 83.1262% 0.378483 0.846390
- N0 82.8973% 0.380345 0.844437
- NA 83.2570% 0.379020 0.845530
- NB 83.2897% 0.379840 0.844826
- NC 83.2243% 0.378729 0.846374
- NP 82.8646% 0.381223 0.843719
- Q0 83.2570% 0.375682 0.849037
- QA 83.2570% 0.373789 0.850722
- QB 83.2570% 0.374479 0.849902
- QC 83.1916% 0.376041 0.849009
- QP 83.1262% 0.376000 0.848415
- NV 83.1262% 0.379438 0.845599
- QV 83.3551% 0.373519 0.850854

- Q0:N0 -0.004663 [-0.011614, +0.002287]
- QV:Q0 -0.002163 [-0.007021, +0.002695]
- QV:QP -0.002481 [-0.007629, +0.002666]
- QV:NV -0.005920 [-0.012093, +0.000253]
- NV:N0 -0.000907 [-0.006372, +0.004559]
- QA:Q0 -0.001893 [-0.006560, +0.002774]
- QB:Q0 -0.001203 [-0.005814, +0.003408]
- QC:Q0 +0.000359 [-0.004065, +0.004783]
- Q0:O -0.002802 [-0.009568, +0.003964]
- N0:O +0.001861 [-0.002066, +0.005789]

### metrics17 · X · instant · Accuracy, LogLoss, AUC

- O 88.4268% 0.307582 0.774990
- N0 88.2853% 0.309550 0.771963
- NA 88.3560% 0.308814 0.772211
- NB 88.3383% 0.308603 0.772808
- NC 88.3737% 0.308838 0.772697
- NP 88.2853% 0.309564 0.771415
- Q0 88.2322% 0.310468 0.771625
- QA 88.4268% 0.308394 0.773231
- QB 88.3737% 0.308627 0.773165
- QC 88.3207% 0.309254 0.772629
- QP 88.3207% 0.309189 0.772719
- NV 88.2676% 0.308544 0.772874
- QV 88.4091% 0.308552 0.773114

- Q0:N0 +0.000918 [-0.001580, +0.003416]
- QV:Q0 -0.001916 [-0.004102, +0.000270]
- QV:QP -0.000637 [-0.002564, +0.001289]
- QV:NV +0.000007 [-0.001778, +0.001793]
- NV:N0 -0.001005 [-0.002612, +0.000601]
- QA:Q0 -0.002074 [-0.004267, +0.000119]
- QB:Q0 -0.001841 [-0.004149, +0.000467]
- QC:Q0 -0.001214 [-0.002996, +0.000569]
- Q0:O +0.002886 [+0.000489, +0.005282]
- N0:O +0.001968 [+0.000245, +0.003690]

### metrics17 · X · curve · Accuracy, LogLoss, AUC

- O 88.2499% 0.310478 0.768374
- N0 88.1083% 0.312656 0.764840
- NA 88.3030% 0.311149 0.766604
- NB 88.3207% 0.311051 0.767175
- NC 88.3914% 0.311359 0.766535
- NP 88.1437% 0.312683 0.764369
- Q0 88.1260% 0.313523 0.765098
- QA 88.3560% 0.310718 0.767955
- QB 88.3030% 0.311061 0.767713
- QC 88.3383% 0.311764 0.766756
- QP 88.1260% 0.312269 0.766134
- NV 88.3030% 0.310929 0.767180
- QV 88.4091% 0.310915 0.767756

- Q0:N0 +0.000867 [-0.001656, +0.003390]
- QV:Q0 -0.002608 [-0.005079, -0.000137]
- QV:QP -0.001354 [-0.003591, +0.000882]
- QV:NV -0.000014 [-0.001801, +0.001773]
- NV:N0 -0.001727 [-0.003661, +0.000207]
- QA:Q0 -0.002806 [-0.005285, -0.000326]
- QB:Q0 -0.002463 [-0.004958, +0.000033]
- QC:Q0 -0.001759 [-0.003871, +0.000352]
- Q0:O +0.003045 [+0.000586, +0.005505]
- N0:O +0.002178 [+0.000348, +0.004008]

### head · K · instant · Accuracy, LogLoss, AUC

- O 83.4532% 0.369877 0.854223
- N0 83.4532% 0.370819 0.853551
- NA 83.1589% 0.370280 0.854007
- NB 83.2025% 0.370654 0.853665
- NC 83.3878% 0.370024 0.854167
- Q0 83.9438% 0.367012 0.857451
- QA 83.8893% 0.366489 0.858118
- QB 83.9438% 0.367042 0.857561
- QC 83.6385% 0.368201 0.856002
- QP 83.8893% 0.367611 0.856815
- QR 83.9765% 0.367254 0.857263
- QM 83.8784% 0.367056 0.857420
- NV 83.2788% 0.370268 0.854106
- QV 83.7911% 0.366606 0.857732

- Q0:N0 -0.003806 [-0.008167, +0.000554]
- QV:Q0 -0.000406 [-0.001945, +0.001132]
- QV:QP -0.001006 [-0.002590, +0.000579]
- QV:NV -0.003663 [-0.007462, +0.000137]
- NV:N0 -0.000550 [-0.002110, +0.001010]
- QA:Q0 -0.000523 [-0.001697, +0.000651]
- QB:Q0 +0.000030 [-0.001220, +0.001280]
- QC:Q0 +0.001189 [-0.001341, +0.003719]
- Q0:O -0.002865 [-0.007613, +0.001883]
- N0:O +0.000941 [-0.000797, +0.002679]
- QA:QR -0.000765 [-0.001966, +0.000437]
- QA:QM -0.000566 [-0.001613, +0.000480]
- QA:O -0.003388 [-0.007603, +0.000827]
- QA:NA -0.003791 [-0.007431, -0.000151]

### head · K · curve · Accuracy, LogLoss, AUC

- O 83.3224% 0.372011 0.852008
- N0 83.1262% 0.373074 0.850938
- NA 83.2788% 0.372317 0.851813
- NB 83.2352% 0.373040 0.851018
- NC 83.3115% 0.371714 0.852447
- Q0 83.8129% 0.369468 0.854518
- QA 83.9656% 0.368195 0.855803
- QB 83.8675% 0.368738 0.855092
- QC 83.7148% 0.369676 0.854202
- QP 83.8129% 0.369848 0.854154
- QR 83.8129% 0.369471 0.854641
- QM 83.7802% 0.369193 0.854823
- NV 83.3769% 0.372353 0.851844
- QV 83.8457% 0.368173 0.855471

- Q0:N0 -0.003606 [-0.008451, +0.001239]
- QV:Q0 -0.001295 [-0.003521, +0.000931]
- QV:QP -0.001675 [-0.003904, +0.000554]
- QV:NV -0.004181 [-0.008764, +0.000403]
- NV:N0 -0.000721 [-0.003171, +0.001730]
- QA:Q0 -0.001273 [-0.003090, +0.000544]
- QB:Q0 -0.000730 [-0.002809, +0.001348]
- QC:Q0 +0.000209 [-0.002574, +0.002991]
- Q0:O -0.002543 [-0.007819, +0.002733]
- N0:O +0.001063 [-0.001031, +0.003156]
- QA:QR -0.001276 [-0.003166, +0.000614]
- QA:QM -0.000998 [-0.002766, +0.000770]
- QA:O -0.003816 [-0.008879, +0.001246]
- QA:NA -0.004123 [-0.008238, -0.000007]

### head · X · instant · Accuracy, LogLoss, AUC

- O 88.3089% 0.308864 0.773373
- N0 88.2617% 0.309691 0.772243
- NA 88.3324% 0.309056 0.772879
- NB 88.2440% 0.308892 0.773287
- NC 88.2558% 0.309115 0.773247
- Q0 88.2853% 0.309924 0.772028
- QA 88.2617% 0.308964 0.773389
- QB 88.2440% 0.309064 0.773352
- QC 88.2617% 0.309291 0.773101
- QP 88.2263% 0.309749 0.772061
- QR 88.2204% 0.309764 0.772045
- QM 88.2794% 0.309787 0.771956
- NV 88.2617% 0.308971 0.773273
- QV 88.2558% 0.309009 0.773436

- Q0:N0 +0.000233 [-0.001270, +0.001736]
- QV:Q0 -0.000915 [-0.002203, +0.000372]
- QV:QP -0.000740 [-0.002033, +0.000552]
- QV:NV +0.000037 [-0.001387, +0.001462]
- NV:N0 -0.000719 [-0.002012, +0.000573]
- QA:Q0 -0.000960 [-0.002180, +0.000261]
- QB:Q0 -0.000860 [-0.002215, +0.000495]
- QC:Q0 -0.000633 [-0.001781, +0.000516]
- Q0:O +0.001060 [-0.000411, +0.002531]
- N0:O +0.000827 [-0.000385, +0.002038]
- QA:QR -0.000800 [-0.001880, +0.000279]
- QA:QM -0.000823 [-0.001860, +0.000214]
- QA:O +0.000100 [-0.001407, +0.001607]
- QA:NA -0.000092 [-0.001345, +0.001161]

### head · X · curve · Accuracy, LogLoss, AUC

- O 88.1496% 0.313656 0.763832
- N0 88.1024% 0.314713 0.762096
- NA 88.1496% 0.313507 0.764024
- NB 88.1378% 0.313285 0.764603
- NC 88.0965% 0.313868 0.763791
- Q0 88.1614% 0.315010 0.762042
- QA 88.2440% 0.313418 0.764633
- QB 88.2027% 0.313585 0.764566
- QC 88.1024% 0.314040 0.763636
- QP 88.1142% 0.314724 0.762295
- QR 88.1142% 0.314699 0.762398
- QM 88.1555% 0.314781 0.762109
- NV 88.0906% 0.313407 0.764453
- QV 88.1968% 0.313520 0.764570

- Q0:N0 +0.000297 [-0.001404, +0.001998]
- QV:Q0 -0.001490 [-0.003043, +0.000062]
- QV:QP -0.001204 [-0.002781, +0.000373]
- QV:NV +0.000113 [-0.001460, +0.001686]
- NV:N0 -0.001306 [-0.002882, +0.000269]
- QA:Q0 -0.001592 [-0.003077, -0.000107]
- QB:Q0 -0.001425 [-0.003037, +0.000188]
- QC:Q0 -0.000970 [-0.002360, +0.000421]
- Q0:O +0.001354 [-0.000245, +0.002953]
- N0:O +0.001057 [-0.000320, +0.002435]
- QA:QR -0.001282 [-0.002620, +0.000057]
- QA:QM -0.001363 [-0.002640, -0.000086]
- QA:O -0.000238 [-0.002010, +0.001534]
- QA:NA -0.000089 [-0.001493, +0.001316]

<a id="ad18"></a>

## AD18 · Real-time retrievability versus interval-only decay

[Raw evidence](../../artifacts/text-pilot/ad18/)

This replication focuses on new XES users outside the AD13–17 sample. Real R beat static and both mismatched controls on Curve in the added sample. Instant failed correction. KARL point estimates favored R more strongly. Neither domain confirmed an advantage over a common exponential or power law or behavior alone. Worse mismatched predictions cannot justify deploying a more complex model.

### Training and timing

We reused [AD17](dynamics.md#ad16) Qwen3-Embedding-8B caches and frozen release RWKV. O uses behavior, Q static Qwen and R direct multiplication by per-card real-time retrievability. P shuffles computed R separately within single and repeated cards. S swaps curve parameters within those strata, retaining actual elapsed time since each card’s last response. Strata may contain one candidate. Only strictly earlier events from other families qualify. Each card’s latest response state supplies one weight broadcast to all eligible events on that card. All arms retain TXT38 D’s six views, covariance, two weighted response deviations and original denominators. No absolute vectors enter.

E uses 2^(−t/h) and W uses 1/(1+t/h). Candidate half-lives were 1 minute, 10 minutes, 1 hour, 6 hours, 1 day, 7 days, 30 days and 180 days. Each outer fold split training users into three inner folds with seed 18018. Calibration used inner training labels only. Identical neural readouts with seed 2041 selected exponential and power-law half-lives separately by pooled inner Instant event loss. Both heads share each selection. Only one power-law shape was tested. KARL outer folds 2, 3 and 4 chose E/W of 1 hour/1 hour, 180 days/180 days and 180 days/30 days. XES chose 7 days/1 minute, 1 minute/1 minute and 1 minute/1 minute. Frequent grid boundaries preclude interpreting these as true memory lifetimes.

Outer fits fixed 75→32→32→2 SiLU, CPU FP32, equally weighted dual-head BCE, AdamW 0.002, clipping at 1, batch 256, 8 epochs and seeds 2041–2043. KARL used TXT36 training-fold calibration and held out cold-family users. XES calibrated on original panel training users only and kept four-fold training. O/Q/R/P reproduced AD17 event by event on original K and X. New XES panel Y excluded AD13 users from each evaluation fold, sampled 640 users without replacement with seed 18000 plus fold number and directly applied saved X heads. These users were new to this mechanism comparison only. Earlier full XES development work may have covered them. XY pools both panels and provides no third independent validation. Official tests and the KARL reserved bucket stayed closed.

We pooled three folds per seed before averaging metrics, with accuracy threshold 0.5. Instant event LogLoss was primary and Curve secondary. User-clustered influence-function normal intervals adjust six comparisons per panel, head and metric to 99.17%, excluding training variation and correction across panels or past experiments. Rank sums checked AUC and direct recomputation checked loss and accuracy. Before scoring we fixed an XES feature/output naming collision, rebuilt features and loaded saved models separately. New user results never informed tuning.

### Reproduction

Run the [batch job](#archived-source) from the root with upstream caches. See [new user replay](#archived-source) (`ad18_replay.py`), [decay and features](#archived-source) (`ad18_features.py`), [training](#archived-source) (`ad18.py`), [scoring](#archived-source) (`score_ad18.py`), [checks](#archived-source) (`check_ad16_29.py`) and [full metrics](../../artifacts/text-pilot/ad18/metrics.json). Fold JSON files in the same directory record timing and training and validation counts per model and inner fold.

New user replay processed 593,460 raw reviews in 463.493 process seconds at 1280.41 reviews/process second with maximum probability error 3.58e-07. Feature generation took 12.050 process seconds, new user inference including loading 1.021 process seconds and scoring 0.412 seconds. Summed parallel times differ from wall time.

K outer targets [8453, 8999, 9620]. Inner and outer folds totaled 207 fits, 46,048 updates and 11,478,528 cached target presentations. Fitting including validation took 21.664 process seconds at 529,840 presentations/process second, totaling 31.170 process seconds with preparation and saving.

X outer targets [7640, 7454, 7812]. Inner and outer folds totaled 207 fits, 38,968 updates and 9,712,144 cached target presentations. Fitting including validation took 22.136 process seconds at 438,759 presentations/process second, totaling 23.101 process seconds with preparation and saving.

All processes started at ce093612ecf1b232ace6c7c46cd8abb8630e9fc5 with uncommitted changes.

- [K2, K3, K4, X2, X3, X4](../../artifacts/sources/experiment-sources/e7e8e53085b280a968b811b85f992d19d18137aec4bc019415696c4ab1f5fb6c/source.zip)
- [Y2, Y3, Y4, featuresX, metrics](../../artifacts/sources/experiment-sources/e3c54df0eb090896c3c3f9d6c54b77fc7bafa71c88f1e56f092c1b32dc45de3e/source.zip)
- [features2, features3, features4](../../artifacts/sources/experiment-sources/1361f321f047aabfde42a19972b648e6cc1e0ac3acb06085b2474d7bdc777b90/source.zip)
- [featuresK](../../artifacts/sources/experiment-sources/eb2596d4aa96cd12c6db1497e811fe9c30f51315552498b74ee4ec5d84b0260f/source.zip)
- [h2, h3, h4](../../artifacts/sources/experiment-sources/404f47e752b30ef2715fc8bfffe2722e87428f3b69d8e4a75b4333d79bbbdbc9/source.zip)

### K · instant · 139 users, 3058 events, 654 failures

Accuracy, LogLoss and AUC, followed by loss differences (first minus second) and adjusted intervals.

- O 83.4532% 0.369877 0.854223
- Q 83.9438% 0.367012 0.857451
- E 83.6494% 0.368534 0.856032
- W 83.6821% 0.368381 0.856243
- R 83.8893% 0.366489 0.858118
- P 83.9765% 0.367254 0.857263
- S 83.9111% 0.366980 0.857488

- R:Q -0.000523 [-0.001627, +0.000581]
- R:E -0.002045 [-0.004259, +0.000169]
- R:W -0.001891 [-0.004040, +0.000258]
- R:P -0.000765 [-0.002034, +0.000505]
- R:S -0.000490 [-0.001574, +0.000594]
- R:O -0.003388 [-0.007840, +0.001064]

### K · curve · 139 users, 3058 events, 654 failures

Accuracy, LogLoss and AUC, followed by loss differences (first minus second) and adjusted intervals.

- O 83.3224% 0.372011 0.852008
- Q 83.8129% 0.369468 0.854518
- E 83.7911% 0.370426 0.853581
- W 83.8020% 0.370384 0.853652
- R 83.9656% 0.368195 0.855803
- P 83.8129% 0.369471 0.854641
- S 83.6930% 0.369383 0.854576

- R:Q -0.001273 [-0.002981, +0.000435]
- R:E -0.002231 [-0.005260, +0.000798]
- R:W -0.002189 [-0.005096, +0.000719]
- R:P -0.001276 [-0.003272, +0.000720]
- R:S -0.001188 [-0.002912, +0.000535]
- R:O -0.003816 [-0.009163, +0.001531]

### Y · instant · 1920 users, 10867 events, 1361 failures

Accuracy, LogLoss and AUC, followed by loss differences (first minus second) and adjusted intervals.

- O 87.6967% 0.322641 0.770051
- Q 87.6630% 0.323146 0.769391
- E 87.7059% 0.322443 0.770531
- W 87.6998% 0.322615 0.770151
- R 87.6568% 0.322508 0.770980
- P 87.6722% 0.323203 0.769271
- S 87.6722% 0.323007 0.769591

- R:Q -0.000639 [-0.001440, +0.000163]
- R:E +0.000064 [-0.000977, +0.001105]
- R:W -0.000108 [-0.001195, +0.000979]
- R:P -0.000696 [-0.001519, +0.000128]
- R:S -0.000500 [-0.001315, +0.000316]
- R:O -0.000134 [-0.001221, +0.000953]

### Y · curve · 1920 users, 10867 events, 1361 failures

Accuracy, LogLoss and AUC, followed by loss differences (first minus second) and adjusted intervals.

- O 87.6998% 0.324438 0.766550
- Q 87.7243% 0.325062 0.765563
- E 87.7028% 0.324141 0.767128
- W 87.7059% 0.324350 0.766793
- R 87.7488% 0.323947 0.768202
- P 87.7274% 0.325105 0.765580
- S 87.7366% 0.324940 0.765711

- R:Q -0.001115 [-0.002074, -0.000156]
- R:E -0.000193 [-0.001379, +0.000993]
- R:W -0.000402 [-0.001618, +0.000814]
- R:P -0.001158 [-0.002151, -0.000165]
- R:S -0.000992 [-0.001963, -0.000022]
- R:O -0.000491 [-0.001714, +0.000732]

### X · instant · 960 users, 5651 events, 655 failures

Accuracy, LogLoss and AUC, followed by loss differences (first minus second) and adjusted intervals.

- O 88.3089% 0.308864 0.773373
- Q 88.2853% 0.309924 0.772028
- E 88.2912% 0.309114 0.773606
- W 88.3383% 0.308850 0.773557
- R 88.2617% 0.308964 0.773389
- P 88.2204% 0.309764 0.772045
- S 88.2794% 0.310003 0.771870

- R:Q -0.000960 [-0.002107, +0.000187]
- R:E -0.000150 [-0.001755, +0.001455]
- R:W +0.000114 [-0.001468, +0.001697]
- R:P -0.000800 [-0.001940, +0.000340]
- R:S -0.001039 [-0.002215, +0.000138]
- R:O +0.000100 [-0.001492, +0.001692]

### X · curve · 960 users, 5651 events, 655 failures

Accuracy, LogLoss and AUC, followed by loss differences (first minus second) and adjusted intervals.

- O 88.1496% 0.313656 0.763832
- Q 88.1614% 0.315010 0.762042
- E 88.1437% 0.314050 0.763968
- W 88.1614% 0.313654 0.763853
- R 88.2440% 0.313418 0.764633
- P 88.1142% 0.314699 0.762398
- S 88.0965% 0.315119 0.761789

- R:Q -0.001592 [-0.002988, -0.000196]
- R:E -0.000632 [-0.002540, +0.001275]
- R:W -0.000237 [-0.002084, +0.001611]
- R:P -0.001282 [-0.002695, +0.000132]
- R:S -0.001701 [-0.003142, -0.000260]
- R:O -0.000238 [-0.002110, +0.001634]

### XY · instant · 2880 users, 16518 events, 2016 failures

Accuracy, LogLoss and AUC, followed by loss differences (first minus second) and adjusted intervals.

- O 87.9061% 0.317928 0.771131
- Q 87.8759% 0.318623 0.770264
- E 87.9061% 0.317883 0.771536
- W 87.9182% 0.317906 0.771261
- R 87.8637% 0.317874 0.771791
- P 87.8597% 0.318606 0.770189
- S 87.8799% 0.318558 0.770347

- R:Q -0.000749 [-0.001406, -0.000091]
- R:E -0.000009 [-0.000887, +0.000869]
- R:W -0.000032 [-0.000929, +0.000865]
- R:P -0.000731 [-0.001399, -0.000064]
- R:S -0.000684 [-0.001355, -0.000013]
- R:O -0.000054 [-0.000952, +0.000845]

### XY · curve · 2880 users, 16518 events, 2016 failures

Accuracy, LogLoss and AUC, followed by loss differences (first minus second) and adjusted intervals.

- O 87.8537% 0.320750 0.765642
- Q 87.8738% 0.321623 0.764397
- E 87.8537% 0.320688 0.766082
- W 87.8617% 0.320691 0.765813
- R 87.9182% 0.320345 0.767035
- P 87.8597% 0.321545 0.764533
- S 87.8597% 0.321580 0.764415

- R:Q -0.001278 [-0.002069, -0.000487]
- R:E -0.000343 [-0.001360, +0.000674]
- R:W -0.000346 [-0.001365, +0.000674]
- R:P -0.001200 [-0.002013, -0.000387]
- R:S -0.001235 [-0.002041, -0.000428]
- R:O -0.000405 [-0.001433, +0.000624]

<a id="ad19"></a>

## AD19 · Time baseline and per-card memory deviations

[Raw evidence](../../artifacts/text-pilot/ad19/)

A separate deviation channel helped Curve on the new XES panel, but permuting within similar intervals, review stages and latest correctness gave similar results. Post hoc deviations grouped only by interval and latest correctness also retained gains. Additional value from finer card information remains unconfirmed. Equivalence was untested. KARL showed no reliable differences and original R still had the lowest Instant point estimate.

### Methods

We reused the [AD18](dynamics.md#ad18) frozen release model, Qwen3-Embedding-8B, history filters and training users. K trains on warm KARL families and holds out cold ones. X is the original XES panel and Y the AD18 expansion. X and Y use identical models and XY pools both. Y was excluded from training but evaluated in AD18. Official tests and sealed buckets stayed closed. Domains were fit independently.

Each query excludes same-family, simultaneous and future events. For each historical card, t is seconds since its last response and R the current retrievability from that state. Both broadcast to all eligible events on that card. We clipped floor(2 log₂(1+t)) to 64 bins. Using only outer training users, we estimated μ(t) as the historical event-weighted mean R per bin, interpolating empty bins by index and extending nearest nonempty values at boundaries. D = R−μ(t) has zero weighted mean within training bins. This does not ensure independence from continuous time, other behavioral variables or nonlinearly transformed features.

We retained TXT38 D’s six windows and three response channels. We verified T+D equals the original R echo at linear summation before applying asinh separately to covariances. Dual channels use spare slots in the same 75-dimensional input, leaving parameter counts unchanged. J and T have different active input counts. P and S better assess genuine pairing effects.

- O uses behavior alone, T weights by μ alone, R uses live probability, D uses only per-card deviation and J inputs both T and D.
- P permutes D within query by interval bin and single or repeated card status. S also matches latest correctness. Users, behavioral history and actual timing stay fixed. Repeated events on one card share the permutation. Seed 19019.
- Post hoc ν(t,y) is training users’ mean R by interval bin and latest correctness. C uses only ν−μ, H inputs T and C, and F uses only R−ν. All retain behavioral inputs and Qwen response associations. Inference can look up C, though its training table still comes from frozen model R. The C versus D interval crosses zero, which cannot establish equivalence.
- Correctness contributes to both weights and historical response values and may encode practice scheduling, difficulty or local response patterns. Predictive gains cannot establish that reviewing one card changes memory for another.

Each fold used 75→32→32→2 SiLU, CPU FP32, seeds 2041–2043, AdamW 0.002, batch 256, 8 epochs, gradient clipping at 1 and equally weighted dual-head BCE. Instant was primary and Curve secondary. We pooled three folds before averaging seeds, with accuracy threshold 0.5. Paired user-clustered influence-function normal intervals adjust six comparisons per panel, head and metric to 99.17%. Post hoc analyses use separate families without cross-round correction. Intervals omit retraining variation. Original O and R and supplementary D and J rerun probabilities matched per event within 1e−6. Rank sums and direct calculations independently verified metrics.

### Timing and reproduction

Run the [batch job](#archived-source) from the repository root with AD18 and upstream caches. See [features](#archived-source) (`ad19_features.py`), [training](#archived-source) (`ad19.py`), [scoring](#archived-source) (`score_ad19.py`), [tests](#archived-source) (`check_ad16_29.py`), [primary results](../../artifacts/text-pilot/ad19/metrics.json) and [post hoc controls](../../artifacts/text-pilot/ad19/conditional/metrics.json). Summed process seconds differ from wall time. The backbone was never replayed. We fixed an XES accumulator size mismatch on initial conditional grouping and reran everything from features through scoring. Only final runs count below.

ad19 K training targets [8453, 8999, 9620], updates per model [272, 288, 304]. Across 63 fits and 4,548,096 cached target presentations, fitting including prediction took 7.111 process seconds at 639,622 presentations/process second, totaling 11.828 process seconds with preparation and saving.

ad19 X training targets [7640, 7454, 7812], updates per model [240, 240, 248]. Across 63 fits and 3,848,208 cached target presentations, fitting including prediction took 9.229 process seconds at 416,954 presentations/process second, totaling 11.057 process seconds with preparation and saving.

ad19 features took 11.572 process seconds and scoring 0.412 seconds.

conditional K training targets [8453, 8999, 9620], updates per model [272, 288, 304]. Across 45 fits and 3,248,640 cached target presentations, fitting including prediction took 5.550 process seconds at 585,340 presentations/process second, totaling 13.363 process seconds with preparation and saving.

conditional X training targets [7640, 7454, 7812], updates per model [240, 240, 248]. Across 45 fits and 2,748,720 cached target presentations, fitting including prediction took 4.059 process seconds at 677,266 presentations/process second, totaling 5.546 process seconds with preparation and saving.

conditional features took 12.740 process seconds and scoring 0.420 seconds.

All processes started at ce093612ecf1b232ace6c7c46cd8abb8630e9fc5 with uncommitted changes.

- [K2.json, K3.json, K4.json, featuresK.json, featuresX.json, featuresY.json](../../artifacts/sources/experiment-sources/e4ecf317689e5755ea3d10150b1686e802a1bbb95e40e7e1db3511de657b1dd2/source.zip)
- [X2.json, X3.json, X4.json, metrics.json, conditional/K2.json, conditional/K3.json, conditional/K4.json, conditional/X2.json, conditional/X3.json, conditional/X4.json, conditional/featuresK.json, conditional/featuresX.json, conditional/featuresY.json, conditional/metrics.json](../../artifacts/sources/experiment-sources/7666fa98bc00d1af3c09c7c3b2191fb6b401edab5aceee5744f143bc8b498b3c/source.zip)

### ad19 · K · instant · 139 users, 3058 events

Accuracy, LogLoss and AUC, followed by loss differences (first minus second) and adjusted intervals.

- O 83.4532% 0.369877 0.854223
- T 83.9547% 0.366987 0.857502
- R 83.8893% 0.366489 0.858118
- D 83.2134% 0.368967 0.854897
- J 84.0310% 0.366920 0.857558
- P 83.9547% 0.367277 0.857295
- S 83.9220% 0.366985 0.857686

- J:T -0.000067 [-0.000900, +0.000767]
- J:P -0.000357 [-0.001125, +0.000411]
- J:S -0.000065 [-0.000361, +0.000230]
- J:R +0.000430 [-0.000457, +0.001318]
- R:T -0.000497 [-0.001489, +0.000495]
- J:O -0.002958 [-0.007555, +0.001640]

### ad19 · K · curve · 139 users, 3058 events

Accuracy, LogLoss and AUC, followed by loss differences (first minus second) and adjusted intervals.

- O 83.3224% 0.372011 0.852008
- T 83.7911% 0.369426 0.854545
- R 83.9656% 0.368195 0.855803
- D 83.5949% 0.370143 0.853233
- J 83.8239% 0.368310 0.855494
- P 83.7366% 0.369869 0.854251
- S 83.8457% 0.368484 0.855568

- J:T -0.001116 [-0.003011, +0.000779]
- J:P -0.001558 [-0.003566, +0.000450]
- J:S -0.000174 [-0.001024, +0.000676]
- J:R +0.000115 [-0.001097, +0.001327]
- R:T -0.001231 [-0.002820, +0.000358]
- J:O -0.003701 [-0.009381, +0.001979]

### ad19 · Y · instant · 1920 users, 10867 events

Accuracy, LogLoss and AUC, followed by loss differences (first minus second) and adjusted intervals.

- O 87.6967% 0.322641 0.770051
- T 87.6599% 0.323055 0.769518
- R 87.6568% 0.322508 0.770980
- D 87.6568% 0.321994 0.771791
- J 87.6292% 0.322238 0.771566
- P 87.6783% 0.323167 0.769561
- S 87.6169% 0.322197 0.771765

- J:T -0.000817 [-0.001756, +0.000121]
- J:P -0.000929 [-0.001903, +0.000044]
- J:S +0.000041 [-0.000112, +0.000194]
- J:R -0.000270 [-0.000673, +0.000133]
- R:T -0.000548 [-0.001325, +0.000230]
- J:O -0.000403 [-0.001616, +0.000809]

### ad19 · Y · curve · 1920 users, 10867 events

Accuracy, LogLoss and AUC, followed by loss differences (first minus second) and adjusted intervals.

- O 87.6998% 0.324438 0.766550
- T 87.7274% 0.324965 0.765718
- R 87.7488% 0.323947 0.768202
- D 87.6967% 0.323207 0.769518
- J 87.7611% 0.323541 0.768977
- P 87.7090% 0.325076 0.765659
- S 87.7335% 0.323504 0.769169

- J:T -0.001424 [-0.002584, -0.000264]
- J:P -0.001535 [-0.002742, -0.000329]
- J:S +0.000037 [-0.000143, +0.000217]
- J:R -0.000406 [-0.000889, +0.000077]
- R:T -0.001017 [-0.001951, -0.000084]
- J:O -0.000897 [-0.002263, +0.000468]

### ad19 · X · instant · 960 users, 5651 events

Accuracy, LogLoss and AUC, followed by loss differences (first minus second) and adjusted intervals.

- O 88.3089% 0.308864 0.773373
- T 88.2853% 0.309882 0.772032
- R 88.2617% 0.308964 0.773389
- D 88.2971% 0.308688 0.773943
- J 88.2263% 0.309176 0.773151
- P 88.1673% 0.310260 0.771700
- S 88.2440% 0.309107 0.773200

- J:T -0.000706 [-0.002037, +0.000625]
- J:P -0.001084 [-0.002497, +0.000330]
- J:S +0.000069 [-0.000117, +0.000256]
- J:R +0.000212 [-0.000299, +0.000724]
- R:T -0.000918 [-0.002037, +0.000200]
- J:O +0.000312 [-0.001437, +0.002061]

### ad19 · X · curve · 960 users, 5651 events

Accuracy, LogLoss and AUC, followed by loss differences (first minus second) and adjusted intervals.

- O 88.1496% 0.313656 0.763832
- T 88.1083% 0.314937 0.762097
- R 88.2440% 0.313418 0.764633
- D 88.0965% 0.312981 0.765349
- J 88.1732% 0.313579 0.764368
- P 88.0729% 0.315350 0.761671
- S 88.1732% 0.313505 0.764408

- J:T -0.001358 [-0.003022, +0.000306]
- J:P -0.001770 [-0.003543, +0.000002]
- J:S +0.000074 [-0.000147, +0.000295]
- J:R +0.000161 [-0.000499, +0.000822]
- R:T -0.001519 [-0.002897, -0.000141]
- J:O -0.000077 [-0.002104, +0.001951]

### ad19 · XY · instant · 2880 users, 16518 events

Accuracy, LogLoss and AUC, followed by loss differences (first minus second) and adjusted intervals.

- O 87.9061% 0.317928 0.771131
- T 87.8738% 0.318549 0.770355
- R 87.8637% 0.317874 0.771791
- D 87.8759% 0.317442 0.772511
- J 87.8335% 0.317769 0.772103
- P 87.8456% 0.318752 0.770285
- S 87.8315% 0.317719 0.772246

- J:T -0.000779 [-0.001546, -0.000012]
- J:P -0.000982 [-0.001785, -0.000180]
- J:S +0.000051 [-0.000068, +0.000170]
- J:R -0.000105 [-0.000423, +0.000213]
- R:T -0.000674 [-0.001313, -0.000035]
- J:O -0.000159 [-0.001156, +0.000839]

### ad19 · XY · curve · 2880 users, 16518 events

Accuracy, LogLoss and AUC, followed by loss differences (first minus second) and adjusted intervals.

- O 87.8537% 0.320750 0.765642
- T 87.8577% 0.321534 0.764528
- R 87.9182% 0.320345 0.767035
- D 87.8335% 0.319708 0.768169
- J 87.9021% 0.320133 0.767486
- P 87.8335% 0.321749 0.764341
- S 87.8839% 0.320083 0.767628

- J:T -0.001401 [-0.002353, -0.000449]
- J:P -0.001616 [-0.002614, -0.000617]
- J:S +0.000050 [-0.000091, +0.000190]
- J:R -0.000212 [-0.000602, +0.000178]
- R:T -0.001189 [-0.001963, -0.000415]
- J:O -0.000617 [-0.001752, +0.000518]

### conditional · K · instant · 139 users, 3058 events

Accuracy, LogLoss and AUC, followed by loss differences (first minus second) and adjusted intervals.

- O 83.4532% 0.369877 0.854223
- T 83.9547% 0.366987 0.857502
- R 83.8893% 0.366489 0.858118
- D 83.2134% 0.368967 0.854897
- J 84.0310% 0.366920 0.857558
- C 83.3551% 0.369144 0.855103
- H 83.9438% 0.366854 0.857725
- F 83.3551% 0.369452 0.854687

- J:H +0.000066 [-0.000480, +0.000612]
- D:C -0.000178 [-0.001428, +0.001073]
- C:O -0.000733 [-0.002595, +0.001129]
- F:O -0.000425 [-0.001552, +0.000701]
- H:T -0.000133 [-0.000871, +0.000605]
- D:O -0.000911 [-0.003116, +0.001294]

### conditional · K · curve · 139 users, 3058 events

Accuracy, LogLoss and AUC, followed by loss differences (first minus second) and adjusted intervals.

- O 83.3224% 0.372011 0.852008
- T 83.7911% 0.369426 0.854545
- R 83.9656% 0.368195 0.855803
- D 83.5949% 0.370143 0.853233
- J 83.8239% 0.368310 0.855494
- C 83.5513% 0.370700 0.853414
- H 83.8893% 0.369063 0.854910
- F 83.6385% 0.371594 0.852571

- J:H -0.000753 [-0.001966, +0.000461]
- D:C -0.000558 [-0.002663, +0.001547]
- C:O -0.001311 [-0.004387, +0.001765]
- F:O -0.000417 [-0.003917, +0.003084]
- H:T -0.000363 [-0.002098, +0.001371]
- D:O -0.001869 [-0.005606, +0.001869]

### conditional · Y · instant · 1920 users, 10867 events

Accuracy, LogLoss and AUC, followed by loss differences (first minus second) and adjusted intervals.

- O 87.6967% 0.322641 0.770051
- T 87.6599% 0.323055 0.769518
- R 87.6568% 0.322508 0.770980
- D 87.6568% 0.321994 0.771791
- J 87.6292% 0.322238 0.771566
- C 87.6599% 0.321917 0.772089
- H 87.6384% 0.322319 0.771577
- F 87.7090% 0.322880 0.769692

- J:H -0.000082 [-0.000641, +0.000478]
- D:C +0.000077 [-0.000425, +0.000579]
- C:O -0.000725 [-0.001587, +0.000138]
- F:O +0.000238 [-0.000245, +0.000722]
- H:T -0.000736 [-0.001668, +0.000196]
- D:O -0.000647 [-0.001507, +0.000213]

### conditional · Y · curve · 1920 users, 10867 events

Accuracy, LogLoss and AUC, followed by loss differences (first minus second) and adjusted intervals.

- O 87.6998% 0.324438 0.766550
- T 87.7274% 0.324965 0.765718
- R 87.7488% 0.323947 0.768202
- D 87.6967% 0.323207 0.769518
- J 87.7611% 0.323541 0.768977
- C 87.7182% 0.323069 0.770084
- H 87.7335% 0.323549 0.769315
- F 87.7090% 0.324687 0.766198

- J:H -0.000008 [-0.000669, +0.000653]
- D:C +0.000138 [-0.000459, +0.000735]
- C:O -0.001369 [-0.002445, -0.000294]
- F:O +0.000249 [-0.000368, +0.000865]
- H:T -0.001415 [-0.002581, -0.000250]
- D:O -0.001231 [-0.002299, -0.000164]

### conditional · X · instant · 960 users, 5651 events

Accuracy, LogLoss and AUC, followed by loss differences (first minus second) and adjusted intervals.

- O 88.3089% 0.308864 0.773373
- T 88.2853% 0.309882 0.772032
- R 88.2617% 0.308964 0.773389
- D 88.2971% 0.308688 0.773943
- J 88.2263% 0.309176 0.773151
- C 88.2440% 0.308497 0.774033
- H 88.2027% 0.309089 0.773316
- F 88.3207% 0.309201 0.773321

- J:H +0.000087 [-0.000635, +0.000808]
- D:C +0.000191 [-0.000516, +0.000898]
- C:O -0.000367 [-0.001718, +0.000983]
- F:O +0.000337 [-0.000295, +0.000968]
- H:T -0.000793 [-0.002157, +0.000570]
- D:O -0.000176 [-0.001445, +0.001093]

### conditional · X · curve · 960 users, 5651 events

Accuracy, LogLoss and AUC, followed by loss differences (first minus second) and adjusted intervals.

- O 88.1496% 0.313656 0.763832
- T 88.1083% 0.314937 0.762097
- R 88.2440% 0.313418 0.764633
- D 88.0965% 0.312981 0.765349
- J 88.1732% 0.313579 0.764368
- C 88.1732% 0.312658 0.765924
- H 88.2204% 0.313403 0.764939
- F 88.1201% 0.313964 0.763910

- J:H +0.000176 [-0.000701, +0.001053]
- D:C +0.000323 [-0.000574, +0.001220]
- C:O -0.000998 [-0.002729, +0.000732]
- F:O +0.000308 [-0.000525, +0.001141]
- H:T -0.001534 [-0.003209, +0.000142]
- D:O -0.000675 [-0.002284, +0.000933]

### conditional · XY · instant · 2880 users, 16518 events

Accuracy, LogLoss and AUC, followed by loss differences (first minus second) and adjusted intervals.

- O 87.9061% 0.317928 0.771131
- T 87.8738% 0.318549 0.770355
- R 87.8637% 0.317874 0.771791
- D 87.8759% 0.317442 0.772511
- J 87.8335% 0.317769 0.772103
- C 87.8597% 0.317326 0.772736
- H 87.8315% 0.317793 0.772157
- F 87.9182% 0.318200 0.770858

- J:H -0.000024 [-0.000467, +0.000419]
- D:C +0.000116 [-0.000293, +0.000526]
- C:O -0.000602 [-0.001334, +0.000129]
- F:O +0.000272 [-0.000113, +0.000656]
- H:T -0.000755 [-0.001526, +0.000015]
- D:O -0.000486 [-0.001199, +0.000227]

### conditional · XY · curve · 2880 users, 16518 events

Accuracy, LogLoss and AUC, followed by loss differences (first minus second) and adjusted intervals.

- O 87.8537% 0.320750 0.765642
- T 87.8577% 0.321534 0.764528
- R 87.9182% 0.320345 0.767035
- D 87.8335% 0.319708 0.768169
- J 87.9021% 0.320133 0.767486
- C 87.8738% 0.319507 0.768715
- H 87.9001% 0.320078 0.767893
- F 87.8496% 0.321019 0.765405

- J:H +0.000055 [-0.000473, +0.000583]
- D:C +0.000201 [-0.000297, +0.000700]
- C:O -0.001242 [-0.002165, -0.000320]
- F:O +0.000269 [-0.000227, +0.000764]
- H:T -0.001456 [-0.002413, -0.000499]
- D:O -0.001041 [-0.001933, -0.000149]

<a id="ad20"></a>

## AD20 · Time course of response associations and bidirectional transfer

[Raw evidence](../../artifacts/text-pilot/ad20/)

No common time function reliably beat the behavioral baseline. In piecewise Instant fits across the four windows starting at 1 hour, correct coefficients exceeded incorrect ones in 11/12 cases on KARL and 12/12 on XES. Overlapping training users across folds preclude independent replication claims. Signs varied in the shortest two XES windows. Both exponential and power-law half-lives for incorrect responses hit the 180-day upper bound in all three XES folds. This cannot establish six months of interference.

### Methods and limitations

We reused the [AD18](dynamics.md#ad18) frozen model, Qwen3-Embedding-8B and development folds 2/3/4. K trains on warm KARL families and evaluates cold ones. X is the original XES panel, Y the AD18–19 expansion and XY their union. Y never enters fitting. Domains trained separately with tests sealed. We predicted current correctness directly without retraining RWKV. Both aggregation and estimator changed from [AD19](dynamics.md#ad19), preventing cross-experiment attribution.

O uses frozen head logits, behavior statistics, log1p of distinct historical card count and proportions correct and incorrect by time window. Only the last strictly earlier event per card from other families qualifies. Association inputs sum exp(4 × (cosine similarity − 1)) times the time function and latest correctness indicator, dividing by all eligible cards and filling empty history with zero. Similarity is uncentered. Coefficients describe conditional associations controlling other inputs and cannot establish review-induced facilitation or interference.

N separates correct and incorrect into two columns without decay. E uses 2^(−t/h) and W uses 1/(1+t/h). Each searches 64 pairs of h for incorrect and correct responses across 1 minute, 10 minutes, 1 hour, 6 hours, 1 day, 7 days, 30 days and 180 days, minimizing penalized outer training loss. F splits at 5 minutes, 1 hour, 1 day, 7 days and 30 days into six left-closed, right-open intervals with six columns per outcome. S pools outcomes. P keeps F and shuffles similarity once within query, initial or repeat status and similar intervals using AD19 groups and seed 20020. Sparse groups may stay unchanged.

Post hoc T averages original-scale F coefficients across three source folds, fixes the shape and refits behavioral terms and a sign-unrestricted multiplier in the target domain. D fixes incorrect at −1 and correct at +1 without decay. T tests only shape transfer and still uses target labels. All six Instant multipliers were positive, 0.146, 0.390, 0.169 for XES → KARL and 0.280, 0.917, 0.395 in reverse.

### Held-out users

Lower binary log loss is better. Instant is primary. Parentheses give T minus O with user-clustered intervals. Bonferroni 95% simultaneous intervals cover nine primary and three post hoc comparisons separately per panel and head, excluding multiplicity across panels, heads and prior exploration and uncertainty from retraining. All nine primary comparisons include zero. See [primary results](../../artifacts/text-pilot/ad20/scores.json) and [transfer results](../../artifacts/text-pilot/ad20/transfer.json).

- K Curve, 139 users / 3058 observations, O 0.378969, N 0.379238, S 0.379248, E 0.379217, W 0.379082, F 0.379707, P 0.379863, T 0.378761, D 0.379289 (-0.000208, -0.000598, +0.000182)
- K Instant, 139 users / 3058 observations, O 0.371351, N 0.371310, S 0.371548, E 0.371387, W 0.371300, F 0.371731, P 0.371809, T 0.371146, D 0.371359 (-0.000205, -0.000519, +0.000109)
- X Curve, 960 users / 5651 observations, O 0.310662, N 0.311533, S 0.311145, E 0.312083, W 0.311828, F 0.312177, P 0.311556, T 0.311107, D 0.311030 (+0.000445, -0.000655, +0.001545)
- X Instant, 960 users / 5651 observations, O 0.308121, N 0.309002, S 0.308644, E 0.309379, W 0.309321, F 0.309879, P 0.309182, T 0.308776, D 0.308524 (+0.000655, -0.000486, +0.001795)
- Y Curve, 1920 users / 10867 observations, O 0.322868, N 0.322891, S 0.322966, E 0.323010, W 0.322919, F 0.322301, P 0.322815, T 0.322771, D 0.323059 (-0.000097, -0.000740, +0.000547)
- Y Instant, 1920 users / 10867 observations, O 0.321924, N 0.321926, S 0.321998, E 0.322041, W 0.321999, F 0.321413, P 0.321847, T 0.321896, D 0.322107 (-0.000029, -0.000657, +0.000599)
- XY Curve, 2880 users / 16518 observations, O 0.318692, N 0.319006, S 0.318922, E 0.319272, W 0.319125, F 0.318837, P 0.318963, T 0.318781, D 0.318944 (+0.000088, -0.000478, +0.000655)
- XY Instant, 2880 users / 16518 observations, O 0.317202, N 0.317505, S 0.317429, E 0.317709, W 0.317662, F 0.317467, P 0.317514, T 0.317407, D 0.317460 (+0.000205, -0.000363, +0.000774)

### Reproduction and timing

Run `bash scripts/text/run.sh ad20`. CPU, one thread per process, up to three concurrent processes, cached FP32 features and full-batch FP64 Newton logistic regression. Training-fold standard deviation floor 0.001, unpenalized intercept and summed loss plus 5 times summed squared coefficients. Fits use no random initialization. Fold JSON files report timing, updates, half-lives, original-scale coefficients and window coverage per arm.

- [featuresK](../../artifacts/text-pilot/ad20/featuresK.json) feature generation took 3.418 seconds.
- [featuresX](../../artifacts/text-pilot/ad20/featuresX.json) feature generation took 2.372 seconds.
- [featuresY](../../artifacts/text-pilot/ad20/featuresY.json) feature generation took 2.531 seconds.
- [K2](../../artifacts/text-pilot/ad20/K2.json) trained on 8453 observations, Instant exponential / power-law half-lives in seconds (incorrect, correct) [600, 3600] / [15552000, 3600].
- [K3](../../artifacts/text-pilot/ad20/K3.json) trained on 8999 observations, Instant exponential / power-law half-lives in seconds (incorrect, correct) [15552000, 15552000] / [15552000, 2592000].
- [K4](../../artifacts/text-pilot/ad20/K4.json) trained on 9620 observations, Instant exponential / power-law half-lives in seconds (incorrect, correct) [86400, 15552000] / [604800, 15552000].
- [X2](../../artifacts/text-pilot/ad20/X2.json) trained on 7640 observations, Instant exponential / power-law half-lives in seconds (incorrect, correct) [15552000, 3600] / [15552000, 3600].
- [X3](../../artifacts/text-pilot/ad20/X3.json) trained on 7454 observations, Instant exponential / power-law half-lives in seconds (incorrect, correct) [15552000, 2592000] / [15552000, 2592000].
- [X4](../../artifacts/text-pilot/ad20/X4.json) trained on 7812 observations, Instant exponential / power-law half-lives in seconds (incorrect, correct) [15552000, 21600] / [15552000, 21600].

Grid and transfer totaled 1620 fits, 9819 updates and 12.146 process seconds at 1,110,975 cached targets/process second. Timing includes design matrix assembly, solving and prediction, counting training labels once per fit. It excludes startup, feature generation, loading and final scoring. Raw review throughput —. Training used no new replay. Experiment revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, git_dirty=true. [Source 1](../../artifacts/sources/experiment-sources/442c75e656e687759cdd3b49d3018de912762fb2bfc46e7f04646f4e8d59a0a2/source.zip), [Source 2](../../artifacts/sources/experiment-sources/643a755e02f07aa79db1a5160bdf730d98071d477b7e5d52cc9ecc71457a1cca/source.zip).

<a id="ad21"></a>

## AD21 · Persistent association state on AD17 QA

[Raw evidence](../../artifacts/text-pilot/ad21/)

Subsequent state experiments fix [AD17 QA](dynamics.md#ad16) as control, KARL Instant 0.366489. Disabling added state must reproduce QA event by event with maximum error below 1e−6. AD20 aggregation without baseline subtraction stays outside this path. AD20’s negative result cannot rule out covariance.

Each window retains the primary channel asinh(64 Σ[(s−mean similarity)(y−mean correctness) R]/n). Means and n use historical events in the window. R is current retrievability per historical card. Both QA auxiliary channels still subtract window mean correctness. Only strictly earlier events from other families qualify.

Two new states are isolated by user and target card. The primary channels for initial study and review of other cards after the last target response form e. Read old state first, then write (old state + e)/2 after prediction. Simultaneous events cannot read each other, and the last same-card write at a timestamp wins. State starts at zero and updates only on scored events. Each head adds a two-dimensional linear correction without intercept to frozen QA logits, fit on in-sample training-fold predictions without cross-fitting. The random control randomly flips read-state signs by row, seed 21021. Internal RWKV state remains unchanged.

### Results

We pooled three folds before averaging three seeds. Each row reports binary log loss for QA, state and random sign, followed by state minus QA with user-clustered intervals. Bonferroni correction covers two comparisons per domain and head, excluding training variation. Nonzero-state subsets are diagnostic only.

- K, 139 users, nonzero state 562/3058.
- K curve, 0.368195 / 0.368147 / 0.368193, -0.000047, -0.000171, +0.000076.
- K instant, 0.366489 / 0.366417 / 0.366493, -0.000073, -0.000234, +0.000088.
- X, 960 users, nonzero state 40/5651.
- X curve, 0.313418 / 0.313510 / 0.313383, +0.000092, -0.000033, +0.000218.
- X instant, 0.308964 / 0.309028 / 0.308911, +0.000064, -0.000031, +0.000158.

No stable gain emerged. Corrections require a prior scored event on the same card and nonzero past window covariance. XES coverage was particularly limited. Next prioritize online covariance updates within the current interval while retaining per-event QA reproduction requirements.

### Reproduction

Run `data/text-data/mps-env/bin/python -W error::RuntimeWarning -m scripts.text.ad21`. Reuse AD17 development folds 2, 3 and 4, warm training and cold evaluation on KARL and original XES panel. Training labels [8453, 8999, 9620, 7640, 7454, 7812]. CPU FP32, seeds 2041, 2042, 2043, 75→32→32→2, AdamW 0.002, batch 256, 8 epochs, clipping at 1 and 4776 updates. Residual fits used full-batch FP64 Newton, standard deviation floor 0.001, L2 coefficient 10 and 237 updates.

The run took 1.598 process seconds at 750,560 cached training labels/second, counting eight QA epochs over readout fitting, prediction and both residual fits. Total 7.360 seconds including loading and scoring, excluding interpreter startup and upstream cache generation. Raw review throughput —. Maximum per-event reproduction error 0. Matrix multiplication raised a runtime warning initially. We switched to explicit summation and reran with warnings as errors. All aggregate loss differences were below 1e−12.

Revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, git_dirty=True. [Source snapshot](../../artifacts/sources/experiment-sources/0a418010c597cbffd46de890391af91f3d7079a8489f3d188f81f4a33b18ee39/source.zip), [Script](#archived-source) (`ad21.py`), [Final results](../../artifacts/text-pilot/ad21/results.json), [Initial run](../../artifacts/text-pilot/ad21/initial.json).

<a id="ad22"></a>

## AD22 · Separating positive and negative responses

[Raw evidence](../../artifacts/text-pilot/ad22/)

Retain [AD17 QA](dynamics.md#ad16). Both splits increased KARL Instant loss in all nine comparisons. Each reduced XES loss twice. Neither dataset benefited in aggregate loss on either head. Adjusted user-clustered intervals did not confirm deterioration either. Primary channel sensitivity reversed across domains, precluding universal positive and negative weights.

### Controls

We reused AD17 Qwen, real-time R from frozen RWKV, six windows and original panels. Each query uses only strictly earlier events from other families. Each card’s latest state gives R for all its events. Full history, before last target review and after last target review each split into initial study and review. KARL trained on warm families and evaluated cold families. XES used only its original panel. Tests stayed sealed.

In each window p is fraction correct, n total events and primary kernel aᵢ = 64(sᵢ−mean similarity)/n. QA’s original correctness residuals give P = (1−p) Σcorrect aᵢRᵢ and N = p Σincorrect aᵢRᵢ. Retain asinh(P−N) and add asinh(P+N). These coordinates are invertible by applying sinh then taking half-sum and half-difference to recover P and N. Mean similarity stays common across groups. Empty and single-outcome windows give zero. Symmetry means equal and opposite slopes for weighted residual evidence. Individual correct and incorrect events already carry distinct frequency factors.

Focused kernels retain 4 softmax(βs) with β of 4 and 16. Original channels keep P−N without asinh. Added P+N subtracts the uniform term obtained by replacing the kernel with 4/n, giving zero increment at constant similarity. Original focused channels may retain nonzero uniform terms when R varies, as required. New and original features are invariant to similarity shifts. AD20 aggregation is excluded.

QA is original. M adds six primary complements and F all eighteen complements. MP and FP leave QA intact and shuffle similarity only for additions. P also shuffles the original eighteen columns. Each query permutes eligible historical events once and shares the permutation across six windows. Correctness, time, R, behavior and per-window outcome counts stay fixed. Subwindow similarity distributions may change. Seed 22022, one permutation.

### Held-out performance

We pooled three folds before averaging metrics over three seeds. Each arm gives LogLoss / AUC. Wins against QA count nine fold-seed combinations separately, which are dependent. Differences are first minus second. User-clustered influence-function intervals use Bonferroni 95% simultaneous correction across six pairs times two metrics per domain and head. All prediction difference intervals include zero. See [detailed results](../../artifacts/text-pilot/ad22/scores.json).

#### K instant, 139 users, 3058 observations

- QA 0.366489 / 0.858118
- M 0.366829 / 0.857854, Δloss +0.000339 -0.000373 +0.001051 (wins 0/9), Δauc -0.000264 -0.000904 +0.000376 (wins 3/9)
- F 0.367224 / 0.857528, Δloss +0.000735 -0.000519 +0.001988 (wins 0/9), Δauc -0.000590 -0.001687 +0.000507 (wins 1/9)
- MP 0.366426 / 0.858205
- FP 0.366504 / 0.858084
- P 0.369713 / 0.854372

#### K curve, 139 users, 3058 observations

- QA 0.368195 / 0.855803
- M 0.368545 / 0.855580, Δloss +0.000350 -0.000845 +0.001546 (wins 1/9), Δauc -0.000224 -0.001231 +0.000784 (wins 3/9)
- F 0.368926 / 0.855289, Δloss +0.000731 -0.000837 +0.002300 (wins 0/9), Δauc -0.000514 -0.001843 +0.000815 (wins 0/9)
- MP 0.368458 / 0.855631
- FP 0.368526 / 0.855562
- P 0.371889 / 0.852231

#### X instant, 960 users, 5651 observations

- QA 0.308964 / 0.773389
- M 0.309243 / 0.773119, Δloss +0.000279 -0.000317 +0.000875 (wins 2/9), Δauc -0.000270 -0.001443 +0.000904 (wins 6/9)
- F 0.309337 / 0.773142, Δloss +0.000373 -0.000437 +0.001184 (wins 2/9), Δauc -0.000247 -0.001790 +0.001296 (wins 3/9)
- MP 0.309080 / 0.773228
- FP 0.308545 / 0.774285
- P 0.308008 / 0.775133

#### X curve, 960 users, 5651 observations

- QA 0.313418 / 0.764633
- M 0.313713 / 0.764636, Δloss +0.000295 -0.000422 +0.001012 (wins 3/9), Δauc +0.000003 -0.001413 +0.001419 (wins 6/9)
- F 0.313773 / 0.764733, Δloss +0.000355 -0.000597 +0.001307 (wins 4/9), Δauc +0.000100 -0.001725 +0.001924 (wins 6/9)
- MP 0.313577 / 0.764319
- FP 0.313070 / 0.765629
- P 0.312434 / 0.766541

### Conditional gradient sensitivity

Evaluate only mixed-outcome windows. Differentiate output logits holding other inputs, frequencies and focused uniform terms fixed. For primary channels divide by the corresponding cosh via the chain rule to recover weighted evidence before asinh. If recovered original and complementary derivatives are a and b, positive and negative derivatives are a+b and b−a. The statistic subtracts mean absolute negative gradient from mean absolute positive gradient. Weight eligible event-windows equally, average three seeds first, cluster by user and adjust seven comparisons jointly. Rows give positive and negative mean absolute gradients, difference and interval and count of larger absolute positive gradients across nine runs. 0, 1 and 2 denote primary, β4 and β16.

Intervals capture only variation across held-out users for fixed fitted models. Near-constant gradients can yield very narrow intervals. They omit training sample and initialization variation. Permuted models also show significant asymmetry. Full permutation reverses Instant primary channel direction on both KARL and XES. This cannot establish significant differences in real memory mechanisms.

#### K instant gradients

- M0 0.15471 / 0.13025, +0.02446 +0.01376 +0.03515 , 7/9
- F0 0.14868 / 0.12738, +0.02130 +0.01544 +0.02715 , 7/9
- F1 0.10150 / 0.08877, +0.01273 +0.00101 +0.02445 , 5/9
- F2 0.08057 / 0.09276, -0.01219 -0.02278 -0.00159 , 3/9
- P0 0.06858 / 0.08495, -0.01637 -0.01909 -0.01365 , 0/9
- P1 0.07571 / 0.08559, -0.00988 -0.01586 -0.00390 , 2/9
- P2 0.05702 / 0.05945, -0.00244 -0.00566 +0.00079 , 4/9

#### K curve gradients

- M0 0.23096 / 0.20072, +0.03024 +0.01547 +0.04502 , 7/9
- F0 0.21215 / 0.18141, +0.03075 +0.01951 +0.04198 , 8/9
- F1 0.19519 / 0.27533, -0.08014 -0.11696 -0.04331 , 1/9
- F2 0.07324 / 0.13132, -0.05808 -0.07184 -0.04432 , 0/9
- P0 0.15387 / 0.14406, +0.00981 +0.00022 +0.01939 , 6/9
- P1 0.21365 / 0.26663, -0.05297 -0.06492 -0.04103 , 0/9
- P2 0.13364 / 0.10560, +0.02803 +0.01832 +0.03775 , 7/9

#### X instant gradients

- M0 0.18568 / 0.33289, -0.14721 -0.15495 -0.13947 , 0/9
- F0 0.17492 / 0.30773, -0.13282 -0.13889 -0.12674 , 0/9
- F1 0.25287 / 0.13390, +0.11897 +0.11041 +0.12753 , 9/9
- F2 0.11598 / 0.11290, +0.00309 -0.00159 +0.00776 , 5/9
- P0 0.21927 / 0.14816, +0.07112 +0.06503 +0.07720 , 9/9
- P1 0.14010 / 0.30342, -0.16332 -0.17035 -0.15629 , 0/9
- P2 0.21391 / 0.26358, -0.04967 -0.05312 -0.04622 , 0/9

#### X curve gradients

- M0 0.18575 / 0.38081, -0.19506 -0.20358 -0.18654 , 0/9
- F0 0.16897 / 0.34946, -0.18049 -0.18709 -0.17389 , 0/9
- F1 0.31032 / 0.16336, +0.14696 +0.13723 +0.15669 , 9/9
- F2 0.12642 / 0.12898, -0.00256 -0.00849 +0.00337 , 4/9
- P0 0.24052 / 0.16755, +0.07297 +0.06690 +0.07904 , 9/9
- P1 0.16341 / 0.35523, -0.19182 -0.20011 -0.18353 , 0/9
- P2 0.23629 / 0.26807, -0.03178 -0.03510 -0.02847 , 1/9

### Reproduction and evidence

Run the [batch job](#archived-source). See [features](#archived-source) (`ad22_features.py`), [training](#archived-source) (`ad22.py`), [scoring](#archived-source) (`score_ad22.py`) and [checks](#archived-source) (`check_ad16_29.py`). Original AD17 features were checked per event. Maximum absolute prediction error across both heads and 18 fold-seed combinations was 0.0 against a strict threshold below 1e−6. Aggregate QA losses and AUC for both heads matched archives within 1e−12.

Training labels for outer folds 2, 3 and 4 in both domains were [8453, 8999, 9620, 7640, 7454, 7812]. CPU FP32, one thread per process, seeds 2041, 2042, 2043. 75/81/93→32→32→2 SiLU with added first-layer columns initialized to zero and other weights and batch order paired. AdamW 0.002, batch 256, 8 epochs, clipping at 1 and equal head weights. Across 108 fits and 28656 updates, 9.737 process seconds at 739,115 cached training labels/second include prediction and split model gradient extraction. K / X feature generation took 3.646 / 2.517 process seconds. Fit timing excludes process startup, cache loading, feature generation and final statistics. Raw review throughput —. Summed concurrent process time differs from wall time.

Experiment revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, git_dirty=true. [Source 1](../../artifacts/sources/experiment-sources/a677457c9a3d7bf21fa851e621e210bfc4223784160900b8ab6fa52e21ebfd6e/source.zip), [Source 2](../../artifacts/sources/experiment-sources/abf461125ba3caba9a43756d6b177bdd85c0c3e674efaacf271a672c323a59c2/source.zip), [Source 3](../../artifacts/sources/experiment-sources/ce371e15131697f30da820b30e603e68e4da97884ce5915372b73b97b632c312/source.zip). [featuresK](../../artifacts/text-pilot/ad22/featuresK.json), [featuresX](../../artifacts/text-pilot/ad22/featuresX.json), [K2](../../artifacts/text-pilot/ad22/K2.json), [K3](../../artifacts/text-pilot/ad22/K3.json), [K4](../../artifacts/text-pilot/ad22/K4.json), [X2](../../artifacts/text-pilot/ad22/X2.json), [X3](../../artifacts/text-pilot/ad22/X3.json), [X4](../../artifacts/text-pilot/ad22/X4.json).

<a id="ad23"></a>

## AD23 · Memory dynamics with fixed associative evidence

[Raw evidence](../../artifacts/text-pilot/ad23/)

Keep [AD17 QA](dynamics.md#ad16) as the within-domain reference. The clearest zero-shot transfer gain came from restricting behavioral bias carried by the association readout at zero evidence. Much of the low-parameter advantage on XES → KARL is consistent with dropping associations. No dynamics reliably beat the no-association model in both directions.

### Feature contract

Subsequent experiments default to reading only 18 AD17 QA columns across six windows and three channels. The primary channel is asinh(64 Σ[(s−window mean)(y−window mean) Rᵢ(t)]/n), with both focused channels unchanged. Keep Qwen, real-time retrievability, time boundaries and family exclusions fixed. Modify E only for targeted checks. Every run requires maximum absolute prediction difference strictly below 1e−6 for both QA heads on original KARL and XES panels across every fold, seed and event.

The priors share fixed readout e = tanh(mean(18 columns of E)). It preserves zero and bounds extremes but can cancel overlapping or opposing evidence. Failure of this initial readout hypothesis cannot generalize to all E. O is calibrated frozen dual-head RWKV without associations. QA also uses behavioral variables and can adjust user or domain baselines. Z adds h(x,E)−h(x,0) from the same QA network to O logits to test enforcing zero. Z retains 3554 parameters. Low-parameter mechanisms have no extra intercept and define zero relative to O. U carries history and returns to O when current and past associations are both zero.

### Theory and falsifiable controls

These formulas extract testable hypotheses from theory. The literature leaves their parameterization open.

- A models instantaneous activation. Add αe to Instant logit and leave Curve fixed. [ACT-R associative recognition research](https://pmc.ncbi.nlm.nih.gov/articles/PMC3259266/) links cue activation to retrieval performance. Binary correctness here cannot directly test response times.
- G gates by precision. Multiply A by 1/√n, where n counts strictly prior reviews of this card including initial study. Richer histories may need less information from other cards. [Complementary learning systems](https://pubmed.ncbi.nlm.nih.gov/7624455/) discusses fast and slow learning. The square-root gate is an engineering hypothesis. All held-out records have prior responses, precluding tests of true first responses.
- H models retrieval difficulty. Multiply A by 4p(1−p), with p the original frozen Instant probability, to test whether cues help more under uncertainty. [Retrieval effort experiments](https://www.sciencedirect.com/science/article/abs/pii/S0749596X09000138) concern retention after successful retrieval. Here we measure only current uncertainty.
- S models stability. Apply S′=S exp(βe) to each power-law component, keep mixture weights and exponents, recompute probability at the actual interval and add logit difference Δ relative to the original curve to Curve. B adds that same Δ to independent Instant too. AS and GS combine A or G with B. Frozen Instant does not consume Curve directly, so S alone leaves Instant unchanged.
- D modulates slope via d′=d exp(−βe), again adding Δ to both heads. S shifts the time axis while d changes the tail slope. Distinguishing them across intervals is possible, but one time point per observation leaves the true forgetting law unidentified by predictive performance alone.
- U models reconsolidation. After the previous scored response on the card, write u=e_previous × (y_previous−p_previous). At the next review adjust both heads via log S increment γu, using zero for an unscored predecessor. GSU adds γu to GS log S. [Prediction error and reconsolidation research](https://pubmed.ncbi.nlm.nih.gov/25320349/) comes from fear learning. Generalization to knowledge cards remains hypothetical. This tests one review transition without rewriting RWKV hidden state. Denser histories could compare write rates for unexpected success versus failure and multireview persistence. AD22 gives no basis for prescribing which sign is stronger.
- Alternatives include context matching (stronger retrieval when current and previous e agree in sign), transient arousal decay (decay only the written bias) and saturation across reviews (smaller increments near the state ceiling). Corresponding controls should permute same-card history, fix intervals and remove saturation. These remain untested and rank below the zero-point check.

### Bidirectional transfer protocol and findings

Folds 2, 3 and 4 pair by number. KARL trains on warm families and holds out cold ones. Original XES panel training and held-out users are disjoint. home uses local models. zero fits calibration and readout on source labels only, using only history normally available online in the target. local fixes source readout but supplies affine calibration for both heads from target training folds. Post hoc post fits an intercept and slope per head on final source outputs using target training folds, four parameters total. Both calibration schemes use entire target training folds and therefore do not test few-shot learning. Evaluation uses only held-out users from repeatedly reused development data.

Among constrained priors KARL G minimized Instant loss and D minimized Curve loss. Combinations had no edge. XES A, G, H, S, B and D chose zero across all three folds. Post hoc relaxation of α and β to [−8,8] produced positive Afree, Bfree and Dfree on KARL and negative values on XES. For A, KARL was about +1.09 to +1.11 and XES about −0.62 to −0.34. Sign reversal still gave no stable XES gain. The global mean readout cannot establish universal positivity.

For zero-shot XES → KARL, Z minus QA Instant loss was −0.036583 with adjusted interval about [−0.05736, −0.01581]. Removing both behavioral correction and zero-evidence bias prevents attribution solely to domain bias. KARL → XES H beat QA by about 0.00358 but the adjusted interval included zero. With four-parameter output calibration H failed to beat O in either direction. Associations cannot account for all original within-domain MLP gains.

S hit β=2 on all three KARL folds. Fixing current e and target retention while scaling all S proportionally gives theoretical interval multiplier exp(βe). Held-out KARL P5, P50 and P95 were about 0.808, 1.246 and 2.026. All were 1 on XES. As e varies with history and query time, this static counterfactual leaves future retention, scheduling policies and long-term causal effects untested. U had nonzero state for only 627/3058 KARL and 113/5651 XES events, insufficient to exclude long-term reconsolidation.

### Metrics

Rows give Curve LogLoss / AUC then Instant LogLoss / AUC. Pool outer folds before averaging seed metrics. User-clustered influence-function intervals apply Bonferroni correction across planned and diagnostic comparisons and both metrics per direction, protocol and head, excluding training variation and cross-round exploration. See [primary results](../../artifacts/text-pilot/ad23/scores.json) and [output calibration](../../artifacts/text-pilot/ad23/post.json) for full intervals and fold losses.

#### home K → K, 139 users, 3058 observations, including 1828 observations with only one prior response

- O 0.378645 / 0.844013 0.373284 / 0.850844
- QA 0.368195 / 0.855803 0.366489 / 0.858118
- Z 0.374967 / 0.849460 0.370329 / 0.855216
- A 0.378645 / 0.844013 0.371226 / 0.854293
- G 0.378645 / 0.844013 0.370812 / 0.854587
- H 0.378645 / 0.844013 0.370921 / 0.854089
- S 0.376921 / 0.845911 0.373284 / 0.850844
- B 0.376921 / 0.845911 0.372606 / 0.852145
- D 0.375457 / 0.847377 0.371590 / 0.853726
- U 0.378670 / 0.843983 0.373298 / 0.850821
- AS 0.376942 / 0.845891 0.371958 / 0.854000
- GS 0.376958 / 0.845879 0.371565 / 0.854436
- GSU 0.376972 / 0.845869 0.371569 / 0.854437
- Afree 0.378645 / 0.844013 0.371226 / 0.854293
- Bfree 0.376542 / 0.846443 0.372681 / 0.852540
- Dfree 0.375457 / 0.847377 0.371590 / 0.853726

#### home X → X, 960 users, 5651 observations, including 5506 observations with only one prior response

- O 0.322552 / 0.740419 0.315046 / 0.753615
- QA 0.313418 / 0.764633 0.308964 / 0.773389
- Z 0.321674 / 0.744891 0.315201 / 0.757151
- A 0.322552 / 0.740419 0.315046 / 0.753615
- G 0.322552 / 0.740419 0.315046 / 0.753615
- H 0.322552 / 0.740419 0.315046 / 0.753615
- S 0.322552 / 0.740419 0.315046 / 0.753615
- B 0.322552 / 0.740419 0.315046 / 0.753615
- D 0.322552 / 0.740419 0.315046 / 0.753615
- U 0.322552 / 0.740417 0.315047 / 0.753613
- AS 0.322552 / 0.740419 0.315046 / 0.753615
- GS 0.322552 / 0.740419 0.315046 / 0.753615
- GSU 0.322552 / 0.740417 0.315047 / 0.753613
- Afree 0.322552 / 0.740419 0.315186 / 0.753913
- Bfree 0.322376 / 0.740611 0.314896 / 0.753983
- Dfree 0.322536 / 0.740579 0.315043 / 0.753945

#### zero K → X, 960 users, 5651 observations, including 5506 observations with only one prior response

- O 0.338579 / 0.740403 0.322267 / 0.753754
- QA 0.346516 / 0.737073 0.325367 / 0.752092
- Z 0.341255 / 0.735821 0.323217 / 0.750553
- A 0.338579 / 0.740403 0.322352 / 0.751692
- G 0.338579 / 0.740403 0.322534 / 0.751227
- H 0.338579 / 0.740403 0.321784 / 0.752426
- S 0.339250 / 0.740038 0.322267 / 0.753754
- B 0.339250 / 0.740038 0.322507 / 0.753101
- D 0.338871 / 0.739561 0.321983 / 0.752758
- U 0.338586 / 0.740396 0.322272 / 0.753743
- AS 0.339233 / 0.740038 0.322627 / 0.751554
- GS 0.339221 / 0.740044 0.322767 / 0.751179
- GSU 0.339224 / 0.740039 0.322770 / 0.751175
- Afree 0.338579 / 0.740403 0.322352 / 0.751692
- Bfree 0.339597 / 0.739801 0.322670 / 0.752687
- Dfree 0.338871 / 0.739561 0.321983 / 0.752758

#### zero X → K, 139 users, 3058 observations, including 1828 observations with only one prior response

- O 0.396626 / 0.843951 0.383626 / 0.850804
- QA 0.442326 / 0.794918 0.416632 / 0.831324
- Z 0.395617 / 0.835027 0.380049 / 0.845974
- A 0.396626 / 0.843951 0.383626 / 0.850804
- G 0.396626 / 0.843951 0.383626 / 0.850804
- H 0.396626 / 0.843951 0.383626 / 0.850804
- S 0.396626 / 0.843951 0.383626 / 0.850804
- B 0.396626 / 0.843951 0.383626 / 0.850804
- D 0.396626 / 0.843951 0.383626 / 0.850804
- U 0.396625 / 0.843950 0.383626 / 0.850804
- AS 0.396626 / 0.843951 0.383626 / 0.850804
- GS 0.396626 / 0.843951 0.383626 / 0.850804
- GSU 0.396625 / 0.843950 0.383626 / 0.850804
- Afree 0.396626 / 0.843951 0.383813 / 0.847717
- Bfree 0.398085 / 0.840568 0.383827 / 0.848710
- Dfree 0.397514 / 0.839043 0.383709 / 0.847347

#### local K → X, 960 users, 5651 observations, including 5506 observations with only one prior response

- O 0.322552 / 0.740419 0.315046 / 0.753615
- QA 0.330141 / 0.728633 0.317295 / 0.750269
- Z 0.325762 / 0.730587 0.317196 / 0.748671
- A 0.322552 / 0.740419 0.316214 / 0.750525
- G 0.322552 / 0.740419 0.316557 / 0.749848
- H 0.322552 / 0.740419 0.315839 / 0.751656
- S 0.322974 / 0.739763 0.315046 / 0.753615
- B 0.322974 / 0.739763 0.315433 / 0.752629
- D 0.323076 / 0.738726 0.315542 / 0.752188
- U 0.322557 / 0.740408 0.315052 / 0.753592
- AS 0.322964 / 0.739777 0.316295 / 0.750486
- GS 0.322956 / 0.739780 0.316598 / 0.749753
- GSU 0.322959 / 0.739771 0.316602 / 0.749742
- Afree 0.322552 / 0.740419 0.316214 / 0.750525
- Bfree 0.323222 / 0.739293 0.315663 / 0.752157
- Dfree 0.323076 / 0.738726 0.315542 / 0.752188

#### local X → K, 139 users, 3058 observations, including 1828 observations with only one prior response

- O 0.378645 / 0.844013 0.373284 / 0.850844
- QA 0.444168 / 0.818752 0.431573 / 0.837791
- Z 0.391086 / 0.839859 0.379528 / 0.847596
- A 0.378645 / 0.844013 0.373284 / 0.850844
- G 0.378645 / 0.844013 0.373284 / 0.850844
- H 0.378645 / 0.844013 0.373284 / 0.850844
- S 0.378645 / 0.844013 0.373284 / 0.850844
- B 0.378645 / 0.844013 0.373284 / 0.850844
- D 0.378645 / 0.844013 0.373284 / 0.850844
- U 0.378646 / 0.844009 0.373284 / 0.850842
- AS 0.378645 / 0.844013 0.373284 / 0.850844
- GS 0.378645 / 0.844013 0.373284 / 0.850844
- GSU 0.378646 / 0.844009 0.373284 / 0.850842
- Afree 0.378645 / 0.844013 0.375669 / 0.848674
- Bfree 0.380757 / 0.842087 0.374576 / 0.849328
- Dfree 0.382124 / 0.841159 0.375916 / 0.848371

#### post K → X, 960 users, 5651 observations, including 5506 observations with only one prior response

- O 0.322552 / 0.740420 0.315046 / 0.753613
- QA 0.322602 / 0.737361 0.315918 / 0.752218
- Z 0.323893 / 0.736080 0.316376 / 0.750407
- A 0.322552 / 0.740420 0.315915 / 0.751544
- G 0.322552 / 0.740420 0.316126 / 0.751106
- H 0.322552 / 0.740420 0.315707 / 0.752284
- S 0.322820 / 0.740083 0.315046 / 0.753613
- B 0.322820 / 0.740083 0.315362 / 0.752910
- D 0.322919 / 0.739586 0.315490 / 0.752616
- U 0.322555 / 0.740412 0.315050 / 0.753598
- AS 0.322814 / 0.740083 0.315973 / 0.751464
- GS 0.322809 / 0.740091 0.316160 / 0.751039
- GSU 0.322811 / 0.740088 0.316163 / 0.751035
- Afree 0.322552 / 0.740420 0.315915 / 0.751544
- Bfree 0.322960 / 0.739826 0.315531 / 0.752551
- Dfree 0.322919 / 0.739586 0.315490 / 0.752616

#### post X → K, 139 users, 3058 observations, including 1828 observations with only one prior response

- O 0.378625 / 0.844021 0.373275 / 0.850846
- QA 0.423040 / 0.796031 0.391680 / 0.832536
- Z 0.389082 / 0.834880 0.378351 / 0.845863
- A 0.378625 / 0.844021 0.373275 / 0.850846
- G 0.378625 / 0.844021 0.373275 / 0.850846
- H 0.378625 / 0.844021 0.373275 / 0.850846
- S 0.378625 / 0.844021 0.373275 / 0.850846
- B 0.378625 / 0.844021 0.373275 / 0.850846
- D 0.378625 / 0.844021 0.373275 / 0.850846
- U 0.378626 / 0.844019 0.373275 / 0.850846
- AS 0.378625 / 0.844021 0.373275 / 0.850846
- GS 0.378625 / 0.844021 0.373275 / 0.850846
- GSU 0.378626 / 0.844019 0.373275 / 0.850846
- Afree 0.378625 / 0.844021 0.376215 / 0.847954
- Bfree 0.382054 / 0.840503 0.375119 / 0.848854
- Dfree 0.383706 / 0.838999 0.376428 / 0.847551

### Reproduction and cost

Run the [batch job](#archived-source). See [data and QA](#archived-source) (`ad23_data.py`), [dynamics](#archived-source) (`ad23.py`), [scoring](#archived-source) (`score_ad23.py`), [output calibration](#archived-source) (`ad23_post.py`) and [verification](#archived-source) (`check_ad16_29.py`). The frozen CPU model reconstructed target mixture curves from hidden state after the previous actual response. Maximum probability difference from cache was below 4.4e−7. Maximum per-event QA error was 0.0. Both aggregate metrics matched within 1e−12. Training counts in K then X fold order were [8453, 8999, 9620, 7640, 7454, 7812].

QA readout used CPU FP32, 2041, 2042, 2043, 75→32→32→2, AdamW 0.002, batch 256, 8 epochs, clipping at 1 and 4776 steps. Including prediction took 3.673 process seconds. Data preparation including QA totaled 14.923 process seconds. Priors shared 1–3 parameters across heads with deterministic CPU FP64 full-batch L-BFGS-B, zero initialization, summed dual-head BCE divided by two plus half the sum of squares and primary bounds [0,2]. Primary and relaxed-bound diagnostics totaled 78 fits, 207 optimizer iterations and 0.270 process seconds at 2,407,492 cached targets/second. Labels count once per fit, excluding loading, prediction and scoring from timing. This differs from epoch-based MLP throughput. Including loading and prediction took 1.643 process seconds. post including scoring took 0.662 seconds. Raw review throughput —. Initial constrained run took 1.408 process seconds. All original parameters matched after extending diagnostics.

Experiment revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, git_dirty=true. [Source 1](../../artifacts/sources/experiment-sources/127f16b8f2dd9d8a229a701403f3d0bba4bb43cab0053236d11756c50720f8d3/source.zip), [Source 2](../../artifacts/sources/experiment-sources/1c7778215f6e2bce5775ff6cc0aa32a04b2d215240eff8a4d680f977fdc1e434/source.zip), [Source 3](../../artifacts/sources/experiment-sources/623e549415ce0fcbca2725f3f315ad1a1351b5119ba5df7ee6907182e1b27176/source.zip), [Source 4](../../artifacts/sources/experiment-sources/e410a5b021f339630d245e0e96afa72a911593435c89d93cd5fcdea39b5be8fa/source.zip), [Source 5](../../artifacts/sources/experiment-sources/ff5a19f51f2256f2933480a5bffbe558ed4b05ee67a25bd551183e9ec0beeca1/source.zip).

- [K2 data](../../artifacts/text-pilot/ad23/K2.json) · [Initial fit](../../artifacts/text-pilot/ad23/initial/fitK2.json) · [With boundary diagnostics](../../artifacts/text-pilot/ad23/fitK2.json)
- [K3 data](../../artifacts/text-pilot/ad23/K3.json) · [Initial fit](../../artifacts/text-pilot/ad23/initial/fitK3.json) · [With boundary diagnostics](../../artifacts/text-pilot/ad23/fitK3.json)
- [K4 data](../../artifacts/text-pilot/ad23/K4.json) · [Initial fit](../../artifacts/text-pilot/ad23/initial/fitK4.json) · [With boundary diagnostics](../../artifacts/text-pilot/ad23/fitK4.json)
- [X2 data](../../artifacts/text-pilot/ad23/X2.json) · [Initial fit](../../artifacts/text-pilot/ad23/initial/fitX2.json) · [With boundary diagnostics](../../artifacts/text-pilot/ad23/fitX2.json)
- [X3 data](../../artifacts/text-pilot/ad23/X3.json) · [Initial fit](../../artifacts/text-pilot/ad23/initial/fitX3.json) · [With boundary diagnostics](../../artifacts/text-pilot/ad23/fitX3.json)
- [X4 data](../../artifacts/text-pilot/ad23/X4.json) · [Initial fit](../../artifacts/text-pilot/ad23/initial/fitX4.json) · [With boundary diagnostics](../../artifacts/text-pilot/ad23/fitX4.json)

<a id="ad24"></a>

## AD24 · Can zero anchoring isolate cross-domain associations?

[Raw evidence](../../artifacts/text-pilot/ad24/)

Training-time differencing improved on post hoc anchoring within KARL but failed to reproduce its XES → KARL transfer advantage. Retain AD17 QA within-domain controls, AD23 inference differencing and calibrated controls without associations. A zero constraint cannot guarantee cross-domain generalization.

### Theoretical limits

Let P f(H,E)=f(H,E)−f(H,0). On functions defined at the anchor, P is linear and P²=P. Its kernel contains exactly functions depending only on H. Its image contains all functions vanishing at E=0. Evidence-direction partial derivatives are preserved for a fixed differentiable model. Training-time differencing changes the objective and fitted weights, so this property cannot carry across models. E=0 means only that these 18 readouts vanish, possibly by cancellation. Behavior-evidence interactions across domains, evidence scale shifts and the ability to infer domain from E remain.

[Anchored ANOVA](https://doi.org/10.1016/j.amc.2010.08.061) motivates decomposition. [Dueling DQN](https://proceedings.mlr.press/v48/wangf16.html) suggests a training constraint analogy, though freezing the backbone removes the same identifiability issue of two free branches canceling arbitrarily. [Context-aware contrastive decoding](https://aclanthology.org/2024.naacl-short.69/) and [empty-input calibration](https://proceedings.mlr.press/v139/zhao21c.html) motivate contrastive inference without proving memory transfer. [Hard boundary constraints](https://arxiv.org/abs/2104.08426) inspire multiplication. [Residual shortcut research](https://proceedings.neurips.cc/paper_files/paper/2022/hash/d791394d32c428aecc7a5b101fb47799-Abstract-Conference.html) warns that incremental modules can still learn domain-specific patterns. Novelty was never assessed.

### Design

Read [AD23](dynamics.md#ad23) caches of AD17 QA’s 18-dimensional E, 57 remaining features H, source-fold calibration and original readout weights. O is calibrated without associations, QA the original network and Z inference differencing on QA. T applies P f at both training and inference with identical initialization and batch order. Both branches share parameters and backpropagate. M takes the inner product of E and an 18-dimensional network output separately for each head, with 4676 parameters. One forward pass alone cannot establish speedup. L is a 36-parameter linear map without intercept. T, Z and QA each have 3554 parameters.

With mean source training behavior H₀, arm E uses only T(H₀,E) and I only T(H,E)−T(H₀,E). Both ablate the same T at inference. Their sum reconstructs T logit increments per event. The mean anchor may represent no actual behavioral state, so E interpretation depends on the anchor. All zero-anchored models were checked for strictly zero increments with evidence cleared.

home is within-domain, zero pairs folds by number for zero-shot transfer and scale fits a shared dual-head multiplier in [0,2] per model and seed on target training folds, keeping source calibration unchanged and evaluation users separate. This low-parameter adaptation uses entire training folds. K uses warm KARL training and cold evaluation. X uses original XES. Pool three folds before averaging three seeds. User-clustered influence-function intervals adjust 13 pairs times two metrics per protocol, direction and head, excluding retraining uncertainty. All data are reused development data.

### Key evidence

Within KARL, T minus Z Instant loss was −0.002686, adjusted interval [−0.005246, −0.000126]. XES → KARL gave +0.033531, interval [+0.010260, +0.056802], with AUC down 0.02259. Retaining only E improved on T by 0.032532, but E versus O loss intervals included zero and AUC was lower. A shared main effect remains unconfirmed. Reverse transfer T also failed to beat O.

XES-trained T had P95 absolute Instant logit corrections of 0.591 locally and 1.707 on KARL, versus 0.350 and 0.546 for Z. Retraining with different batch order still gave T loss 0.413376 on XES → KARL. Target training-fold scaling restored T to 0.379695 but QA also reached 0.378273. Magnitude shifts explain some failure without identifying a unique cause.

### Held-out metrics

Rows give Curve loss / AUC and Instant loss / AUC. See [full results](../../artifacts/text-pilot/ad24/scores.json) and [alternative batch order and magnitude diagnostics](../../artifacts/text-pilot/ad24/audit.json).

#### home from K, 139 users, 3058 observations

- O 0.378645 / 0.844013 0.373284 / 0.850844
- QA 0.368195 / 0.855803 0.366489 / 0.858118
- Z 0.374967 / 0.849460 0.370329 / 0.855216
- T 0.374399 / 0.849171 0.367644 / 0.855945
- M 0.377937 / 0.848151 0.370518 / 0.854447
- L 0.374553 / 0.848306 0.370008 / 0.854342
- E 0.374322 / 0.848741 0.369954 / 0.854080
- I 0.379384 / 0.844025 0.370961 / 0.852670

#### zero from K, 960 users, 5651 observations

- O 0.338579 / 0.740403 0.322267 / 0.753754
- QA 0.346516 / 0.737073 0.325367 / 0.752092
- Z 0.341255 / 0.735821 0.323217 / 0.750553
- T 0.339427 / 0.740624 0.323662 / 0.750679
- M 0.342647 / 0.738209 0.324959 / 0.748707
- L 0.339666 / 0.739867 0.324018 / 0.751921
- E 0.341521 / 0.737090 0.324538 / 0.752054
- I 0.339877 / 0.740977 0.321902 / 0.751940

#### scale from K, 960 users, 5651 observations

- O 0.338579 / 0.740403 0.322267 / 0.753754
- QA 0.338575 / 0.740475 0.322245 / 0.753754
- Z 0.338662 / 0.740188 0.322314 / 0.753592
- T 0.338823 / 0.740115 0.322658 / 0.752762
- M 0.338579 / 0.740403 0.322267 / 0.753754
- L 0.338735 / 0.740197 0.322466 / 0.753391
- E 0.338802 / 0.740112 0.322501 / 0.753522
- I 0.338436 / 0.740750 0.322137 / 0.753678

#### home from X, 960 users, 5651 observations

- O 0.322552 / 0.740419 0.315046 / 0.753615
- QA 0.313418 / 0.764633 0.308964 / 0.773389
- Z 0.321674 / 0.744891 0.315201 / 0.757151
- T 0.319160 / 0.751180 0.313512 / 0.762330
- M 0.319443 / 0.750632 0.313812 / 0.763416
- L 0.321540 / 0.742983 0.314799 / 0.755873
- E 0.320320 / 0.741723 0.313821 / 0.757425
- I 0.319543 / 0.749331 0.313348 / 0.759730

#### zero from X, 139 users, 3058 observations

- O 0.396626 / 0.843951 0.383626 / 0.850804
- QA 0.442326 / 0.794918 0.416632 / 0.831324
- Z 0.395617 / 0.835027 0.380049 / 0.845974
- T 0.460833 / 0.798049 0.413580 / 0.823383
- M 0.492980 / 0.775459 0.464074 / 0.792547
- L 0.394497 / 0.837830 0.380947 / 0.846439
- E 0.393883 / 0.836192 0.381048 / 0.843756
- I 0.430717 / 0.806172 0.391306 / 0.834006

#### scale from X, 139 users, 3058 observations

- O 0.396626 / 0.843951 0.383626 / 0.850804
- QA 0.395061 / 0.834248 0.378273 / 0.848508
- Z 0.394920 / 0.835496 0.379544 / 0.846485
- T 0.395276 / 0.834898 0.379695 / 0.845984
- M 0.395675 / 0.836101 0.381027 / 0.845648
- L 0.394714 / 0.837138 0.380810 / 0.846343
- E 0.392083 / 0.838938 0.379413 / 0.845991
- I 0.395964 / 0.835594 0.380647 / 0.847312

### Reproduction

[Batch job](#archived-source), [model](#archived-source) (`ad24.py`), [scoring](#archived-source) (`score_ad24.py`) and [verification](#archived-source) (`check_ad16_29.py`). Requires AD23 caches. Maximum per-event QA error 0.0, threshold below 1e−6. K and X training counts for folds 2/3/4 [8453, 8999, 9620, 7640, 7454, 7812]. CPU FP32, single thread per process, seeds 2041–2043, AdamW 0.002, batch 256, 8 epochs, clipping at 1 and equal head weights. Main run 54 fits, 14328 steps, 7.489 process seconds at 480,505 cached labels/second. Timing includes initialization and training, counting labels per epoch. Reading, verification, adaptation and saving bring the total to 9.340 process seconds, excluding startup and aggregate scoring. Raw review throughput —. Initial independent batch order initialized shuffling with seed+24000 for another 54 fits in 8.265 process seconds. Later runs adopted QA batch order for strict pairing. All original records remain.

Revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, git_dirty=true. [Source 1](../../artifacts/sources/experiment-sources/3b8cf040f5a6205cbe07a18122f562914b55982da3f67a9e9f84bff7a314c2de/source.zip), [Source 2](../../artifacts/sources/experiment-sources/772f562f66db48c03b9a68c7f90222177cccfbb2102774602189bb14fb6d6c04/source.zip), [Source 3](../../artifacts/sources/experiment-sources/9e550baa90e784f98051b27575b452f1918e632748506b1850732ba92f1cbac7/source.zip).

- [K2](../../artifacts/text-pilot/ad24/K2.json) · [Alternative order](../../artifacts/text-pilot/ad24/alternate/K2.json)
- [K3](../../artifacts/text-pilot/ad24/K3.json) · [Alternative order](../../artifacts/text-pilot/ad24/alternate/K3.json)
- [K4](../../artifacts/text-pilot/ad24/K4.json) · [Alternative order](../../artifacts/text-pilot/ad24/alternate/K4.json)
- [X2](../../artifacts/text-pilot/ad24/X2.json) · [Alternative order](../../artifacts/text-pilot/ad24/alternate/X2.json)
- [X3](../../artifacts/text-pilot/ad24/X3.json) · [Alternative order](../../artifacts/text-pilot/ad24/alternate/X3.json)
- [X4](../../artifacts/text-pilot/ad24/X4.json) · [Alternative order](../../artifacts/text-pilot/ad24/alternate/X4.json)

<a id="ad25"></a>

## AD25 · Saturating readout and fixed gates

[Raw evidence](../../artifacts/text-pilot/ad25/)

Keep fixed uncertainty gate BP as a cross-domain control. XES → KARL reduced loss on both heads across all three folds, but both AUC point estimates dipped and KARL → XES failed to replicate. No stable difference emerged between fixed and learned gates. Equivalence remains unproven. Retain AD17 QA within domains.

### Design

Reuse [AD23](dynamics.md#ad23) original panel caches and [AD24](dynamics.md#ad24) intercept-free linear readout. Fix E to 18 AD17 QA association features and H to the other 57 behavioral columns. Each head has one weight row with correction λ(H) g(E). U uses WE and B uses C tanh(WE/C), fixing C at 0.5 logit. Slopes match at zero and B bounds each absolute correction at 0.5. This leaves the norm of W unrestricted, so global input sensitivity and domain drift remain concerns. All combinations trained from scratch without searching C.

Second letter O means λ=1, N means 1/√n (prior same-card responses including initial study), P means 4p(1−p) (frozen uncalibrated current Instant probability shared across heads) and L means sigmoid(Hw+b) with zero-initialized weights and bias. Fixed arms have 36 evidence parameters. Learned arms add 58. All gates are nonnegative with zero correction at zero evidence. Standalone O is the calibrated baseline without associations, QA original, Z inference subtraction and T training differencing. No adaptation used target labels.

### Interpretation

XES → KARL BP versus O gave Instant loss difference −0.003042, interval [−0.005849, −0.000235], and Curve difference −0.004536, interval [−0.008687, −0.000385]. AUC differences were −0.001973 and −0.002687 respectively, both intervals including zero. Reverse Instant +0.000653 and Curve +0.000227 loss differences were unconfirmed. Loss gains cannot establish better ranking or causal memory effects.

Against linear arms with matched gates, saturation worsened all four within-domain Instant point estimates in both domains and improved seven of eight transfer comparisons, but all paired loss intervals included zero. XES → KARL BP differed from UP by only about +0.000004. The clear benefit is bounded output extremes. BP and BL showed no detectable loss difference across four settings and both heads. The XES-trained learned gate median shifted from 0.696 locally to 0.902 on KARL. Fixed gates also vary with input distributions.

### Full held-out performance

Rows give Curve loss / AUC then Instant loss / AUC. Experimental arms add P95 / maximum absolute Instant correction and median gate. Pool three folds before averaging three seed metrics. Magnitudes pool seeds and events. User-clustered influence-function Bonferroni 95% simultaneous intervals cover 26 pairs times two metrics per protocol, direction and head, excluding retraining and cross-round exploration uncertainty. See [full intervals and fold results](../../artifacts/text-pilot/ad25/scores.json).

#### home from K, 139 users, 3058 observations

- O 0.378645 / 0.844013 0.373284 / 0.850844
- QA 0.368195 / 0.855803 0.366489 / 0.858118
- Z 0.374967 / 0.849460 0.370329 / 0.855216
- T 0.374399 / 0.849171 0.367644 / 0.855945
- UO 0.374553 / 0.848306 0.370008 / 0.854342 0.4470 / 1.4591 1.0000
- UN 0.374292 / 0.848420 0.369799 / 0.854531 0.4517 / 1.2425 1.0000
- UP 0.374731 / 0.847451 0.369493 / 0.854271 0.3288 / 0.9760 0.5287
- UL 0.374205 / 0.848605 0.369991 / 0.854472 0.4894 / 1.6314 0.8547
- BO 0.374777 / 0.848039 0.370202 / 0.854059 0.3748 / 0.4987 1.0000
- BN 0.374603 / 0.848078 0.370034 / 0.854208 0.3688 / 0.4971 1.0000
- BP 0.375048 / 0.847120 0.369834 / 0.853943 0.2828 / 0.4689 0.5287
- BL 0.374549 / 0.848302 0.370159 / 0.854091 0.3884 / 0.4849 0.9543

#### zero from K, 960 users, 5651 observations

- O 0.338579 / 0.740403 0.322267 / 0.753754
- QA 0.346516 / 0.737073 0.325367 / 0.752092
- Z 0.341255 / 0.735821 0.323217 / 0.750553
- T 0.339427 / 0.740624 0.323662 / 0.750679
- UO 0.339666 / 0.739867 0.324018 / 0.751921 0.3413 / 1.3830 1.0000
- UN 0.339965 / 0.739455 0.324255 / 0.751174 0.3745 / 1.4958 1.0000
- UP 0.339219 / 0.740100 0.323364 / 0.752803 0.2572 / 1.4506 0.4045
- UL 0.339666 / 0.739738 0.323731 / 0.752027 0.3159 / 1.2553 0.7414
- BO 0.339334 / 0.739828 0.323610 / 0.752185 0.3198 / 0.4965 1.0000
- BN 0.339521 / 0.739475 0.323694 / 0.751637 0.3375 / 0.4976 1.0000
- BP 0.338806 / 0.740096 0.322920 / 0.752984 0.2360 / 0.4923 0.4045
- BL 0.339365 / 0.739868 0.323525 / 0.752364 0.2955 / 0.4546 0.8409

#### home from X, 960 users, 5651 observations

- O 0.322552 / 0.740419 0.315046 / 0.753615
- QA 0.313418 / 0.764633 0.308964 / 0.773389
- Z 0.321674 / 0.744891 0.315201 / 0.757151
- T 0.319160 / 0.751180 0.313512 / 0.762330
- UO 0.321540 / 0.742983 0.314799 / 0.755873 0.2152 / 0.8001 1.0000
- UN 0.321508 / 0.743079 0.314788 / 0.755886 0.2163 / 0.6569 1.0000
- UP 0.321661 / 0.743196 0.314911 / 0.755045 0.1425 / 0.5198 0.4045
- UL 0.321404 / 0.744313 0.314739 / 0.756318 0.2183 / 0.7996 0.6401
- BO 0.321652 / 0.742400 0.314868 / 0.755502 0.2018 / 0.4667 1.0000
- BN 0.321614 / 0.742491 0.314854 / 0.755513 0.2016 / 0.4338 1.0000
- BP 0.321728 / 0.742772 0.314972 / 0.754822 0.1366 / 0.3889 0.4045
- BL 0.321536 / 0.743383 0.314768 / 0.755880 0.1951 / 0.4249 0.6963

#### zero from X, 139 users, 3058 observations

- O 0.396626 / 0.843951 0.383626 / 0.850804
- QA 0.442326 / 0.794918 0.416632 / 0.831324
- Z 0.395617 / 0.835027 0.380049 / 0.845974
- T 0.460833 / 0.798049 0.413580 / 0.823383
- UO 0.394497 / 0.837830 0.380947 / 0.846439 0.3883 / 0.9927 1.0000
- UN 0.394592 / 0.838576 0.381458 / 0.846764 0.3480 / 0.8970 1.0000
- UP 0.392328 / 0.839645 0.380581 / 0.848334 0.2569 / 0.8696 0.5287
- UL 0.397056 / 0.833559 0.381794 / 0.844569 0.4876 / 1.1715 0.8543
- BO 0.393595 / 0.840008 0.380598 / 0.847368 0.3240 / 0.4794 1.0000
- BN 0.393847 / 0.840565 0.381151 / 0.847612 0.2947 / 0.4798 1.0000
- BP 0.392089 / 0.841264 0.380585 / 0.848831 0.2296 / 0.4676 0.5287
- BL 0.393811 / 0.839087 0.380513 / 0.846717 0.3549 / 0.4688 0.9015

### Reproduction

[Batch job](#archived-source), [model](#archived-source) (`ad25.py`), [statistics](#archived-source) (`score_ad25.py`) and [checks](#archived-source) (`check_ad16_29.py`). Match folds 2/3/4 across warm-training cold-evaluation KARL and original XES. K and X training labels [8453, 8999, 9620, 7640, 7454, 7812]. Maximum per-event QA error 0, threshold below 1e−6. UO and AD24 L matched exactly per event locally and in transfer. CPU FP32, one thread per process, 2041–2043, paired initialization and batches across eight arms, AdamW 0.002, batch 256, 8 epochs, clipping at 1 and equal head weights. Initialization and training took 144 fits, 38208 steps and 8.040 process seconds at 1,193,515 cached labels/second counted per epoch. Cache reads, prediction, verification and saving bring the total to 9.489 process seconds, excluding startup, upstream caches and final scoring. Raw review throughput —.

Revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, git_dirty=true. [Source 1](../../artifacts/sources/experiment-sources/0ad9985e87d5b6619207acec30b67373b6d712e596406922f6f6d5d0da52d8e6/source.zip), [Source 2](../../artifacts/sources/experiment-sources/a80cc66139d7ccd0c2c8ae47150025127025d290a6bcdb93e1dfad98d8b52c6c/source.zip). [K2](../../artifacts/text-pilot/ad25/K2.json), [K3](../../artifacts/text-pilot/ad25/K3.json), [K4](../../artifacts/text-pilot/ad25/K4.json), [X2](../../artifacts/text-pilot/ad25/X2.json), [X3](../../artifacts/text-pilot/ad25/X3.json), [X4](../../artifacts/text-pilot/ad25/X4.json).

<a id="ad26"></a>

## AD26 · Testing semantic pairing under uncertainty gating

[Raw evidence](../../artifacts/text-pilot/ad26/)

Both [AD25](dynamics.md#ad25) XES → KARL loss gains reproduced per event, but accurate cross-card semantic pairing cannot explain them conclusively. Real pairings predict within KARL without proven superiority over a matched-budget behavioral model. Keep AD17 QA fixed. BP remains outside the default transfer protocol.

### Three checks

- Semantic pairing. BP uses fixed 18-dimensional QA, gate 4p(1−p) and bounded readout 0.5 tanh(2WE). F fixes real training weights and permutes only at evaluation. P permutes training and evaluation and refits. Within each query shuffle similarity among historical events with identical six-window memberships. This preserves each window’s similarity distribution, family exclusion, outcomes, timing, live R and target probability. Singletons stay fixed. Cross three permutations with three training seeds and average metrics over nine prediction sets. Retained semantic density and some behavior prevent testing all semantic signals.
- Parameter-matched behavior control H. Its 18 columns comprise a constant, two global decayed history statistics, target interval, two source-calibrated logits and transformed counts and accuracy per window across six windows. It shares history family exclusions without similarity inputs. Like BP it has 36 weights with matched gate, cap, initialization, batch order and optimization budget. H allows overall bias as a behavioral prediction control. O uses only frozen dual heads calibrated on source data.
- Expanded panel. AD18 Y has 1920 users and 10867 predictions, disjoint from original XES users and excluded from current fitting. Prior AD18–20 development use precludes independent unseen confirmation. K → Y uses only KARL calibration and model. X → Y reuses the original XES model. Official tests stayed sealed.

### Findings

XES → KARL Instant loss fell from O 0.383626 to BP 0.380585. All three permutations of both F and P scored below BP, averaging 0.379952 and 0.379518 respectively, with difference intervals including zero. H scored 0.374504 and BP minus H was +0.006081, adjusted interval [+0.00256,+0.00960]. H also won on Curve. BP lost about 0.001973 Instant AUC versus O. Fewer comparisons than AD25 narrowed intervals on identical predictions, providing no independent evidence.

KARL → XES failed to beat O on Instant for both original and Y panels. Y BP minus O was +0.000528, interval about [−0.00063,+0.00168]. Curve also showed no gain. Neither local nor expanded XES confirmed BP superiority over permutations. Within KARL, Instant BP 0.369834 beat F 0.374008 and P 0.373412 with both adjusted intervals excluding zero, but the difference from H 0.370745 fell short. Separate model comparisons cannot establish conditional semantic gains over behavior.

### Held-out metrics

Rows give Curve loss / AUC and Instant loss / AUC. Pool three folds before averaging metrics. User-clustered influence-function intervals use Bonferroni 95% simultaneous correction over five pairs times two metrics per direction and head, excluding training and permutation randomness and cross-round exploration. Three permutations cannot provide an exact randomization test or establish equivalence. See [permutations, fold losses and intervals](../../artifacts/text-pilot/ad26/scores.json).

#### K → K, 139 users, 3058 observations

- O 0.378645 / 0.844013 0.373284 / 0.850844
- BP 0.375048 / 0.847120 0.369834 / 0.853943
- H 0.376437 / 0.846897 0.370745 / 0.853003
- F 0.378704 / 0.843833 0.374008 / 0.850536
- P 0.378639 / 0.844077 0.373412 / 0.850781

#### K → X, 960 users, 5651 observations

- O 0.338579 / 0.740403 0.322267 / 0.753754
- BP 0.338806 / 0.740096 0.322920 / 0.752984
- H 0.341214 / 0.740382 0.322412 / 0.754154
- F 0.338287 / 0.740377 0.321928 / 0.753733
- P 0.338575 / 0.740502 0.322059 / 0.753817

#### K → Y, 1920 users, 10867 observations

- O 0.347997 / 0.750690 0.335598 / 0.754848
- BP 0.348425 / 0.750135 0.336126 / 0.754133
- H 0.350638 / 0.750374 0.335532 / 0.755438
- F 0.348144 / 0.750005 0.335877 / 0.753814
- P 0.348034 / 0.750600 0.335524 / 0.754529

#### X → X, 960 users, 5651 observations

- O 0.322552 / 0.740419 0.315046 / 0.753615
- BP 0.321728 / 0.742772 0.314972 / 0.754822
- H 0.318741 / 0.746659 0.311959 / 0.760913
- F 0.322075 / 0.742241 0.314943 / 0.754644
- P 0.322010 / 0.742590 0.314864 / 0.754648

#### X → K, 139 users, 3058 observations

- O 0.396626 / 0.843951 0.383626 / 0.850804
- BP 0.392089 / 0.841264 0.380585 / 0.848831
- H 0.387380 / 0.843975 0.374504 / 0.851251
- F 0.391339 / 0.842562 0.379952 / 0.849454
- P 0.390645 / 0.842900 0.379518 / 0.849660

#### X → Y, 1920 users, 10867 observations

- O 0.333524 / 0.750724 0.329439 / 0.754657
- BP 0.332329 / 0.752535 0.328882 / 0.755963
- H 0.329975 / 0.754934 0.326441 / 0.760377
- F 0.332252 / 0.752849 0.328846 / 0.755967
- P 0.332196 / 0.752917 0.328889 / 0.755684

### Reproduction and cost

[Batch job](#archived-source), [features](#archived-source) (`ad26_features.py`), [fitting](#archived-source) (`ad26.py`), [statistics](#archived-source) (`score_ad26.py`) and [checks](#archived-source) (`check_ad16_29.py`). K and X permutation streams each start at 26026, Y at 26026 plus fold number. Real features matched caches within absolute error 1e−6. Maximum QA error per event was 0 on both heads. BP matched AD25 per event locally and in transfer. Fold JSON files report fractions of inputs changed by the three permutations.

Outer folds 2/3/4, warm training and cold evaluation on KARL, original XES, K and X training counts [8453, 8999, 9620, 7640, 7454, 7812]. CPU FP32, one thread per process, seeds 2041–2043, AdamW 0.002, batch 256, 8 epochs, clipping at 1 and equal head weights. Initialization and training covered 90 fits, 23880 steps and 7.448 process seconds at 805,280 cached labels/second counted per epoch. Features took another 15.569 process seconds. Fit processes including loading, verification, prediction and saving totaled 10.371 seconds, excluding startup, upstream replay and aggregate statistics. Raw review throughput —.

Revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, git_dirty=true. [Source 1](../../artifacts/sources/experiment-sources/1f2d9c164a384cf5f030b0622e3d12ddf38f9ee5df1cb6e071fab4ee0e545666/source.zip), [Source 2](../../artifacts/sources/experiment-sources/73a835d4a69a1e3b803c2348873b5e59acc28a1cb50c421130408cabee392efa/source.zip), [Source 3](../../artifacts/sources/experiment-sources/82a4f8a27bcc713631ce3734fbcf77d4233a5ff0e400d46efb1eae53f33384df/source.zip). [K2](../../artifacts/text-pilot/ad26/K2.json), [K3](../../artifacts/text-pilot/ad26/K3.json), [K4](../../artifacts/text-pilot/ad26/K4.json), [X2](../../artifacts/text-pilot/ad26/X2.json), [X3](../../artifacts/text-pilot/ad26/X3.json), [X4](../../artifacts/text-pilot/ad26/X4.json), [featuresK](../../artifacts/text-pilot/ad26/featuresK.json), [featuresX](../../artifacts/text-pilot/ad26/featuresX.json), [features2](../../artifacts/text-pilot/ad26/features2.json), [features3](../../artifacts/text-pilot/ad26/features3.json), [features4](../../artifacts/text-pilot/ad26/features4.json).

<a id="ad27"></a>

## AD27 · Association gains after freezing the behavioral model

[Raw evidence](../../artifacts/text-pilot/ad27/)

Real associative evidence adds predictive information to a strong behavioral model within KARL. Original and expanded XES and bidirectional module transfer failed to replicate this. Retain AD17 QA feature and within-domain comparison requirements.

### Main results

KARL Instant loss fell from behavior-only 0.369877 to 0.366210, difference −0.003668, adjusted user-clustered interval [−0.006821, −0.000515]. AUC rose from 0.854223 to 0.857236. Instant loss and AUC improved after correction versus behavior alone, a matched-budget extra behavioral readout, evaluation-only permutation and retrained permutation. Both heads reduced loss versus behavior alone in all nine three-fold by three-seed combinations, but the pooled Curve loss interval included zero.

Post hoc versus [AD17 QA](dynamics.md#ad16), KARL Instant won only 5/9 combinations, difference −0.000280, interval [−0.002525, +0.001965], with AUC lower by 0.000882. Curve loss 0.369120 exceeded QA 0.368195. Point estimates cannot establish superiority over QA. The full two-stage model has 3554 behavioral and 36 incremental parameters plus frozen backbone and common calibration.

XES → KARL full transfer scored 0.409345 and switching to local behavior gave 0.370641. Most gain came from replacing the behavioral baseline, which alone scored 0.369877 locally. Transferring only associations from KARL → XES raised Instant loss by 0.000760 and 0.000730 on original and expanded panels respectively. Intervals against local behavior included zero in all directions. With no confirmed local XES gain, differing cognitive laws cannot yet explain transfer failure.

### Methods

Reuse [AD26](dynamics.md#ad26) data, similarity permutations and BP. K uses warm KARL families for training and cold for evaluation. X is original XES and Y its repeatedly used development expansion. Y shares no users with X and stays outside training. Sealed sets remained closed. Models serve offline prediction only.

1. O reuses AD17 behavior-only architecture. Zero the 18 association slots among 75 inputs, verify 30 other semantic statistics are zero and keep behavior and calibration. Split outer training users into three groups with seed 27000 plus fold number. For each group refit calibration and behavior on the other two, predicting each record out of fold exactly once. Final evaluation uses behavior fit on all outer training users. Both heads of O and QA reproduced exactly with error 0 against a strict threshold below 1e−6.
2. Train only the increment on frozen out-of-fold behavioral logits. BP uses 4p(1−p) × 0.5 tanh(2WE), with raw frozen RWKV Instant probability p and unchanged 18-dimensional AD17 QA E. H substitutes 18 behavioral inputs. F uses real weights and shuffles semantic pairings at evaluation. P permutes both training and evaluation. Shuffle within identical window memberships, crossing three permutations and three seeds. H uses source-fold calibration. Inner cross-fitting covers only frozen behavioral offsets. H supplements O and cannot replace it.
3. Full transfer uses source calibration, behavioral network and increment. Module transfer uses target training users for calibration and behavior with fully frozen increment, so the full system is not zero-shot. Checks confirmed identical per-event BP logit increments across transfer modes and exact local O matches after switching models. No transfer multiplier was tuned.

### Held-out results

Letters denote association source, evaluation panel and behavior source in order. Rows give Curve loss / AUC then Instant loss / AUC. Pool three folds before averaging seed metrics. BP minus O intervals cluster by user with Bonferroni 95% simultaneous correction across five pairs times two metrics per scenario and head. Post hoc QA comparisons adjust four tests separately per domain. Intervals omit retraining, permutation variation and cross-round selection. Overlapping training data make the nine combinations dependent. See [full results](../../artifacts/text-pilot/ad27/scores.json) and [fold and seed checks](../../artifacts/text-pilot/ad27/audit.json).

#### KKK, 139 users, 3058 observations

- O 0.372011 / 0.852008 0.369877 / 0.854223
- BP 0.369120 / 0.854393 0.366210 / 0.857236
- H 0.372277 / 0.852310 0.371243 / 0.853547
- F 0.372468 / 0.851558 0.369981 / 0.853978
- P 0.372403 / 0.851524 0.369935 / 0.853979
- Instant BP minus O, difference and interval -0.003668, -0.006821, -0.000515.

#### XXX, 960 users, 5651 observations

- O 0.313656 / 0.763832 0.308864 / 0.773373
- BP 0.314022 / 0.763793 0.309341 / 0.772862
- H 0.313941 / 0.763079 0.309039 / 0.773056
- F 0.314101 / 0.763432 0.309107 / 0.773002
- P 0.313755 / 0.763632 0.308870 / 0.773190
- Instant BP minus O, difference and interval +0.000477, -0.000174, +0.001129.

#### XYX, 1920 users, 10867 observations

- O 0.324438 / 0.766550 0.322641 / 0.770051
- BP 0.324647 / 0.766493 0.322721 / 0.770207
- H 0.324490 / 0.765781 0.323022 / 0.769153
- F 0.324561 / 0.766541 0.322698 / 0.770190
- P 0.324579 / 0.766230 0.322784 / 0.769849
- Instant BP minus O, difference and interval +0.000080, -0.000400, +0.000560.

#### KXK, 960 users, 5651 observations

- O 0.345715 / 0.739333 0.323620 / 0.753125
- BP 0.345570 / 0.738848 0.324471 / 0.752166
- H 0.343393 / 0.739321 0.324979 / 0.752990
- F 0.344903 / 0.738897 0.323512 / 0.752934
- P 0.345680 / 0.739182 0.323489 / 0.753084
- Instant BP minus O, difference and interval +0.000852, -0.000849, +0.002553.

#### KXX, 960 users, 5651 observations

- O 0.313656 / 0.763832 0.308864 / 0.773373
- BP 0.314029 / 0.763085 0.309624 / 0.772087
- H 0.313677 / 0.763306 0.309634 / 0.772576
- F 0.313608 / 0.763560 0.308874 / 0.772867
- P 0.314048 / 0.763354 0.309019 / 0.773127
- Instant BP minus O, difference and interval +0.000760, -0.000934, +0.002453.

#### KYK, 1920 users, 10867 observations

- O 0.354820 / 0.748467 0.337884 / 0.755285
- BP 0.354872 / 0.747613 0.338692 / 0.754637
- H 0.352979 / 0.748335 0.339345 / 0.754899
- F 0.354422 / 0.747543 0.338450 / 0.754300
- P 0.354813 / 0.748159 0.337947 / 0.754942
- Instant BP minus O, difference and interval +0.000808, -0.000346, +0.001962.

#### KYX, 1920 users, 10867 observations

- O 0.324438 / 0.766550 0.322641 / 0.770051
- BP 0.325045 / 0.765772 0.323371 / 0.769495
- H 0.324613 / 0.765895 0.323343 / 0.769141
- F 0.324956 / 0.765645 0.323448 / 0.768983
- P 0.324826 / 0.765852 0.322999 / 0.769551
- Instant BP minus O, difference and interval +0.000730, -0.000412, +0.001871.

#### XKX, 139 users, 3058 observations

- O 0.432752 / 0.802628 0.408407 / 0.838786
- BP 0.434754 / 0.802307 0.409345 / 0.838250
- H 0.432501 / 0.806102 0.405304 / 0.838063
- F 0.434548 / 0.802152 0.409521 / 0.838198
- P 0.433412 / 0.802365 0.408365 / 0.838518
- Instant BP minus O, difference and interval +0.000938, -0.000853, +0.002728.

#### XKK, 139 users, 3058 observations

- O 0.372011 / 0.852008 0.369877 / 0.854223
- BP 0.373867 / 0.850642 0.370641 / 0.853595
- H 0.373580 / 0.851923 0.371000 / 0.853345
- F 0.373050 / 0.851389 0.370363 / 0.853969
- P 0.372593 / 0.851685 0.370016 / 0.854171
- Instant BP minus O, difference and interval +0.000763, -0.000728, +0.002255.

### Reproduction and cost

[Batch job](#archived-source), [training](#archived-source) (`ad27.py`), [scoring](#archived-source) (`score_ad27.py`), [QA comparison](#archived-source) (`audit_ad27.py`) and [checks](#archived-source) (`check_ad16_29.py`). Outer folds 2/3/4, K and X labels [8453, 8999, 9620, 7640, 7454, 7812]. CPU FP32 readout, one thread per process, seeds 2041–2043, AdamW 0.002, batch 256, 8 epochs, clipping at 1 and equal head weights. Fits comprised 54 inner, 18 full behavior and 90 incremental models, totaling 38256 steps and 9.803 process seconds at 978,866 cached labels/second counted per epoch. Timing includes behavior prediction and training, excluding inner calibration preparation and final incremental inference. Data preparation, verification and output bring the total to 12.411 process seconds, excluding startup, upstream replay and aggregate statistics. Raw review throughput —.

Revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, git_dirty=true. [Source 1](../../artifacts/sources/experiment-sources/4e4c0cf8667d19802ce39f7f36ab8aaa73cfd1e1b3e2936360b0692efef6b0dd/source.zip), [Source 2](../../artifacts/sources/experiment-sources/7926d2272d314bb0f08b551779f001f7111367a1ba3cf663e8a3e789b7392711/source.zip), [Source 3](../../artifacts/sources/experiment-sources/e9c79955155f5ac2842e733549035f2171490f0f491536a5c38467fe1cf1072b/source.zip). [fold 2](../../artifacts/text-pilot/ad27/fold2.json), [fold 3](../../artifacts/text-pilot/ad27/fold3.json), [fold 4](../../artifacts/text-pilot/ad27/fold4.json).

<a id="ad28"></a>

## AD28 · Cross-domain comparability and content validity

[Raw evidence](../../artifacts/text-pilot/ad28/)

2026-12-07, uncommitted development diagnostics. Freeze [AD27](dynamics.md#ad27) local predictions. BP uses genuine associations, O frozen behavior and P refitted permuted pairings. Δ is BP minus control Instant binary LogLoss, negative indicating improvement. K denotes KARL, X original XES and Y the previously used expansion. See [numerical records](../../artifacts/text-pilot/ad28/scores.json) for both heads and all strata.

### Largest differences

Median strictly intervening events from other families between two same-card responses were 101, 1 and 1 respectively. K, X and Y had median eligible histories of 426, 154 and 150, median historical accuracy of 67.2%, 79.6% and 80.3%, and median same-card intervals of 39.1, 3.17 and 3.36 hours. Median RMS across 18 E columns was 0.249, 0.157 and 0.158. Median nearest-neighbor cosine was conversely 0.572, 0.719 and 0.717. Only one prior response existed for 59.8% of K targets and about 97.5% of both X and Y.

Six-column evidence RMS since the last same-card event fell below 1e−6 for K 183/3058, X 4071/5651 and Y 7805/10867. Empty windows, single responses, uniform outcomes and cancellation can all yield zero despite associations. At strength at least 0.2, K’s 1983 predictions had Δ −0.00611, conservative interval [−0.01180, −0.00041], X’s 835 had +0.00140 and Y’s 1535 had +0.00104. Isolating window effects requires ablation holding other signals fixed.

### Distribution matching

Match one to one without replacement, blind to current outcome and loss. Match prior same-card count exactly. Level one adds same-card interval, other-family history length, historical accuracy and 18-dimensional E RMS. Level two adds intervening other-family event count. Level three adds maximum other-family cosine and frozen behavior Instant probability averaged over three seeds. Apply log1p to continuous time and count columns. Cap each dimension’s distance at 0.5 times the square root of mean within-domain variance across domains. Greedily pair in ascending standardized Euclidean distance. Rematching each level gives nonnested samples. Rows report pair counts, K users, K and counterpart Δ, interval for their difference and maximum absolute standardized mean difference.

- X level 1, 1044 pairs, K 124 users, -0.00449 / +0.00046, interval [-0.01030, +0.00040], maximum difference 0.086.
- X level 2, 328 pairs, K 71 users, -0.00212 / +0.00018, interval [-0.01138, +0.00680], maximum difference 0.131.
- X level 3, 42 pairs, K 20 users, -0.00572 / +0.00069, interval [-0.02424, +0.01142], maximum difference 0.138.
- Y level 1, 1207 pairs, K 127 users, -0.00461 / +0.00057, interval [-0.01027, -0.00008], maximum difference 0.089.
- Y level 2, 359 pairs, K 80 users, -0.00258 / -0.00006, interval [-0.01065, +0.00559], maximum difference 0.117.
- Y level 3, 71 pairs, K 34 users, -0.00466 / -0.00060, interval [-0.01972, +0.01161], maximum difference 0.139.

Matching intervening counts narrowed point estimate differences but sharply reduced samples with residual imbalance. Level three covers only about 1.4% and 2.3% of K, insufficient to establish shared patterns under identical conditions or estimate how much this variable explains. Strength matching describes common support without intervening.

### Selection and content

[Original KARL selection](#archived-source) (`text_long_data.py`) requires second-half cold-family reviews with positional gap at least 3. [XES](#archived-source) (`xes_replay.py`) selects one eligible repeat target per timestamp. Applying both position rules post hoc to X and Y retained 2277 and 4237 observations, both with median intervening count 3 and Δ +0.000472 and −0.000126 respectively. Restricting family buckets by the same hash rule retained 568 and 1062, with Δ +0.000562 and −0.000899. All intervals include zero. The [selection audit](../../artifacts/text-pilot/ad28/selection.json) retained these families in training, precluding a true cold-family split.

Use [XES02](#archived-source) (`xes02.py`) training and validation item concept Jaccard, counting any nonempty intersection as a hit. Compare distinct strictly earlier item IDs outside the query family. The random baseline is the exact fraction of candidates sharing concepts. Split nearest-neighbor ties evenly. X had 5649 and Y 10854 queries with candidates. Nearest-neighbor hits reached 37.69% and 37.43%, versus random 3.26% and 3.28%. On 4081 and 7751 queries with both positive and negative candidates, query-weighted concept ranking AUC was 0.9147 and 0.9129, distinct from memory prediction AUC. Even nearest-neighbor hits showed no stable BP loss gain over O.

Proxies for images, formulas and numeric templates were the string image, double dollar signs and duplicates across distinct texts after NFKC, lowercasing, digit replacement and whitespace removal respectively. Template items had about 28%–29% nearest-neighbor hits versus 40% otherwise. Image items had about 35%–36% versus 38%. Formula items had about 38%–39% versus 34%. These descriptive groups differ in item composition and cannot establish image recognition, mathematical understanding or causal template effects. No items were removed or concepts fed to the model.

### Strata and statistics

Rows give event counts and Δ per stratum. Boundaries belong to the right group. prob is the behavioral prediction, distinct from raw gating probability. all, before and after give six-column RMS for full history, before and after the last same-card event respectively. strength covers all 18 columns. nearest is maximum similarity to a distinct eligible historical card, missing encoded as −1. Empty or single-user groups have no difference estimate.

- n, cutoffs [2, 3]. K 1828 (-0.00508) / 672 (-0.00137) / 558 (-0.00181). X 5506 (+0.00045) / 129 (+0.00194) / 16 (-0.00057). Y 10594 (+0.00013) / 238 (-0.00131) / 35 (-0.00603).
- gap, cutoffs [3600, 86400, 604800]. K 675 (-0.00530) / 448 (-0.00951) / 1095 (-0.00215) / 840 (-0.00122). X 2070 (+0.00013) / 1727 (+0.00049) / 898 (+0.00043) / 956 (+0.00125). Y 3862 (+0.00013) / 3354 (-0.00019) / 1915 (-0.00046) / 1736 (+0.00106).
- history, cutoffs [100, 300]. K 256 (-0.00512) / 785 (-0.00474) / 2017 (-0.00307). X 1899 (+0.00073) / 3042 (+0.00051) / 710 (-0.00033). Y 3681 (+0.00025) / 5936 (+0.00004) / 1250 (-0.00022).
- acc, cutoffs [0.6, 0.8]. K 822 (-0.00755) / 1627 (-0.00290) / 609 (-0.00047). X 653 (+0.00226) / 2209 (+0.00047) / 2789 (+0.00007). Y 1452 (+0.00103) / 3830 (+0.00016) / 5585 (-0.00022).
- since, cutoffs [1, 2, 10, 50, 150]. K 0 (—) / 0 (—) / 123 (+0.00246) / 756 (-0.00576) / 1095 (-0.00566) / 1084 (-0.00089). X 2535 (+0.00035) / 622 (+0.00040) / 1377 (+0.00013) / 826 (+0.00112) / 221 (+0.00198) / 70 (+0.00018). Y 4794 (+0.00010) / 1232 (-0.00044) / 2815 (+0.00014) / 1559 (+0.00032) / 285 (-0.00017) / 182 (+0.00045).
- nearest, cutoffs [0.55, 0.7, 0.8]. K 1230 (-0.00630) / 1466 (-0.00116) / 257 (-0.00467) / 105 (-0.00549). X 357 (-0.00032) / 2118 (+0.00017) / 1835 (+0.00006) / 1341 (+0.00174). Y 704 (-0.00064) / 4109 (+0.00021) / 3498 (-0.00021) / 2556 (+0.00046).
- prob, cutoffs [0.5, 0.8, 0.95]. K 520 (-0.01082) / 648 (-0.00859) / 892 (+0.00033) / 998 (-0.00032). X 145 (+0.00570) / 852 (+0.00144) / 2762 (+0.00021) / 1892 (+0.00004). Y 279 (+0.00226) / 1687 (+0.00072) / 5279 (-0.00017) / 3622 (-0.00002).
- strength, cutoffs [0.1, 0.2, 0.35]. K 259 (+0.00025) / 742 (-0.00020) / 1353 (-0.00372) / 704 (-0.00867). X 1546 (-0.00014) / 2036 (-0.00022) / 1428 (+0.00090) / 641 (+0.00322). Y 3001 (+0.00007) / 3875 (-0.00011) / 2775 (+0.00008) / 1216 (+0.00073).
- all, cutoffs [1e-06, 0.2]. K 3 (+0.00000) / 1347 (+0.00022) / 1708 (-0.00674). X 95 (-0.00000) / 3214 (-0.00008) / 2342 (+0.00126). Y 164 (-0.00000) / 6118 (+0.00005) / 4585 (+0.00012).
- before, cutoffs [1e-06, 0.2]. K 37 (-0.01538) / 1358 (-0.00203) / 1663 (-0.00475). X 188 (+0.00039) / 3495 (+0.00031) / 1968 (+0.00078). Y 364 (-0.00107) / 6551 (-0.00003) / 3952 (+0.00036).
- after, cutoffs [1e-06, 0.2]. K 183 (+0.00571) / 892 (-0.00017) / 1983 (-0.00611). X 4071 (+0.00027) / 745 (+0.00056) / 835 (+0.00140). Y 7805 (-0.00004) / 1527 (-0.00027) / 1535 (+0.00104).
- image, cutoffs [0.5]. X 4345 (+0.00056) / 1306 (+0.00019). Y 8168 (-0.00005) / 2699 (+0.00048).
- math, cutoffs [0.5]. X 1196 (+0.00005) / 4455 (+0.00059). Y 2406 (+0.00051) / 8461 (-0.00004).
- template, cutoffs [0.5]. X 4543 (+0.00052) / 1108 (+0.00029). Y 8641 (+0.00001) / 2226 (+0.00034).
- top, cutoffs [0.5]. X 3520 (+0.00026) / 2129 (+0.00083). Y 6791 (+0.00001) / 4063 (+0.00020).

Intervals use user-clustered influence functions. Matching combines variances for independent user populations and adjusts 12 cross-domain Instant comparisons against O and P. Exploratory strata adjust 200 comparisons per domain and head and the position audit adjusts 16. Matches, models and thresholds stay fixed. Intervals omit rematching, training and cross-round selection uncertainty. Strata never inform tuning or filtering.

[Reproduction script](#archived-source), [events and content](#archived-source) (`ad28.py`), [matching](#archived-source) (`score_ad28.py`), [position audit](#archived-source) (`ad28_selection.py`), [tests](#archived-source) (`check_ad16_29.py`) and [build record](../../artifacts/text-pilot/ad28/build.json). Reuse AD27 folds 2/3/4 and seeds 2041–2043. Verify users and labels per record and aggregate dual-head differences within 1e−12. No new training. CPU cached similarities FP32 and statistics mainly FP64. Building, statistics and position checks totaled 4.135 process seconds excluding startup and upstream caches. Training batches, updates and raw review throughput are inapplicable.

Revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, git_dirty=true. [Source 1](../../artifacts/sources/experiment-sources/04687d26e36dc85549fea87e25b5a028aabe41a5155fa1d8eb9dbd5521344cd9/source.zip), [Source 2](../../artifacts/sources/experiment-sources/5545b00dda8cb0116ca3970490a51746eaf4c7ef406d90ecb2f85e1eff078e3d/source.zip), [Source 3](../../artifacts/sources/experiment-sources/8babc1af37d5d476c307b5861186b1f5b7509f22a6ad5533a0afe54c416ed9f3/source.zip).

<a id="ad29"></a>

## AD29 · Window ablation and evidence reliability

[Raw evidence](../../artifacts/text-pilot/ad29/)

Count had KARL’s lowest point estimate but gained only 0.000036 versus [AD27 BP](dynamics.md#ad27), adjusted interval [−0.000381,+0.000308], and 0.000316 versus AD17 QA, interval [−0.003073,+0.002441]. Retain QA and BP. Original XES, expanded XES and bidirectional module transfer confirmed no reliable gains.

### Methods

Freeze AD17 QA Qwen, window means, live R and scales without re-encoding. Reuse AD27 behavioral predictions and matched-budget behavioral correction H. Reconstruct three-fold user cross-fitted offsets using training users alone. Freeze behavior then train 18 intercept-free weights per head. BP is 4p(1−p) × 0.5 tanh(2WE), with original Instant prediction p. O is frozen behavior. All arms pair initialization and batch order.

- All, Before and After activate only the initial/repeat window pair for full history, before or after the last same-card event respectively. Each keeps six columns with 12 active association weights across heads and 36 parameters allocated. NoAfter disables only explicit After. All still contains intervening events. Train each arm from scratch. All computes covariance per window and cannot be replaced by summing Before and After.
- Each window counts strictly earlier other-family events n, fraction correct q and population similarity variance v. Count is √(n/(n+10)), Mix √(4q(1−q)) and Spread √(v/(v+0.05²)). These heuristic weights have no estimated confidence interpretation. Multiply all three original channels by the window weight before the linear layer. Event counts differ from independent card counts. Constants were fixed without search.
- Plain removes all gates. R uses only the product of the three weights and Dual adds the outer gate 4p(1−p). Count, Mix and Spread each keep the outer gate. P shuffles similarity within identical six-window memberships during retraining and evaluation. F shuffles only at evaluation. Gate statistics stay invariant. Cross three [AD26](dynamics.md#ad26) permutations with three seeds. BP, All, Before, After, R, Dual and post hoc Count have dedicated permutations. Others dissect mechanisms. H retains 36 parameters, exceeding the active capacity of six-column arms.

### Interpretation

[AD28](dynamics.md#ad28) showed larger gains with strong intervening evidence, but stratification cannot isolate that window as the driver. KARL After minus Before was −0.000516, interval [−0.003138,+0.002106]. Removing explicit After increased loss 0.000384 with interval including zero. All reached 0.366496 with six columns, loss difference versus AllP −0.003271, interval [−0.006409,−0.000133]. Equivalence to BP remains unproven.

KARL Dual increased loss versus BP by 0.000228, interval [−0.000516,+0.000973]. Post hoc Count beat O, H and both permutations without establishing gains from counting itself. Module-only Count transfer gave Instant loss differences versus local behavior of +0.000703, +0.000633 and +0.000713 for K → X, K → Y and X → K respectively, all intervals including zero. Evidence does not justify adding all three reliability constraints.

### Full metrics

Letters denote association source, evaluation panel and behavior source. K uses warm KARL training and cold evaluation, X original XES and Y reused expanded XES. Module-only transfer uses local target training users for behavior. Rows list Curve loss / AUC and Instant loss / AUC. Pool outer folds before averaging seeds. Primary analysis uses user-clustered Bonferroni correction across 38 pairs times two metrics per scenario and head. Supplementary Count comparisons adjust separately over both heads and metrics per scenario. They omit arm selection after primary results, cross-round exploration and training variation. Original and rerun primary results matched throughout. See [primary results](../../artifacts/text-pilot/ad29/scores.json), [post hoc Count audit](../../artifacts/text-pilot/ad29/audit.json) and [initial screen](../../artifacts/text-pilot/ad29/initial/scores.json).

#### KKK, 139 users, 3058 observations

- O 0.372011 / 0.852008 0.369877 / 0.854223
- H 0.372277 / 0.852310 0.371243 / 0.853547
- BP 0.369120 / 0.854393 0.366210 / 0.857236
- All 0.369480 / 0.854206 0.366496 / 0.857033
- Before 0.370654 / 0.853010 0.368091 / 0.855543
- After 0.370328 / 0.853448 0.367575 / 0.856061
- NoAfter 0.369519 / 0.854029 0.366593 / 0.856960
- Plain 0.369256 / 0.854813 0.366409 / 0.857424
- Count 0.369046 / 0.854459 0.366173 / 0.857289
- Mix 0.369172 / 0.854357 0.366249 / 0.857191
- Spread 0.369308 / 0.854227 0.366400 / 0.857063
- R 0.369374 / 0.854635 0.366588 / 0.857214
- Dual 0.369320 / 0.854208 0.366438 / 0.857024
- BPP 0.372403 / 0.851524 0.369935 / 0.853979
- BPF 0.372468 / 0.851558 0.369981 / 0.853978
- AllP 0.372323 / 0.851679 0.369767 / 0.854128
- AllF 0.372157 / 0.851854 0.369695 / 0.854145
- BeforeP 0.372012 / 0.851886 0.369777 / 0.854117
- BeforeF 0.372220 / 0.851687 0.369913 / 0.853856
- AfterP 0.372481 / 0.851687 0.369994 / 0.854089
- AfterF 0.372355 / 0.851709 0.369785 / 0.854167
- RP 0.372391 / 0.851483 0.369837 / 0.853955
- RF 0.372552 / 0.851575 0.370124 / 0.853878
- DualP 0.372296 / 0.851640 0.369854 / 0.854036
- DualF 0.372260 / 0.851753 0.369836 / 0.854061
- CountP 0.372313 / 0.851598 0.369875 / 0.854012
- CountF 0.372338 / 0.851656 0.369933 / 0.853985

#### XXX, 960 users, 5651 observations

- O 0.313656 / 0.763832 0.308864 / 0.773373
- H 0.313941 / 0.763079 0.309039 / 0.773056
- BP 0.314022 / 0.763793 0.309341 / 0.772862
- All 0.314078 / 0.763523 0.309255 / 0.772749
- Before 0.313620 / 0.763977 0.308897 / 0.773469
- After 0.313807 / 0.763970 0.308982 / 0.773287
- NoAfter 0.313866 / 0.763723 0.309253 / 0.772957
- Plain 0.314331 / 0.763397 0.309579 / 0.772685
- Count 0.313868 / 0.764016 0.309195 / 0.773063
- Mix 0.313996 / 0.763830 0.309305 / 0.772888
- Spread 0.314040 / 0.763769 0.309331 / 0.772882
- R 0.314059 / 0.763947 0.309295 / 0.773166
- Dual 0.313863 / 0.764001 0.309164 / 0.773088
- BPP 0.313755 / 0.763632 0.308870 / 0.773190
- BPF 0.314101 / 0.763432 0.309107 / 0.773002
- AllP 0.313823 / 0.763652 0.308805 / 0.773266
- AllF 0.314068 / 0.763489 0.308975 / 0.773122
- BeforeP 0.313712 / 0.763617 0.308923 / 0.773354
- BeforeF 0.313715 / 0.763721 0.308898 / 0.773361
- AfterP 0.313593 / 0.763948 0.308777 / 0.773306
- AfterF 0.313753 / 0.763892 0.308938 / 0.773240
- RP 0.313884 / 0.763900 0.309002 / 0.773423
- RF 0.314132 / 0.763821 0.309130 / 0.773444
- DualP 0.313748 / 0.763720 0.308885 / 0.773194
- DualF 0.313926 / 0.763765 0.308970 / 0.773220
- CountP 0.313751 / 0.763626 0.308898 / 0.773129
- CountF 0.313997 / 0.763600 0.309045 / 0.773115

#### XYX, 1920 users, 10867 observations

- O 0.324438 / 0.766550 0.322641 / 0.770051
- H 0.324490 / 0.765781 0.323022 / 0.769153
- BP 0.324647 / 0.766493 0.322721 / 0.770207
- All 0.324615 / 0.766373 0.322692 / 0.769999
- Before 0.324526 / 0.766566 0.322687 / 0.770254
- After 0.324378 / 0.766749 0.322663 / 0.770034
- NoAfter 0.324674 / 0.766372 0.322719 / 0.770208
- Plain 0.324700 / 0.766590 0.322640 / 0.770599
- Count 0.324534 / 0.766601 0.322646 / 0.770218
- Mix 0.324626 / 0.766505 0.322727 / 0.770168
- Spread 0.324592 / 0.766529 0.322689 / 0.770171
- R 0.324472 / 0.766777 0.322528 / 0.770485
- Dual 0.324483 / 0.766617 0.322641 / 0.770133
- BPP 0.324579 / 0.766230 0.322784 / 0.769849
- BPF 0.324561 / 0.766541 0.322698 / 0.770190
- AllP 0.324574 / 0.766373 0.322771 / 0.769843
- AllF 0.324519 / 0.766609 0.322653 / 0.770105
- BeforeP 0.324452 / 0.766465 0.322662 / 0.770045
- BeforeF 0.324439 / 0.766593 0.322638 / 0.770184
- AfterP 0.324403 / 0.766557 0.322664 / 0.769952
- AfterF 0.324433 / 0.766632 0.322693 / 0.769989
- RP 0.324437 / 0.766649 0.322638 / 0.770189
- RF 0.324415 / 0.766903 0.322512 / 0.770553
- DualP 0.324448 / 0.766460 0.322697 / 0.769929
- DualF 0.324437 / 0.766709 0.322622 / 0.770182
- CountP 0.324472 / 0.766401 0.322719 / 0.769920
- CountF 0.324461 / 0.766649 0.322640 / 0.770215

#### KXK, 960 users, 5651 observations

- O 0.345715 / 0.739333 0.323620 / 0.753125
- H 0.343393 / 0.739321 0.324979 / 0.752990
- BP 0.345570 / 0.738848 0.324471 / 0.752166
- All 0.345607 / 0.738646 0.324334 / 0.751987
- Before 0.344806 / 0.738431 0.323546 / 0.752480
- After 0.346109 / 0.738961 0.324058 / 0.752340
- NoAfter 0.345318 / 0.738629 0.324375 / 0.752145
- Plain 0.346211 / 0.738646 0.325336 / 0.751603
- Count 0.345560 / 0.738715 0.324447 / 0.752035
- Mix 0.345570 / 0.738763 0.324431 / 0.752103
- Spread 0.345639 / 0.738706 0.324429 / 0.752104
- R 0.346147 / 0.738281 0.325130 / 0.751354
- Dual 0.345634 / 0.738541 0.324372 / 0.751905
- BPP 0.345680 / 0.739182 0.323489 / 0.753084
- BPF 0.344903 / 0.738897 0.323512 / 0.752934
- AllP 0.346139 / 0.739300 0.323380 / 0.753106
- AllF 0.345183 / 0.738754 0.323597 / 0.752611
- BeforeP 0.345616 / 0.738973 0.323596 / 0.752900
- BeforeF 0.344412 / 0.738433 0.323188 / 0.752701
- AfterP 0.345864 / 0.739473 0.323730 / 0.753050
- AfterF 0.345579 / 0.739296 0.323556 / 0.752981
- RP 0.345858 / 0.739167 0.323700 / 0.752822
- RF 0.345400 / 0.738491 0.324114 / 0.751935
- DualP 0.345857 / 0.739267 0.323572 / 0.752988
- DualF 0.344904 / 0.738793 0.323448 / 0.752636
- CountP 0.345734 / 0.739204 0.323530 / 0.753019
- CountF 0.344828 / 0.738867 0.323487 / 0.752754

#### KXX, 960 users, 5651 observations

- O 0.313656 / 0.763832 0.308864 / 0.773373
- H 0.313677 / 0.763306 0.309634 / 0.772576
- BP 0.314029 / 0.763085 0.309624 / 0.772087
- All 0.313913 / 0.763203 0.309420 / 0.772074
- Before 0.313798 / 0.762954 0.309027 / 0.772709
- After 0.314003 / 0.763256 0.309209 / 0.772867
- NoAfter 0.313874 / 0.763098 0.309437 / 0.772179
- Plain 0.314345 / 0.762549 0.310022 / 0.771078
- Count 0.314026 / 0.763043 0.309567 / 0.772109
- Mix 0.314031 / 0.763126 0.309602 / 0.772218
- Spread 0.314019 / 0.763063 0.309553 / 0.772175
- R 0.314244 / 0.762649 0.309806 / 0.771497
- Dual 0.314027 / 0.763039 0.309503 / 0.772265
- BPP 0.314048 / 0.763354 0.309019 / 0.773127
- BPF 0.313608 / 0.763560 0.308874 / 0.772867
- AllP 0.313970 / 0.763617 0.308803 / 0.773350
- AllF 0.313600 / 0.763586 0.308833 / 0.772823
- BeforeP 0.313785 / 0.763375 0.308955 / 0.773144
- BeforeF 0.313719 / 0.762972 0.308914 / 0.772773
- AfterP 0.313782 / 0.763836 0.309008 / 0.773237
- AfterF 0.313520 / 0.763934 0.308706 / 0.773471
- RP 0.314022 / 0.763247 0.309004 / 0.772987
- RF 0.313739 / 0.763013 0.309051 / 0.771946
- DualP 0.313953 / 0.763524 0.308981 / 0.773155
- DualF 0.313565 / 0.763448 0.308794 / 0.772875
- CountP 0.314023 / 0.763383 0.309021 / 0.773108
- CountF 0.313584 / 0.763447 0.308852 / 0.772753

#### KYK, 1920 users, 10867 observations

- O 0.354820 / 0.748467 0.337884 / 0.755285
- H 0.352979 / 0.748335 0.339345 / 0.754899
- BP 0.354872 / 0.747613 0.338692 / 0.754637
- All 0.354835 / 0.747688 0.338648 / 0.754414
- Before 0.354009 / 0.747601 0.338043 / 0.754795
- After 0.355100 / 0.748229 0.338275 / 0.754798
- NoAfter 0.354726 / 0.747441 0.338745 / 0.754497
- Plain 0.355740 / 0.747070 0.339752 / 0.753860
- Count 0.354682 / 0.747779 0.338576 / 0.754708
- Mix 0.354892 / 0.747541 0.338674 / 0.754538
- Spread 0.354937 / 0.747540 0.338721 / 0.754501
- R 0.355458 / 0.747206 0.339488 / 0.753869
- Dual 0.354778 / 0.747627 0.338585 / 0.754483
- BPP 0.354813 / 0.748159 0.337947 / 0.754942
- BPF 0.354422 / 0.747543 0.338450 / 0.754300
- AllP 0.355226 / 0.748305 0.337933 / 0.754920
- AllF 0.354596 / 0.747648 0.338527 / 0.754121
- BeforeP 0.354704 / 0.748237 0.337905 / 0.755059
- BeforeF 0.353706 / 0.747557 0.337830 / 0.754630
- AfterP 0.354890 / 0.748694 0.337916 / 0.755291
- AfterF 0.354952 / 0.748146 0.338159 / 0.754782
- RP 0.355006 / 0.748128 0.338180 / 0.754752
- RF 0.354868 / 0.747290 0.339027 / 0.753660
- DualP 0.354944 / 0.748351 0.337971 / 0.754992
- DualF 0.354346 / 0.747589 0.338329 / 0.754262
- CountP 0.354780 / 0.748317 0.337917 / 0.755017
- CountF 0.354255 / 0.747671 0.338351 / 0.754348

#### KYX, 1920 users, 10867 observations

- O 0.324438 / 0.766550 0.322641 / 0.770051
- H 0.324613 / 0.765895 0.323343 / 0.769141
- BP 0.325045 / 0.765772 0.323371 / 0.769495
- All 0.324877 / 0.766117 0.323297 / 0.769474
- Before 0.324817 / 0.765858 0.323026 / 0.769734
- After 0.324665 / 0.766154 0.322930 / 0.769656
- NoAfter 0.325039 / 0.765807 0.323363 / 0.769477
- Plain 0.325494 / 0.765082 0.323884 / 0.768752
- Count 0.324931 / 0.765952 0.323274 / 0.769627
- Mix 0.325042 / 0.765753 0.323366 / 0.769464
- Spread 0.325053 / 0.765774 0.323382 / 0.769425
- R 0.325269 / 0.765432 0.323681 / 0.768990
- Dual 0.324944 / 0.765885 0.323287 / 0.769526
- BPP 0.324826 / 0.765852 0.322999 / 0.769551
- BPF 0.324956 / 0.765645 0.323448 / 0.768983
- AllP 0.324731 / 0.766214 0.322882 / 0.769704
- AllF 0.324888 / 0.765893 0.323436 / 0.768953
- BeforeP 0.324552 / 0.766209 0.322774 / 0.769811
- BeforeF 0.324792 / 0.765686 0.323060 / 0.769406
- AfterP 0.324425 / 0.766616 0.322684 / 0.770016
- AfterF 0.324575 / 0.766291 0.322833 / 0.769775
- RP 0.324774 / 0.765923 0.322968 / 0.769599
- RF 0.325019 / 0.765528 0.323561 / 0.768698
- DualP 0.324662 / 0.766224 0.322885 / 0.769749
- DualF 0.324810 / 0.765832 0.323279 / 0.769165
- CountP 0.324714 / 0.766072 0.322921 / 0.769688
- CountF 0.324838 / 0.765792 0.323337 / 0.769107

#### XKX, 139 users, 3058 observations

- O 0.432752 / 0.802628 0.408407 / 0.838786
- H 0.432501 / 0.806102 0.405304 / 0.838063
- BP 0.434754 / 0.802307 0.409345 / 0.838250
- All 0.433703 / 0.802364 0.408385 / 0.838923
- Before 0.433309 / 0.802971 0.409019 / 0.839020
- After 0.434621 / 0.801796 0.408375 / 0.838022
- NoAfter 0.433454 / 0.802991 0.409241 / 0.839041
- Plain 0.438591 / 0.800582 0.413551 / 0.836728
- Count 0.434946 / 0.802484 0.409674 / 0.838403
- Mix 0.435142 / 0.802082 0.409535 / 0.838116
- Spread 0.434273 / 0.802556 0.408920 / 0.838705
- R 0.438896 / 0.800339 0.413742 / 0.836919
- Dual 0.434831 / 0.802391 0.409419 / 0.838530
- BPP 0.433412 / 0.802365 0.408365 / 0.838518
- BPF 0.434548 / 0.802152 0.409521 / 0.838198
- AllP 0.432613 / 0.802602 0.407848 / 0.838652
- AllF 0.433464 / 0.802682 0.408713 / 0.838587
- BeforeP 0.433089 / 0.802477 0.408958 / 0.838592
- BeforeF 0.433611 / 0.802644 0.409556 / 0.838591
- AfterP 0.433510 / 0.802501 0.407512 / 0.838706
- AfterF 0.433765 / 0.802324 0.407876 / 0.838459
- RP 0.436113 / 0.801831 0.411365 / 0.838182
- RF 0.437932 / 0.801238 0.413238 / 0.837652
- DualP 0.433383 / 0.802569 0.408315 / 0.838628
- DualF 0.434415 / 0.802621 0.409567 / 0.838420
- CountP 0.433648 / 0.802438 0.408631 / 0.838520
- CountF 0.434742 / 0.802377 0.409883 / 0.838211

#### XKK, 139 users, 3058 observations

- O 0.372011 / 0.852008 0.369877 / 0.854223
- H 0.373580 / 0.851923 0.371000 / 0.853345
- BP 0.373867 / 0.850642 0.370641 / 0.853595
- All 0.372433 / 0.851686 0.369701 / 0.854365
- Before 0.372562 / 0.851600 0.370035 / 0.854154
- After 0.373487 / 0.850876 0.370377 / 0.853644
- NoAfter 0.372576 / 0.851569 0.370025 / 0.854231
- Plain 0.374980 / 0.849993 0.371834 / 0.852986
- Count 0.373643 / 0.850837 0.370591 / 0.853679
- Mix 0.374016 / 0.850476 0.370736 / 0.853497
- Spread 0.373261 / 0.851108 0.370204 / 0.853930
- R 0.374470 / 0.850361 0.371603 / 0.853161
- Dual 0.373339 / 0.851033 0.370349 / 0.853818
- BPP 0.372593 / 0.851685 0.370016 / 0.854171
- BPF 0.373050 / 0.851389 0.370363 / 0.853969
- AllP 0.372036 / 0.852014 0.369715 / 0.854271
- AllF 0.372102 / 0.851991 0.369800 / 0.854299
- BeforeP 0.372237 / 0.851894 0.370033 / 0.854175
- BeforeF 0.372364 / 0.851873 0.370182 / 0.854226
- AfterP 0.372508 / 0.851660 0.369783 / 0.854216
- AfterF 0.372707 / 0.851453 0.369960 / 0.853963
- RP 0.372907 / 0.851658 0.370531 / 0.854096
- RF 0.373379 / 0.851414 0.370958 / 0.853916
- DualP 0.372305 / 0.851869 0.369886 / 0.854220
- DualF 0.372646 / 0.851716 0.370188 / 0.854120
- CountP 0.372545 / 0.851758 0.370061 / 0.854149
- CountF 0.372958 / 0.851503 0.370399 / 0.853980

### Reproduction and cost

[Batch job](#archived-source), [window statistics](#archived-source) (`ad29_features.py`), [training](#archived-source) (`ad29.py`), [scoring](#archived-source) (`score_ad29.py`), [supplementary comparisons](#archived-source) (`audit_ad29.py`) and [checks](#archived-source) (`check_ad16_29.py`). Maximum per-event QA error 0, threshold below 1e−6. BP and both permutations matched AD27 per event in every setting. Window counts and accuracy matched within 1e−6.

Outer folds 2/3/4, K and X training labels [8453, 8999, 9620, 7640, 7454, 7812]. CPU FP32, FP64 window statistics, one thread per process, seeds 2041–2043, AdamW 0.002, batch 256, 8 epochs, clipping at 1 and equal head weights. Full run including Count audit comprised 54 inner fits and 576 incremental fits with 9600 and 152832 steps respectively. Incremental training took 17.718 process seconds at 2,166,368 cached labels/second counted per epoch. Window preparation took 6.221 process seconds. Including inner fitting, validation, loading, inference and output took 25.783 process seconds, excluding startup, upstream replay and aggregate scoring. Raw review throughput —. Timings exclude the initial screen’s additional 54 inner and 522 incremental fits. Reruns overwrote initial per-fold timing files.

Revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, git_dirty=true. [Source 1](../../artifacts/sources/experiment-sources/082272cd827f8b1a742b09f6c59a6d4a69499aa89f61705384a040d2360c1a12/source.zip), [Source 2](../../artifacts/sources/experiment-sources/2882d411cf589ad7b7dfc0cbaf934de2eb567e975f1fa539383c54c65aea20d5/source.zip), [Source 3](../../artifacts/sources/experiment-sources/2d595c287176844bd93964f04cf9b7579c1028c7d87a3e26532667ece74d6e8c/source.zip), [Source 4](../../artifacts/sources/experiment-sources/c06e4706875a098d3d175c0d55a197b13a54de63013415bdb14912ff701520ef/source.zip). [K2](../../artifacts/text-pilot/ad29/K2.json), [K3](../../artifacts/text-pilot/ad29/K3.json), [K4](../../artifacts/text-pilot/ad29/K4.json), [X2](../../artifacts/text-pilot/ad29/X2.json), [X3](../../artifacts/text-pilot/ad29/X3.json), [X4](../../artifacts/text-pilot/ad29/X4.json), [featuresK](../../artifacts/text-pilot/ad29/featuresK.json), [featuresX](../../artifacts/text-pilot/ad29/featuresX.json), [featuresY](../../artifacts/text-pilot/ad29/featuresY.json).

<a id="ad30"></a>

## AD30 · Minimal readout for six association features

[Raw evidence](../../artifacts/text-pilot/ad30/)

One coefficient shared across heads reached KARL Instant 0.366414 and three parameters reached 0.366201. Neither reliably beat AD17 QA or AD27 BP. Fixing the coefficient at 1 post hoc also reached 0.366616. No evidence requires transferring weights from another domain.

### Readout hypotheses

Reuse [AD27](dynamics.md#ad27) user cross-fitting and [AD29](dynamics.md#ad29) frozen behavioral model O. K uses warm KARL training and cold evaluation, X original XES and Y reused expansion users. Read only AD17 QA’s full-history initial and repeat rows, each containing covariance, β4 and β16 at unchanged scales. p is uncalibrated frozen RWKV Instant probability. Default increment is 4p(1−p) C tanh(z/C), C=0.5. Parameter counts cover only the added readout, excluding the 3554-parameter behavior network, calibration and frozen backbone.

- Mean multiplies the six-column mean by one coefficient. Stage weights two row means separately with 2 parameters. Channel weights three column means across rows separately with 3 parameters. All three apply identical corrections to both heads.
- Shared weights six columns directly. Gain adds parameter r, scaling z per head by exp(r) and exp(−r) respectively to share direction without duplicating overall scale. Cap additionally learns C=0.5 exp(c). Knee then replaces tanh(u) with [tanh(u−b)+tanh(u+b)]/2, b≥0, allowing a flatter weak-signal region. These use 6, 7, 8 and 9 parameters respectively. Free uses independent six-dimensional directions per head with 12 parameters.
- Controls include AD29 original AdamW All with 12 active parameters, AD27 full-window BP and extra behavioral correction H. All, BP and H are local references in transfer results. P permutes similarity within windows in training and evaluation, F only during evaluation, using three AD26 permutations. Pair source and target by outer fold number and keep local behavior throughout transfer. Without adaptation the association readout sees no target labels. The overall system still uses target data.
- Adaptation minimizes dual-head loss only on out-of-fold behavior predictions for target training users, applying one shared [0,2] multiplier before saturation without sign reversal. X and Y reuse the same X training multiplier. P adapts on permuted training inputs. F uses the real training multiplier. Mean’s effective coefficient is source coefficient times multiplier. Post hoc Fixed replaces the source coefficient with 1 without adaptation. Local multiplies 1 by a locally fitted multiplier. Neither requires source weights.

### Interpretation

KARL Mean Instant loss differences versus O, H, P and F were −0.003464, −0.004829, −0.003258 and −0.003181 respectively, all below zero after correction within this round’s control family. Channel had the lowest point estimate but differed from BP by only −0.000009, interval [−0.001459,+0.001441]. KARL mean coefficients over nine runs were about 1.587, 0.017 and 0.201 across channels. Different scales and correlations prevent reading coefficients directly as contributions. The Mean versus Free interval included zero. Equivalence was untested.

Gain showed no reliable improvement over Shared. Knee optimization started at both zero and nonzero thresholds. All 18 real-data fits across domains returned to zero. Tiny numerical differences between Knee and Cap warrant no mechanistic interpretation. Identical L2 penalties under different parameterizations imply different function priors, preventing attribution solely to structure.

Adaptation lowered XES → KARL Mean from 0.369471 to 0.368557. Of nine multipliers six reached 2 and three took 0. Source weight was negative in fold four. Fixed scored 0.366616 and Local 0.366342. Adapted transfer exceeded Local loss by 0.002216, post hoc interval [+0.000081,+0.004351]. Reverse adapted transfer losses differed from Local by less than 1e−9 on both X and Y. Neither beat local O. No evidence supports additional transferable patterns from the source.

### Full results

The first heading letter denotes association source and the second evaluation panel. Rows give Curve loss / AUC then Instant loss / AUC. Prefix a adds a target multiplier. Pool three folds before averaging three seeds. User-clustered Bonferroni correction covers within-family comparisons and both metrics per scenario and head separately for structure, controls, adaptation and historical references. Post hoc checks adjust four pairs times two heads per panel. Uncertainty excludes cross-round selection, refitting and permutation. See [primary results and permutations](../../artifacts/text-pilot/ad30/scores.json) and [source-free controls](../../artifacts/text-pilot/ad30/audit.json).

#### KK, 139 users, 3058 observations

- O 0.372011 / 0.852008 0.369877 / 0.854223
- H 0.372277 / 0.852310 0.371243 / 0.853547
- All 0.369480 / 0.854206 0.366496 / 0.857033
- BP 0.369120 / 0.854393 0.366210 / 0.857236
- Mean 0.369059 / 0.854733 0.366414 / 0.857146
- Stage 0.368979 / 0.854841 0.366357 / 0.857184
- Channel 0.368552 / 0.854982 0.366201 / 0.857311
- Shared 0.369647 / 0.854051 0.367296 / 0.856398
- Gain 0.369644 / 0.854044 0.367299 / 0.856401
- Cap 0.369430 / 0.854271 0.367039 / 0.856669
- Knee 0.369430 / 0.854271 0.367039 / 0.856669
- Free 0.369301 / 0.854375 0.367041 / 0.856659
- QA 0.368195 / 0.855803 0.366489 / 0.858118

#### XX, 960 users, 5651 observations

- O 0.313656 / 0.763832 0.308864 / 0.773373
- H 0.313941 / 0.763079 0.309039 / 0.773056
- All 0.314078 / 0.763523 0.309255 / 0.772749
- BP 0.314022 / 0.763793 0.309341 / 0.772862
- Mean 0.314100 / 0.763071 0.309294 / 0.772674
- Stage 0.314436 / 0.762511 0.309609 / 0.772242
- Channel 0.313956 / 0.764000 0.309190 / 0.773243
- Shared 0.313845 / 0.764201 0.309063 / 0.773569
- Gain 0.313846 / 0.764216 0.309063 / 0.773563
- Cap 0.313720 / 0.764407 0.308947 / 0.773751
- Knee 0.313720 / 0.764407 0.308947 / 0.773752
- Free 0.313895 / 0.764052 0.309085 / 0.773459
- QA 0.313418 / 0.764633 0.308964 / 0.773389

#### XY, 1920 users, 10867 observations

- O 0.324438 / 0.766550 0.322641 / 0.770051
- H 0.324490 / 0.765781 0.323022 / 0.769153
- All 0.324615 / 0.766373 0.322692 / 0.769999
- BP 0.324647 / 0.766493 0.322721 / 0.770207
- Mean 0.324649 / 0.766191 0.322833 / 0.769692
- Stage 0.324577 / 0.766334 0.322740 / 0.769920
- Channel 0.324877 / 0.766104 0.323065 / 0.769546
- Shared 0.324854 / 0.766203 0.323020 / 0.769771
- Gain 0.324856 / 0.766207 0.323018 / 0.769765
- Cap 0.324823 / 0.766319 0.322979 / 0.769883
- Knee 0.324823 / 0.766319 0.322979 / 0.769883
- Free 0.324788 / 0.766270 0.322887 / 0.769928

#### KX, 960 users, 5651 observations

- O 0.313656 / 0.763832 0.308864 / 0.773373
- H 0.313941 / 0.763079 0.309039 / 0.773056
- All 0.314078 / 0.763523 0.309255 / 0.772749
- BP 0.314022 / 0.763793 0.309341 / 0.772862
- Mean 0.314211 / 0.761996 0.309359 / 0.771927
- aMean 0.313850 / 0.763335 0.309047 / 0.772947
- Stage 0.314514 / 0.761462 0.309635 / 0.771533
- aStage 0.313915 / 0.763156 0.309104 / 0.772811
- Channel 0.314243 / 0.763178 0.309421 / 0.772374
- aChannel 0.314054 / 0.763253 0.309254 / 0.772748
- Shared 0.314885 / 0.762840 0.310013 / 0.771955
- aShared 0.314069 / 0.763286 0.309256 / 0.772756
- Gain 0.314883 / 0.762818 0.310014 / 0.771968
- aGain 0.314073 / 0.763281 0.309252 / 0.772769
- Cap 0.315243 / 0.762722 0.310404 / 0.771778
- aCap 0.314096 / 0.763300 0.309284 / 0.772755
- Knee 0.315243 / 0.762722 0.310404 / 0.771778
- aKnee 0.314096 / 0.763300 0.309284 / 0.772755
- Free 0.314805 / 0.762780 0.309874 / 0.772020
- aFree 0.314080 / 0.763223 0.309252 / 0.772742

#### KY, 1920 users, 10867 observations

- O 0.324438 / 0.766550 0.322641 / 0.770051
- H 0.324490 / 0.765781 0.323022 / 0.769153
- All 0.324615 / 0.766373 0.322692 / 0.769999
- BP 0.324647 / 0.766493 0.322721 / 0.770207
- Mean 0.325316 / 0.765331 0.323507 / 0.769162
- aMean 0.324552 / 0.766333 0.322749 / 0.769867
- Stage 0.325454 / 0.765246 0.323628 / 0.769152
- aStage 0.324574 / 0.766310 0.322765 / 0.769864
- Channel 0.325362 / 0.765771 0.323543 / 0.769338
- aChannel 0.324681 / 0.766307 0.322878 / 0.769807
- Shared 0.325595 / 0.765466 0.323718 / 0.768956
- aShared 0.324653 / 0.766353 0.322840 / 0.769874
- Gain 0.325589 / 0.765453 0.323723 / 0.768961
- aGain 0.324655 / 0.766350 0.322838 / 0.769877
- Cap 0.325760 / 0.765338 0.323933 / 0.768749
- aCap 0.324656 / 0.766367 0.322844 / 0.769884
- Knee 0.325760 / 0.765338 0.323933 / 0.768748
- aKnee 0.324656 / 0.766367 0.322844 / 0.769884
- Free 0.325515 / 0.765632 0.323637 / 0.769065
- aFree 0.324641 / 0.766373 0.322843 / 0.769873

#### XK, 139 users, 3058 observations

- O 0.372011 / 0.852008 0.369877 / 0.854223
- H 0.372277 / 0.852310 0.371243 / 0.853547
- All 0.369480 / 0.854206 0.366496 / 0.857033
- BP 0.369120 / 0.854393 0.366210 / 0.857236
- Mean 0.371638 / 0.852292 0.369471 / 0.854490
- aMean 0.370842 / 0.853002 0.368557 / 0.855237
- Stage 0.372155 / 0.851861 0.370057 / 0.853993
- aStage 0.371288 / 0.852677 0.369084 / 0.854795
- Channel 0.371263 / 0.852713 0.369129 / 0.855026
- aChannel 0.370771 / 0.853185 0.368620 / 0.855486
- Shared 0.372309 / 0.852186 0.370476 / 0.854302
- aShared 0.371671 / 0.852671 0.369749 / 0.854811
- Gain 0.372320 / 0.852189 0.370475 / 0.854293
- aGain 0.371687 / 0.852666 0.369738 / 0.854794
- Cap 0.372095 / 0.852385 0.370217 / 0.854516
- aCap 0.371734 / 0.852664 0.369813 / 0.854786
- Knee 0.372095 / 0.852385 0.370217 / 0.854516
- aKnee 0.371734 / 0.852665 0.369813 / 0.854787
- Free 0.372179 / 0.852183 0.370384 / 0.854279
- aFree 0.371528 / 0.852767 0.369644 / 0.854860

### Reproduction

[Batch job](#archived-source), [training](#archived-source) (`ad30.py`), [scoring](#archived-source) (`score_ad30.py`), [source-free audit](#archived-source) (`audit_ad30.py`) and [tests](#archived-source) (`check_ad30_38.py`). Outer folds 2/3/4, K and X training counts [8453, 8999, 9620, 7640, 7454, 7812]. Maximum per-event QA error 0.0, threshold below 1e−6. O matched AD17 behavior alone and All matched AD29 local predictions exactly per event.

CPU, one thread per process. Out-of-fold behavioral predictions and All reproduction used FP32, 2041–2043, batch 256, AdamW 0.002, 8 epochs and clipping at 1. Primary experiment comprised 54 inner fits and 18 All fits totaling 14376 steps. Readouts used full-batch FP64 L-BFGS-B, summed dual-head BCE divided by two plus half the sum of squares, direction bounds ±5, r bounds ±1, c bounds [−1.61,1.39] and b bounds [0,2]. Across 576 readout fits including permutations, dual Knee starts gave 648 optimizations, 10747 iterations and 7.552 process seconds at 635,308 cached targets/second, counting training labels once per readout. Another 576 multiplier fits ran. Loading, verification, behavior fitting, readout, adaptation and prediction totaled 18.897 process seconds. A separate audit rebuilt 54 inner models and fit 18 multipliers in 6.601 process seconds. Timing excludes startup, upstream caches and final scoring. Raw review throughput —.

Revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, git_dirty=true. [Source 1](../../artifacts/sources/experiment-sources/649a879cbd974d9f0c0ad6297d1bd465e561d5f5c1221bcc8c80456803b0f87e/source.zip), [Source 2](../../artifacts/sources/experiment-sources/8dce6247ec60ab813ffed5cee9dd3eff1ab5214c88d4f6292906e54635dc7c4e/source.zip), [Source 3](../../artifacts/sources/experiment-sources/ffdb3d7612e9114ba71db08f6f4863ae7559d4c0d337db7f31dac42f937ecb21/source.zip). [fold2](../../artifacts/text-pilot/ad30/fold2.json), [fold3](../../artifacts/text-pilot/ad30/fold3.json), [fold4](../../artifacts/text-pilot/ad30/fold4.json), [audit2](../../artifacts/text-pilot/ad30/audit2.json), [audit3](../../artifacts/text-pilot/ad30/audit3.json), [audit4](../../artifacts/text-pilot/ad30/audit4.json).
