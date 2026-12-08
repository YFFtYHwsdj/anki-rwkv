# AD31–49 · Parameter-free priors and first encounters

<a id="archived-source"></a>

**Historical sources** · Run the scripts, commands and batch jobs on this page in a separate copy of the [complete archive](../../artifacts/sources/experiment-sources/9e90cd4efd0125d388fed2a46c811e5a6708832bd1708ef0ea2d08eceef35a03/source.zip) with the original `scripts/text/` layout. Each section and [experiment-sources](../../artifacts/sources/experiment-sources/) identify the original revision. See the [specification](SEMANTIC_ARCHITECTURE_SPEC.md) for current commands.

These studies progress from fixed readouts and backbone fine-tuning to first-encounter supervision and gradient budgets. AD49 reuses the bucket 1 repeat panel evaluated in AD39.

## Contents

- [AD31 · Parameter-free associative priors and retraining from random initialization](#ad31)
- [AD32 · Full fine-tuning of released weights with a fixed associative prior](#ad32)
- [AD33 · Associative evidence at query time and after the response](#ad33)
- [AD34 · Bidirectional transfer after fine-tuning the released model](#ad34)
- [AD35–36 · Front-end compression and online personal calibration](#ad35)
- [AD37 · Online personal bias with shrinkage](#ad37)
- [AD38 · Final evaluation of two-parameter online calibration](#ad38)
- [AD39 · KARL bucket 1 and masking target-family history](#ad39)
- [AD40 · Naturally occurring first responses in KARL](#ad40)
- [AD41 · A dedicated head for first encounters](#ad41)
- [AD42 · Permuting semantic matches for first encounters](#ad42)
- [AD43 · Lexical features and Qwen at first encounter](#ad43)
- [AD44 · First-encounter priors, backbone supervision, carryover to first review and association range](#ad44)
- [AD45 · Controlling first-encounter gradients in a single-bias model](#ad45)
- [AD46 · Shared gradient budget for first encounters](#ad46)
- [AD47 · Decreasing the shared gradient budget](#ad47)
- [AD48 · Increasing the shared gradient budget](#ad48)
- [AD49 · Frozen evaluation of AD48 C on KARL bucket 1](#ad49)

## Experiment log

These records retain each round’s original sample, criteria, timing scope and statistical conventions.

<a id="ad31"></a>

## AD31 · Parameter-free associative priors and retraining from random initialization

[Original evidence](../../artifacts/text-pilot/ad31/)

Keep the AD17 QA feature contract. Only the associative correction is parameter-free. The frozen behavior network, Qwen and the historical retrievability model remain necessary.

### Fixed readout

Reuse the local behavior model and six full-history features from [AD30](dynamics.md#ad30). Main averages the first and repeat covariance channels, Focus averages the four focus channels and All averages all six. With mean e and frozen release Instant p, add the same correction to both behavior logits. Lin, Tanh and Soft multiply 4p(1−p) by e, 0.5 tanh(2e) and e/(1+|e|), respectively. Lin retains internal asinh and within-window centering. Fix structure and scale before evaluation without refitting the readout or individual users. The three seeds come from the behavior baseline.

On KARL, AllLin lowered Instant loss versus O by 0.003651 with adjusted user-clustered interval [−0.007149,−0.000153] and versus its own permutation by 0.003353 [−0.006591,−0.000115]. AUC rose by 0.003038 with an interval including zero. MainLin exceeded AllLin loss by 0.000847 [−0.001312,+0.003006]. AllLin was below AllTanh by 0.000390 [−0.000941,+0.000161]. Neither dropping focus channels nor removing extra saturation is established as superior.

On the original XES panel, MainSoft had the lowest estimate at 0.308834, just 0.000030 below O and 0.000255 above O on the expanded panel. No reliable cross-panel gain emerged. K denotes KARL warm-family training and cold-family evaluation, X original XES and Y reused expansion users. K and X use local behavior models. Y uses X's model. Sharing a formula does not transfer the entire network.

#### Both heads

Rows give Curve loss / AUC then Instant loss / AUC. O is AD27 behavior and QA the AD17 joint readout. Pool folds 2, 3, 4 before averaging metrics over seeds 2041–2043. Each control reuses three AD26 within-window similarity permutations. Apply Bonferroni correction across listed contrasts and both metrics per panel and head. User-clustered influence-function intervals exclude training variation and prior development selection. [All results and permutations](../../artifacts/text-pilot/ad31/fixed.json).

#### K, 139 users, 3058 events

- O 0.372011 / 0.852008 0.369877 / 0.854223
- QA 0.368195 / 0.855803 0.366489 / 0.858118
- MainLin 0.369151 / 0.854500 0.367074 / 0.856767
- MainTanh 0.369388 / 0.854304 0.367318 / 0.856531
- MainSoft 0.369605 / 0.854125 0.367526 / 0.856367
- FocusLin 0.369333 / 0.854965 0.366506 / 0.857320
- FocusTanh 0.369764 / 0.854414 0.367031 / 0.856777
- FocusSoft 0.369870 / 0.854180 0.367208 / 0.856499
- AllLin 0.368805 / 0.854946 0.366226 / 0.857260
- AllTanh 0.369144 / 0.854610 0.366616 / 0.856920
- AllSoft 0.369398 / 0.854358 0.366919 / 0.856657

#### X, 960 users, 5651 events

- O 0.313656 / 0.763832 0.308864 / 0.773373
- QA 0.313418 / 0.764633 0.308964 / 0.773389
- MainLin 0.314017 / 0.764277 0.309254 / 0.773437
- MainTanh 0.313625 / 0.764351 0.308849 / 0.773583
- MainSoft 0.313610 / 0.764352 0.308834 / 0.773627
- FocusLin 0.314676 / 0.760831 0.309809 / 0.771084
- FocusTanh 0.314378 / 0.761395 0.309509 / 0.771554
- FocusSoft 0.314170 / 0.761828 0.309314 / 0.771914
- AllLin 0.314237 / 0.762168 0.309404 / 0.772023
- AllTanh 0.314030 / 0.762412 0.309193 / 0.772244
- AllSoft 0.313910 / 0.762691 0.309082 / 0.772488

#### Y, 1920 users, 10867 events

- O 0.324438 / 0.766550 0.322641 / 0.770051
- MainLin 0.325133 / 0.766216 0.323328 / 0.769649
- MainTanh 0.324775 / 0.766489 0.322975 / 0.769999
- MainSoft 0.324697 / 0.766580 0.322896 / 0.770073
- FocusLin 0.325984 / 0.764271 0.324190 / 0.768200
- FocusTanh 0.325444 / 0.765070 0.323640 / 0.768996
- FocusSoft 0.325235 / 0.765368 0.323437 / 0.769226
- AllLin 0.325481 / 0.765107 0.323683 / 0.768867
- AllTanh 0.325113 / 0.765617 0.323312 / 0.769405
- AllSoft 0.324982 / 0.765810 0.323183 / 0.769567

#### Post hoc comparison with earlier readouts

In the [paired check](../../artifacts/text-pilot/ad31/audit.json), KARL AllLin Instant loss differences versus QA, AD27 BP and AD30 Channel were −0.000263, +0.000017, +0.000026. Intervals adjusted per head across three comparisons and two metrics all included zero. QA retained higher Instant AUC. No equivalence test was performed.

### Full retraining

Use archived arm A from [KARL-NG01](datasets.md#karl-ng01) as the randomly initialized nonassociative control. Match behavior inputs, empty semantic slots, initial parameter hash, sample order and update count. Base replays the archive. Post adds AllTanh at inference. Joint uses AllTanh during training from scratch and inference. Off disables it at inference on Joint. BaseP and OffP use three permuted priors at inference only. The training plan preceded fixed-readout scoring and retained AllTanh after AllLin ranked first.

Adam optimizes the entire backbone. Frozen release R and p plus cached Qwen similarity supply a fixed logit offset for Curve and Instant BCE without gradients to the generator. Leave auxiliary Query-Curve unchanged. The three weights are 0.25, 0.5, 0.25. Apply only at originally scored events. Never recompute E from new hidden states. This still requires an upstream frozen model, so independent learning from scratch remains untested.

- Base 0.531865 / 0.549196 0.519356 / 0.538920
- Post 0.533374 / 0.537147 0.523663 / 0.511625
- Joint 0.542373 / 0.548970 0.521438 / 0.510754
- Off 0.543682 / 0.556201 0.518051 / 0.537908
- BaseP 0.539079 / 0.516022 0.528881 / 0.473026
- OffP 0.548002 / 0.530992 0.526532 / 0.473919

Joint minus Base Instant loss was +0.002083 [−0.004929,+0.009094], Curve +0.010508 [−0.003201,+0.024218]. The real prior beat inference permutation but failed to beat no prior. One seed and three epochs trailed the release substantially. Longer training and release fine-tuning remain open. The fixed readouts above used different conditions. [Retraining metrics](../../artifacts/text-pilot/ad31/scratch.json) correct for seven contrasts and two metrics per head.

### Reproduction and cost

[Batch script](#archived-source), [fixed readout](#archived-source) (`ad31.py`), [backbone training](#archived-source) (`ad31_retrain.py`), [scoring](#archived-source) (`score_ad31.py`), [direct comparison](#archived-source) (`audit_ad31.py`), [checks](#archived-source) (`check_ad30_38.py`). Fixed CPU FP64 readout including checks and scoring took 1.887 s without training. Maximum QA error 0.0 passed the strict 1e−6 threshold. AllTanh matched AD30 Fixed to 1e−12.

Retrain only on KARL using CPU FP32, three single-threaded processes, seed 2041, outer folds 2/3/4, batches of 4 users, truncation 64, Adam 0.001, clipping 1 and three epochs. Per-fold presentations per epoch [22941, 24115, 26570], scored labels [8453, 8999, 9620], total updates [123, 123, 135]. Joint used 220878 presentations in 556.369 training process seconds at 397.0 raw reviews/s. Historical Base used 725.339 training process seconds at 304.5/s in a separate run, precluding speed comparisons. Joint preparation, training, saving and both replays totaled 614.190 process seconds excluding startup, upstream caching and cross-fold statistics. Maximum Base replay error 0.0. Verified user order, labels, intervals and both logit corrections against cache.

Revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, git_dirty=true. [Source 1](../../artifacts/sources/experiment-sources/b3d4e9eb0ca788ac60e74489fd8e35246d7de37c40407f6fe9299d98ce244f4f/source.zip), [Source 2](../../artifacts/sources/experiment-sources/c2c31a0667c5c124cbdb69c0986b74b4fcc7087d1b7686f8ac2a8885df1391be/source.zip), [Source 3](../../artifacts/sources/experiment-sources/d7383c4a1073f1137e737e542d39631b9cdf6b4961683f6ad96c17e7edc4c2d9/source.zip).

- [Fold 2](../../artifacts/text-pilot/ad31/scratch2.json) · [Archived control](../../artifacts/text-pilot/karl-ng01/2041_2_A.json) · [Archived source](../../artifacts/sources/experiment-sources/c89fcfdd1ebf5b0c760e4780c422e399c9f726e328f88bec6626b411d926c0ae/source.zip), ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, dirty=True.
- [Fold 3](../../artifacts/text-pilot/ad31/scratch3.json) · [Archived control](../../artifacts/text-pilot/karl-ng01/2041_3_A.json) · [Archived source](../../artifacts/sources/experiment-sources/c89fcfdd1ebf5b0c760e4780c422e399c9f726e328f88bec6626b411d926c0ae/source.zip), ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, dirty=True.
- [Fold 4](../../artifacts/text-pilot/ad31/scratch4.json) · [Archived control](../../artifacts/text-pilot/karl-ng01/2041_4_A.json) · [Archived source](../../artifacts/sources/experiment-sources/c89fcfdd1ebf5b0c760e4780c422e399c9f726e328f88bec6626b411d926c0ae/source.zip), ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, dirty=True.

<a id="ad32"></a>

## AD32 · Full fine-tuning of released weights with a fixed associative prior

[Original evidence](../../artifacts/text-pilot/ad32/)

2026-12-07. KARL uses [AD31](unified.md#ad31) AllLin with raw backbone probabilities and no AD27 behavior network or local calibration. AD31's 0.366226 is not a matched control.

### Main results

Joint beat Tune on both heads in all folds. Instant loss difference −0.003343 with adjusted interval [−0.006278, −0.000409]. Joint beat inference permutation JointP by 0.003692 [−0.006766, −0.000619]. The fixed correction remains useful after full fine-tuning. Joint also lowered Instant versus TunePost in every fold, pooled difference −0.000917 [−0.002073, +0.000240]. Curve difference −0.000079 also included zero. Training with the prior has no confirmed advantage over inference alone. Off did not reliably beat Tune, so improved long-term updates remain unproven. Keep AD17 QA.

### Paired design

Match users, order, scored positions and release weights. Base uses original outputs. Post adds the correction at inference. Tune fine-tunes all weights without correction. Joint uses it throughout. TunePost adds it to Tune at inference and Off removes it from Joint. Joint minus TunePost isolates the training contribution. P denotes three [AD26](dynamics.md#ad26) within-window semantic permutations at evaluation only, without retraining.

Add 4p(1−p) × mean(six full-history E channels). Both current Instant p and historical R come from frozen release trajectories. Preserve AD17 QA Qwen features, family exclusions, time boundaries, response centering and scales. Add the cached offset to Curve and Instant logits only at scored positions. Leave auxiliary Query-Curve unchanged. No generator gradients or direct state writes occur. The backbone adapts through loss gradients without recomputing gates.

Use [KARL-NG01](datasets.md#karl-ng01) A inputs with 12 behavioral statistics and 30 zeros. Initialize both additional input projection and Query-Curve adapter at zero so they initially leave release predictions unchanged. Use TXT32 learning rates and Adam on all parameters. Inactive columns receive no gradients. Normalize three BCE terms weighted 0.25, 0.5, 0.25 by batch scored count. Truncate every 64 steps and update once per batch.

Instant binary LogLoss is primary. Report Curve separately. Pool three folds by event and use paired user-clustered influence-function intervals. Per head, apply 95% simultaneous Bonferroni correction over 12 contrasts and two metrics. Intervals exclude training variation, cross-round selection and development-user reuse. A single seed cannot justify scheduling or deployment.

### Held-out predictions

139 users, 3058 events. Rows give Curve loss / AUC then Instant loss / AUC. See [paired statistics and fold losses](../../artifacts/text-pilot/ad32/scores.json).

- Base 0.388563 / 0.843908 0.376751 / 0.850815
- Post 0.383808 / 0.847934 0.371800 / 0.854409
- Tune 0.382613 / 0.843808 0.369899 / 0.853527
- Joint 0.378941 / 0.847758 0.366555 / 0.857100
- TunePost 0.379020 / 0.847705 0.367472 / 0.857000
- Off 0.382730 / 0.843859 0.369728 / 0.853653
- PostP 0.387713 / 0.843475 0.375449 / 0.850892
- JointP 0.382848 / 0.843557 0.370248 / 0.853714
- TunePostP 0.382938 / 0.843474 0.371230 / 0.853572

### Reproduction and training cost

[Batch script](#archived-source), [fine-tuning](#archived-source) (`ad32.py`), [scoring](#archived-source) (`score_ad32.py`), [checks](#archived-source) (`check_ad30_38.py`). CPU FP32, up to six single-threaded processes. Outer folds 2/3/4, KARL warm training and cold-family holdout, seed 2041, 4 users per batch, three epochs. Backbone rate 0.00003, both new projections 0.002, clipping 1, 334263 parameters. Each arm used [22941, 24115, 26570] raw presentations and [8453, 8999, 9620] scored labels per epoch with [123, 123, 135] updates over three epochs. Maximum per-event errors for AD17 QA (0.0) and both release heads versus cache (6.56e-07) passed 1e−6. All six initial hashes matched. Sum process time across jobs. Training excludes startup, cache reads, saving and held-out evaluation. A also replays the release.

- Tune used 220878 raw reviews in 667.060 training process seconds at 331.1/s, 732.894 process seconds including preparation, saving and evaluation.
- Joint used 220878 raw reviews in 665.352 training process seconds at 332.0/s, 700.921 process seconds including preparation, saving and evaluation.

Revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, git_dirty=true. [Source 1](../../artifacts/sources/experiment-sources/333ef29b05634b2ba32b20263608f8cafbcec88cc7c56a1614033523ec4f2039/source.zip), [Source 2](../../artifacts/sources/experiment-sources/47c7003b64e27b0c0d151f02e0d46e1bb91dc1c90ea727203af1f830c248cc23/source.zip). [A2](../../artifacts/text-pilot/ad32/A2.json), [A3](../../artifacts/text-pilot/ad32/A3.json), [A4](../../artifacts/text-pilot/ad32/A4.json), [J2](../../artifacts/text-pilot/ad32/J2.json), [J3](../../artifacts/text-pilot/ad32/J3.json), [J4](../../artifacts/text-pilot/ad32/J4.json).

<a id="ad33"></a>

## AD33 · Associative evidence at query time and after the response

[Original evidence](../../artifacts/text-pilot/ad33/)

2026-12-07. Reuse [AD32](unified.md#ad32) KARL folds, 139 held-out users and 3058 scored events. Compare raw backbone predictions without behavior MLP or target calibration on the same development panel. No XES transfer or independent blind test.

### Three-seed output replication

Fix release initialization and user splits, varying only batch order. Reuse 2041 from AD32 and retrain 2042, 2043. Tune omits the prior, TunePost adds it at inference, Joint uses it throughout and Off disables it at Joint inference. Report mean run LogLoss and AUC in Curve / Instant order without ensembling probabilities.

- Tune loss 0.382607 / 0.369890, AUC 0.843585 / 0.853570.
- TunePost loss 0.379060 / 0.367534, AUC 0.847479 / 0.857033.
- Joint loss 0.378949 / 0.366526, AUC 0.847564 / 0.857125.
- Off loss 0.382697 / 0.369630, AUC 0.843644 / 0.853699.

Joint minus Tune losses were −0.003658 [−0.006689, −0.000627], −0.003364 [−0.006040, −0.000688]. Against TunePost, Instant fell by 0.000917, 0.001025, 0.001080 across seeds and improved in 9/9 fold-seed combinations, mean difference −0.001008 [−0.002056, +0.000041]. Curve improved in 7/9, mean −0.000111 [−0.000615, +0.000394]. Both AUC intervals included zero. Output correction helps. The extra training advantage was stable across batch orders but uncertain across users. Reusing users across seeds precludes treating nine runs as independent.

### Response writes

Compare against AD32 Tune and Joint (Output) for seed 2041 event by event. Use 4p(1−p) × mean(six full-history E channels) with frozen release p and R, AD17 QA Qwen similarity, covariance centering, factor 64 and asinh. Output adjusts Curve and Instant logits. State multiplies the same scalar by a trainable 64-dimensional vector and adds it to the response branch before first-layer card mixing. Both combines the paths. Reusing zero-initialized projection column 13 activates 64 unused weights without changing parameter count. Only later queries can see writes through card and shared user states.

Inject only at scored training and evaluation positions. Prefixes and unscored reviews update normal state. The first scored query has no prior associative write, limiting this test to sparse writes. StateZero and BothZero disable writes at fixed weights. StateP and BothP replace only writes with three [AD26](dynamics.md#ad26) within-window permutations, retaining current output paths and averaging metrics. StatePost adds output correction to State at inference. None of these switches requires retraining.

Estimate paired 95% user-clustered intervals separately for each study. Apply Bonferroni correction per metric over 5 or 10 comparisons across both heads. Conditional intervals exclude cross-dataset and repeated selection uncertainty.

### Write results

Curve / Instant over three folds with the same seed.

- Tune loss 0.382613 / 0.369899, AUC 0.843808 / 0.853527.
- Output loss 0.378941 / 0.366555, AUC 0.847758 / 0.857100.
- State loss 0.382596 / 0.369887, AUC 0.843829 / 0.853538.
- Both loss 0.378938 / 0.366549, AUC 0.847763 / 0.857106.

State minus Tune Instant −0.000012 [−0.000034, +0.000009]. Both minus Output Instant −0.000006 [−0.000024, +0.000012], Curve −0.000003 [−0.000021, +0.000015]. Neither head showed a reliable extra benefit. Disabling writes in Both changed 2741 Instant predictions with mean absolute change only 0.0000477. Real writes versus disabled and permuted writes gave Instant loss differences −0.0000046 and −0.0000066. Both adjusted intervals included zero. State likewise failed both controls.

Retain output correction and omit sparse writes. This scalar injection test cannot exclude long-term consolidation. Replicate the training advantage on independent users first. Future tests should include unscored historical writes and stratify by prior same-card writes to separate card and shared-state effects.

### Reproduction and checks

From the repository root run the [replication batch](#archived-source) then [write batch](#archived-source) with bash and the AD32 archive. [Replication training](#archived-source) (`ad33_repeat.py`), [scoring](#archived-source) (`score_ad33_repeat.py`), [write training](#archived-source) (`ad33_state.py`), [permutation replay](#archived-source) (`ad33_permute.py`), [write scoring](#archived-source) (`score_ad33_state.py`), [causality tests](#archived-source) (`check_ad30_38.py`). [Replication](../../artifacts/text-pilot/ad33/repeat.json) and [write details](../../artifacts/text-pilot/ad33/state.json) include fold results and intervals.

All 18 new runs had maximum KARL AD17 QA prediction error 0, below 1e−6. Check initial hashes, updates, users, labels, associative scalars and each user's first prediction. Single-event perturbations, gradient directions and replay across 64-step blocks test the causal boundary for current answers and writes.

CPU FP32, up to 12 single-threaded replication processes and 6 write processes. Batches of 4 users, three Adam epochs, backbone rate 0.00003, new projections 0.002, clipping 1. Folds 2/3/4 had 8453, 8999, 9620 training labels per epoch and 123, 123, 135 updates overall. Sum new training process times and count raw presentations. Different concurrency precludes architecture speed comparisons.

- Tune, 441756 presentations, 3404.633 training seconds at 129.8/s, 3524.068 s including preparation and evaluation.

- Joint, 441756 presentations, 3403.658 training seconds at 129.8/s, 3526.916 s including preparation and evaluation.

- State, 220878 presentations, 720.384 training seconds at 306.6/s, 793.149 s including preparation and evaluation.

- Both, 220878 presentations, 714.018 training seconds at 309.3/s, 786.213 s including preparation and evaluation.

Revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, git_dirty=true. [Source 1](../../artifacts/sources/experiment-sources/095f29be3a728e6d8e318e218e79a9a1da2267387705ea481c3f6bd1f51ce323/source.zip), [Source 2](../../artifacts/sources/experiment-sources/19392515ebb18f5c92365a69a46baeef965ae05758e4acb738fbce079126b204/source.zip)

<a id="ad34"></a>

## AD34 · Bidirectional transfer after fine-tuning the released model

[Original evidence](../../artifacts/text-pilot/ad34/)

Reuse [AD33](unified.md#ad33) seed 2041. K denotes KARL cold families, X original XES. For N exclude 320 AD13 and 640 AD18 users from each XES training fold 2, 3, 4, then sample 128 per fold with seed 34000 plus fold index, totaling 384 users and 2152 events. N is independent of these two studies and current training but may overlap earlier XES development. Official tests and reserved KARL buckets remain sealed. K reuses development users.

Base is frozen release, Post adds inference correction. K prefixes denote KARL fine-tuning. Unprefixed Tune, TunePost, Off and Joint use XES. Tune omits the prior, TunePost adds it at inference, Joint uses it throughout and Off disables it at inference. All use release probability gates and frozen R without target fitting. Recompute frozen states and six Qwen channels on N using strictly earlier other-family history. K and X reuse aligned AD17 caches. Apply only at scored positions without state writes.

KARL uses the [AD32 archive](unified.md#ad32). For XES sample without replacement from the other four folds using 34100 plus fold index to match 164, 164, 178 training users. Match initialization, learning rates, three full Adam epochs, truncation 64 and batches of 4 users. Per epoch XES had 52425, 50988, 54797 raw presentations and 947, 957, 1107 scored labels versus KARL 8453, 8999, 9620. Sparse XES supervision confounds label volume and domain. Full XES training and multiseed transfer remain untested.

XES uses KARL's 12 count and accuracy features and 30 zeros. Score only the first eligible repeat per timestamp before updating. XES control and Joint each used 474630 presentations in 1792.436 and 1800.482 training process seconds at 264.8 and 263.6/s. CPU FP32 with up to six single-threaded processes. Correct user-clustered intervals per panel and metric across both heads and 13 contrasts. Single-seed intervals exclude training randomness.

### Conclusion

The KARL backbone reduced release Instant loss on X and N by 0.018365 [0.011826, 0.024905] and 0.014006 [0.004949, 0.023062]. Joint exceeded same-source Tune by 0.001369 and 0.001871 with intervals including zero. Local XES tuning showed the same order. XES Joint on K beat Tune by 0.003194 [0.000096, 0.006292] and release plus prior by only 0.000425 [−0.003591, 0.004441]. Local Joint significantly beat transferred Joint on all three panels. Prior gains varied more with evaluation domain. Match training label counts next.


#### K, 139 users, 3058 events

Columns show Curve loss / AUC, then Instant loss / AUC.

- Base 0.388563 / 0.843908 0.376751 / 0.850815
- Post 0.383808 / 0.847934 0.371800 / 0.854409
- Tune 0.387672 / 0.840839 0.374569 / 0.849504
- TunePost 0.384257 / 0.844980 0.371531 / 0.853192
- Off 0.387862 / 0.840844 0.374657 / 0.849516
- Joint 0.384332 / 0.844954 0.371375 / 0.853243
- KTune 0.382613 / 0.843808 0.369899 / 0.853527
- KTunePost 0.379020 / 0.847705 0.367472 / 0.857000
- KOff 0.382730 / 0.843859 0.369728 / 0.853653
- KJoint 0.378941 / 0.847758 0.366555 / 0.857100

#### X, 960 users, 5651 events

Columns show Curve loss / AUC, then Instant loss / AUC.

- Base 0.336032 / 0.740481 0.333620 / 0.753706
- Post 0.334846 / 0.737702 0.331946 / 0.751977
- Tune 0.317235 / 0.751474 0.310347 / 0.767537
- TunePost 0.317655 / 0.749476 0.310700 / 0.766178
- Off 0.317559 / 0.751332 0.310944 / 0.767488
- Joint 0.317898 / 0.749339 0.311122 / 0.766102
- KTune 0.323839 / 0.743894 0.315254 / 0.759177
- KTunePost 0.323973 / 0.741676 0.315683 / 0.757568
- KJoint 0.324732 / 0.741457 0.316623 / 0.757712
- KOff 0.324748 / 0.743606 0.316532 / 0.759330

#### N, 384 users, 2152 events

Columns show Curve loss / AUC, then Instant loss / AUC.

- Base 0.343959 / 0.742071 0.342041 / 0.746169
- Post 0.343723 / 0.735779 0.341081 / 0.741995
- Tune 0.328265 / 0.751216 0.322976 / 0.761783
- TunePost 0.329889 / 0.746710 0.324458 / 0.758864
- Off 0.328431 / 0.751154 0.323203 / 0.761889
- Joint 0.329959 / 0.746573 0.324479 / 0.758852
- KTune 0.334846 / 0.743482 0.328036 / 0.752658
- KTunePost 0.336142 / 0.738331 0.329545 / 0.749081
- KJoint 0.336541 / 0.738420 0.329907 / 0.749276
- KOff 0.335424 / 0.743590 0.328795 / 0.752839

### Reproduction

[Batch script](#archived-source), [data and training](#archived-source) (`ad34.py`), [replay scoring](#archived-source) (`score_ad34.py`), [folds and intervals](../../artifacts/text-pilot/ad34/results.json). Revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, git_dirty=true. [Source 1](../../artifacts/sources/experiment-sources/1a18e9531d91406a6aff372199fc1705091d370404b9aa8b13bb94323dfbf280/source.zip), [Source 2](../../artifacts/sources/experiment-sources/6fd9fdefa5a25b7d85c785be559e671ad5f541d27e899b87ba56059b34762c70/source.zip), [Source 3](../../artifacts/sources/experiment-sources/8a859f0e055c7669b8db1e382fe1ce5da8467298da4ae0786c03f19e6b29c91f/source.zip), [Source 4](../../artifacts/sources/experiment-sources/a90bf0686132c96da4f1b04c138c824201e5f5bd46d316d758714282a3fb21b0/source.zip)

<a id="ad35"></a>
<a id="ad36"></a>

## AD35–36 · Front-end compression and online personal calibration

[Original evidence](../../artifacts/text-pilot/ad35/)

KARL 139 users and 3058 events, original XES 960 users and 5651 events, outer folds 2, 3, 4. Pool folds before computing metrics and average behavior MLP metrics across 2041–2043. Frozen and online methods are deterministic. Use identical targets and user-clustered 95% intervals with Bonferroni correction across heads and pairs per panel, experiment and metric. Exclude development selection and retraining uncertainty.

### AD35 front-end compression

Recover x = 64 cov by double-precision sinh from cached [AD31](unified.md#ad31) FP32 main channels. Replace only full-history first and repeat channels. Preserve all four focus channels elementwise, original gate, live R, behavior predictions and equally weighted six-channel mean. Use C of 1 and 2. Maximum A versus archived AllLin error was within 2.23×10⁻¹⁶. AD17 QA maximum error was 0 in both domains. Original unquantized covariance was not recomputed.

Linear minus A Instant loss was −0.000021 [−0.000059, +0.000018] on KARL and +0.000136 [−0.000092, +0.000364] on XES. XES Soft1 ranked lowest at −0.000139 [−0.000392, +0.000114] versus A. Neither domain showed a reliable Instant advantage for asinh or its alternatives. Keep the locked baseline.

Define tails by the larger absolute x across both main channels per event. KARL median, P95, P99 and maximum were 0.170, 0.529, 0.812, 1.378 with 14 and 0 above 1 and 2. XES had 0.105, 0.589, 1.451, 4.943 with 109 and 32 above 1 and 2. In the top 1%, KARL had 5 errors in 31 events with A, Linear and Soft1 Instant losses 0.335826, 0.335309, 0.338370. XES had 11 errors in 57 with losses 0.541603, 0.554887, 0.527852. These descriptive tails are too small to select a transform.

### AD35 online alternatives

Raw is release. Cal fits intercept and slope on source training folds, two parameters per head. MLP is the archived 3554-parameter behavior readout from [AD27](#archived-source) (`ad27.py`) with source calibration. Local trains in domain and Cross in the opposite domain. E adds AD31 with frozen release Instant gating. Otherwise semantics are off. Raw, H, D, M and Mix use no source parameters and share results across domains. Online methods consume revealed target history without offline target fitting.

Start each user and head at zero and read before writing at actual scoring times. H, D, M decay over 1 hour, 1 day and 30 days before adding the previous release error with fixed step 0.05. Mix averages all three. Fit optimizes one shared step in [0,1] on source folds by mean dual-head loss. KARL folds gave 0.0775, 0.0849, 0.0817, XES 0.4791, 0.4529, 0.4917. Transferring large XES steps to KARL yielded CrossFitE 0.393205. Target users never enter step fitting.

Adding E to KARL Mix improved Instant by 0.004661 with adjusted interval [0.001136, 0.008186]. MixE exceeded RawE by 0.000646 with an interval crossing zero. XES MixE beat RawE by 0.000368 [0.000093, 0.000643] but trailed LocalMLPE by 0.022175 [0.012816, 0.031533]. CrossMLPE exceeded LocalMLPE by 0.032961 and 0.014674 across domains. Fixed online methods avoided source drift but lost local accuracy. Adding E to local XES MLP slightly worsened performance, suggesting dependence on the behavior baseline.

### AD36 expanded online feedback

Use frozen Instant errors for both biases. Read only the first event per timestamp to avoid artificial XES ordering. Repeat updates on positive-gap repeats, All also includes first encounters. Keep 0.05 without clipping or count normalization. Instant is comparable to AD35 while Curve also changes error source. KARL RepeatMixE was 0.372210 and AllMixE rose to 0.523127. XES gave 0.331579 and 0.334680. Avoid accumulating first residuals directly into repeat bias. Separate them and normalize by effective observations.

#### Front-end compression · K, 139 users, 3058 events

Columns show Curve loss / AUC, then Instant loss / AUC.

- A 0.368805 / 0.854946 0.366226 / 0.857260
- Linear 0.368784 / 0.854960 0.366206 / 0.857278
- Tanh1 0.368828 / 0.854930 0.366248 / 0.857247
- Soft1 0.368990 / 0.854782 0.366409 / 0.857108
- Tanh2 0.368796 / 0.854950 0.366217 / 0.857261
- Soft2 0.368904 / 0.854848 0.366324 / 0.857183

#### Front-end compression · X, 960 users, 5651 events

Columns show Curve loss / AUC, then Instant loss / AUC.

- A 0.314237 / 0.762168 0.309404 / 0.772023
- Linear 0.314367 / 0.762110 0.309540 / 0.771943
- Tanh1 0.314151 / 0.762197 0.309314 / 0.772060
- Soft1 0.314104 / 0.762223 0.309265 / 0.772136
- Tanh2 0.314246 / 0.762165 0.309414 / 0.772013
- Soft2 0.314156 / 0.762213 0.309320 / 0.772094

#### Online calibration · K, 139 users, 3058 events

Columns show Curve loss / AUC, then Instant loss / AUC.

- Raw 0.388563 / 0.843908 0.376751 / 0.850815
- RawE 0.383808 / 0.847934 0.371800 / 0.854409
- H 0.387775 / 0.844165 0.377142 / 0.849958
- HE 0.383186 / 0.848269 0.372339 / 0.853565
- D 0.387252 / 0.844060 0.377183 / 0.849531
- DE 0.382794 / 0.848146 0.372467 / 0.853150
- M 0.386661 / 0.843359 0.377143 / 0.849192
- ME 0.382567 / 0.847331 0.372675 / 0.852778
- Mix 0.387093 / 0.844006 0.377107 / 0.849581
- MixE 0.382717 / 0.848117 0.372446 / 0.853198
- LocalCal 0.378645 / 0.844013 0.373284 / 0.850844
- LocalCalE 0.375230 / 0.847269 0.370622 / 0.854084
- LocalMLP 0.372011 / 0.852008 0.369877 / 0.854223
- LocalMLPE 0.368805 / 0.854946 0.366226 / 0.857260
- LocalFit 0.386590 / 0.843687 0.377546 / 0.848563
- LocalFitE 0.382429 / 0.847791 0.373059 / 0.852248
- CrossCal 0.396626 / 0.843951 0.383626 / 0.850804
- CrossCalE 0.398260 / 0.848359 0.385293 / 0.854682
- CrossMLP 0.432752 / 0.802628 0.408407 / 0.838786
- CrossMLPE 0.424282 / 0.806542 0.399187 / 0.843482
- CrossFit 0.402595 / 0.818648 0.395737 / 0.827618
- CrossFitE 0.400656 / 0.821144 0.393205 / 0.830101

#### Online calibration · X, 960 users, 5651 events

Columns show Curve loss / AUC, then Instant loss / AUC.

- Raw 0.336032 / 0.740481 0.333620 / 0.753706
- RawE 0.334846 / 0.737702 0.331946 / 0.751977
- H 0.335594 / 0.741260 0.333339 / 0.753976
- HE 0.334426 / 0.738410 0.331688 / 0.752349
- D 0.335533 / 0.741389 0.333311 / 0.754008
- DE 0.334367 / 0.738539 0.331662 / 0.752374
- M 0.335270 / 0.741661 0.333028 / 0.754332
- ME 0.334113 / 0.738933 0.331394 / 0.752637
- Mix 0.335462 / 0.741437 0.333223 / 0.754128
- MixE 0.334299 / 0.738626 0.331579 / 0.752448
- CrossCal 0.338579 / 0.740403 0.322267 / 0.753754
- CrossCalE 0.338775 / 0.738639 0.322152 / 0.752461
- CrossMLP 0.345715 / 0.739333 0.323620 / 0.753125
- CrossMLPE 0.344715 / 0.737363 0.324078 / 0.751771
- CrossFit 0.335123 / 0.741897 0.332997 / 0.754270
- CrossFitE 0.333973 / 0.739160 0.331369 / 0.752688
- LocalCal 0.322552 / 0.740419 0.315046 / 0.753615
- LocalCalE 0.323615 / 0.736774 0.316143 / 0.751546
- LocalMLP 0.313656 / 0.763832 0.308864 / 0.773373
- LocalMLPE 0.314237 / 0.762168 0.309404 / 0.772023
- LocalFit 0.332436 / 0.744713 0.331593 / 0.754958
- LocalFitE 0.331425 / 0.742322 0.330158 / 0.753176

#### Expanded feedback · K, 139 users, 3058 events

Columns show Curve loss / AUC, then Instant loss / AUC.

- Raw 0.388563 / 0.843908 0.376751 / 0.850815
- RawE 0.383808 / 0.847934 0.371800 / 0.854409
- LocalMLPE 0.368805 / 0.854946 0.366226 / 0.857260
- MixE 0.382717 / 0.848117 0.372446 / 0.853198
- RepeatH 0.386719 / 0.845023 0.376699 / 0.849742
- RepeatHE 0.382313 / 0.849165 0.372058 / 0.853295
- RepeatD 0.384997 / 0.844570 0.376154 / 0.848989
- RepeatDE 0.380924 / 0.848855 0.371818 / 0.852677
- RepeatM 0.384017 / 0.842523 0.377765 / 0.846104
- RepeatME 0.381231 / 0.846345 0.374605 / 0.849502
- RepeatMix 0.384500 / 0.844666 0.376239 / 0.848598
- RepeatMixE 0.380764 / 0.848679 0.372210 / 0.852239
- AllH 0.407901 / 0.836867 0.399855 / 0.841397
- AllHE 0.400983 / 0.839336 0.392845 / 0.843481
- AllD 0.541204 / 0.780726 0.527629 / 0.795494
- AllDE 0.530317 / 0.781575 0.516856 / 0.796340
- AllM 0.947255 / 0.725041 0.889396 / 0.749323
- AllME 0.924859 / 0.724731 0.867313 / 0.749547
- AllMix 0.561266 / 0.785075 0.537368 / 0.802740
- AllMixE 0.546701 / 0.786103 0.523127 / 0.803926

#### Expanded feedback · X, 960 users, 5651 events

Columns show Curve loss / AUC, then Instant loss / AUC.

- Raw 0.336032 / 0.740481 0.333620 / 0.753706
- RawE 0.334846 / 0.737702 0.331946 / 0.751977
- LocalMLPE 0.314237 / 0.762168 0.309404 / 0.772023
- MixE 0.334299 / 0.738626 0.331579 / 0.752448
- RepeatH 0.335635 / 0.741023 0.333339 / 0.753976
- RepeatHE 0.334474 / 0.738220 0.331688 / 0.752349
- RepeatD 0.335591 / 0.741115 0.333311 / 0.754008
- RepeatDE 0.334432 / 0.738288 0.331662 / 0.752374
- RepeatM 0.335314 / 0.741350 0.333028 / 0.754332
- RepeatME 0.334171 / 0.738611 0.331394 / 0.752637
- RepeatMix 0.335510 / 0.741191 0.333223 / 0.754128
- RepeatMixE 0.334356 / 0.738341 0.331579 / 0.752448
- AllH 0.336981 / 0.741255 0.335214 / 0.753147
- AllHE 0.335711 / 0.738530 0.333450 / 0.751503
- AllD 0.337344 / 0.741498 0.335817 / 0.753034
- AllDE 0.336039 / 0.738852 0.334014 / 0.751376
- AllM 0.339409 / 0.743849 0.339110 / 0.754365
- AllME 0.337743 / 0.741483 0.336918 / 0.752898
- AllMix 0.337803 / 0.742382 0.336598 / 0.753651
- AllMixE 0.336391 / 0.739813 0.334680 / 0.752041

### Reproduction

Run `data/text-data/mps-env/bin/python -m` with [scripts.text.ad35](#archived-source), [scripts.text.ad36](#archived-source) and [unittest scripts.text.check_ad30_38](#archived-source) in order. [AD35 folds and intervals](../../artifacts/text-pilot/ad35/results.json), [AD36 folds and intervals](../../artifacts/text-pilot/ad36/results.json). Cached evaluations took 4.095 and 4.860 seconds for 8709 scored events each, including loading and multi-arm statistics. These timings do not measure inference throughput.

AD35 Revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, git_dirty=true, [Source](../../artifacts/sources/experiment-sources/4a0b49e5c2009d57f713cbfcf30b7d9e1d114cd1a1c3acc84809aa7a1e538033/source.zip).

AD36 Revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, git_dirty=true, [Source](../../artifacts/sources/experiment-sources/2d02bc75a1ce14ebb9aed21a3f52e9e30eb3013765ceb7a727d8d77548c9256f/source.zip).

<a id="ad37"></a>

## AD37 · Online personal bias with shrinkage

[Original evidence](../../artifacts/text-pilot/ad37/)

Separate first and repeat feedback. Retain AD31 semantics and keep the behavior MLP over personal bias.

### Method and limitations

Reuse [AD36](unified.md#ad35) frozen release Instant p. Start at zero per user and process only the first record per timestamp. Track residual sum U and information V separately for first encounters and positive-gap repeats. Decay by exp(−Δt/τ) before prediction and accumulate y−p and p(1−p) only afterward. This is one Newton step at zero for a personal intercept with Gaussian prior, without posterior iteration. All scored targets are repeats. Main reads only repeat state. Add the bias to both logits. E adds the AD31 six-channel increment without recomputing gates.

Main averages U/(4+V) over 1 hour, 1 day and 30 days and clips to ±1. Hour, Day, Month and Forever use individual scales or no decay. Weak and Strong use precision 1 and 16. First reads only first encounters. Pooled combines both U and V before division. Free removes clipping. Neither domain reached the Main limit, leaving its utility unknown. AD36 denotes RepeatMixE. Raw is release, LocalCal is local two-parameter calibration per head, LocalMLP and CrossMLP are local and transferred behavior networks. Online methods use revealed feedback with no domain fitting.

### Interpretation

MainE minus RawE Instant loss was +0.001919 on KARL and −0.000476 on XES. Both adjusted intervals included zero. MainE exceeded the local semantic MLP by 0.007492 [0.001300, 0.013685] and 0.022066 [0.013077, 0.031056]. Semantics improved KARL Main by 0.003963 [0.000674, 0.007252]. Opposite Curve and Instant changes on KARL motivate separate biases.

XES ForeverE beat RawE by 0.003519 [0.000933, 0.006105]. A post hoc [AD34](unified.md#ad34) check on 384 users outside the original panel gave +0.000048 [−0.002916, +0.003013]. Without semantics, Forever minus Raw was −0.000055 and inconclusive. AD34 had already used this panel. MainE lowered PooledE loss by 0.036323, 0.009963, 0.008271 across panels, all adjusted intervals excluding zero. The evidence supports separating feedback, without establishing superiority over no calibration.

Pool outer folds 2, 3, 4. Compute paired 95% user-clustered intervals per panel and metric across both heads and 17 contrasts, 6 on the supplement. Average behavior MLP metrics over three seeds. Other computations are fixed. Intervals exclude selection and training variation. Maximum AD17 QA and AD31 AllLin errors were 0 on the main panels. Align supplementary release probabilities, increments, users and labels to AD34 within 0.001.

### KARL, 139 users, 3058 events

Columns show Curve loss / AUC, then Instant loss / AUC.

- Raw 0.388563 / 0.843908 0.376751 / 0.850815
- RawE 0.383808 / 0.847934 0.371800 / 0.854409
- LocalCalE 0.375230 / 0.847269 0.370622 / 0.854084
- LocalMLPE 0.368805 / 0.854946 0.366226 / 0.857260
- CrossMLPE 0.424282 / 0.806542 0.399187 / 0.843482
- AD36 0.380764 / 0.848679 0.372210 / 0.852239
- Hour 0.385973 / 0.844337 0.379148 / 0.845792
- HourE 0.381898 / 0.848253 0.374774 / 0.849326
- Day 0.384142 / 0.844550 0.378082 / 0.846097
- DayE 0.380416 / 0.848500 0.374036 / 0.849535
- Month 0.383628 / 0.843237 0.377222 / 0.846337
- MonthE 0.380482 / 0.847102 0.373729 / 0.849598
- Forever 0.383172 / 0.843219 0.376502 / 0.846828
- ForeverE 0.380185 / 0.847155 0.373174 / 0.850106
- Main 0.384081 / 0.844547 0.377682 / 0.846457
- MainE 0.380441 / 0.848437 0.373719 / 0.849790
- Weak 0.383695 / 0.843404 0.380875 / 0.842364
- WeakE 0.380539 / 0.847126 0.377322 / 0.845636
- Strong 0.385794 / 0.844440 0.376499 / 0.849171
- StrongE 0.381631 / 0.848579 0.372079 / 0.852707
- Pooled 0.433021 / 0.836327 0.420370 / 0.841503
- PooledE 0.422630 / 0.839284 0.410042 / 0.844229
- First 0.468563 / 0.836206 0.445971 / 0.846049
- FirstE 0.454660 / 0.839876 0.432427 / 0.849056
- Free 0.384081 / 0.844547 0.377682 / 0.846457
- FreeE 0.380441 / 0.848437 0.373719 / 0.849790

### XES, 960 users, 5651 events

Columns show Curve loss / AUC, then Instant loss / AUC.

- Raw 0.336032 / 0.740481 0.333620 / 0.753706
- RawE 0.334846 / 0.737702 0.331946 / 0.751977
- LocalCalE 0.323615 / 0.736774 0.316143 / 0.751546
- LocalMLPE 0.314237 / 0.762168 0.309404 / 0.772023
- CrossMLPE 0.344715 / 0.737363 0.324078 / 0.751771
- AD36 0.334356 / 0.738341 0.331579 / 0.752448
- Hour 0.335728 / 0.740971 0.333638 / 0.753596
- HourE 0.334587 / 0.738099 0.332003 / 0.751846
- Day 0.335448 / 0.741594 0.333539 / 0.753865
- DayE 0.334328 / 0.738732 0.331924 / 0.752104
- Month 0.334069 / 0.742769 0.332200 / 0.755197
- MonthE 0.333038 / 0.739957 0.330672 / 0.753381
- Forever 0.331824 / 0.742795 0.329807 / 0.755989
- ForeverE 0.330946 / 0.740262 0.328427 / 0.754327
- Main 0.335022 / 0.741917 0.333061 / 0.754335
- MainE 0.333926 / 0.739099 0.331470 / 0.752602
- Weak 0.333734 / 0.742545 0.332790 / 0.754244
- WeakE 0.332823 / 0.739823 0.331367 / 0.752304
- Strong 0.335733 / 0.740992 0.333442 / 0.753910
- StrongE 0.334572 / 0.738170 0.331792 / 0.752230
- Pooled 0.342446 / 0.743643 0.343764 / 0.751892
- PooledE 0.340652 / 0.741307 0.341433 / 0.750268
- First 0.343465 / 0.742613 0.344503 / 0.751417
- FirstE 0.341584 / 0.740326 0.342090 / 0.749840
- Free 0.335022 / 0.741917 0.333061 / 0.754335
- FreeE 0.333926 / 0.739099 0.331470 / 0.752602

### XES supplement, 384 users, 2152 events

Columns show Curve loss / AUC, then Instant loss / AUC.

- Raw 0.343959 / 0.742071 0.342041 / 0.746170
- RawE 0.343723 / 0.735779 0.341081 / 0.741995
- Main 0.343704 / 0.742185 0.342071 / 0.745723
- MainE 0.343505 / 0.736072 0.341139 / 0.741710
- Forever 0.343607 / 0.738670 0.341987 / 0.742400
- ForeverE 0.343490 / 0.733288 0.341129 / 0.738514
- Pooled 0.349795 / 0.743740 0.351147 / 0.743664
- PooledE 0.348851 / 0.738709 0.349410 / 0.739973
- Month 0.343297 / 0.742089 0.341698 / 0.745658
- MonthE 0.343127 / 0.735854 0.340793 / 0.741716

### Reproduction

Run `data/text-data/mps-env/bin/python -m` with [scripts.text.ad37](#archived-source), [scripts.text.ad37_extra](#archived-source) and [unittest scripts.text.check_ad30_38](#archived-source) in order.

[results results](../../artifacts/text-pilot/ad37/results.json), 1.939 s, Revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, git_dirty=true, [Source](../../artifacts/sources/experiment-sources/3c7b5598a886afc9502bc0062901e2fe79801a8dead9e630e09eb39ad283942e/source.zip).

[extra results](../../artifacts/text-pilot/ad37/extra.json), 0.815 s, Revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, git_dirty=true, [Source](../../artifacts/sources/experiment-sources/c75e19797747b5a37c93ea6a8fe2fc37f1b63e9b4d87f075c764035c2f4e4c77/source.zip).

<a id="ad38"></a>

## AD38 · Final evaluation of two-parameter online calibration

[Original evidence](../../artifacts/text-pilot/ad38/)

End online calibration. Relative to release plus E, two-parameter Instant loss rose by 0.003599 [0.001013, 0.006185] on KARL, fell by 0.003707 [0.001007, 0.006407] on original XES and rose by 0.000191 [−0.003199, 0.003581] on supplementary XES. All intervals versus matched intercept-only estimation included zero. Stronger slope shrinkage beat equal shrinkage in all point estimates but all adjusted intervals included zero. Keep AD33 fine-tuning and the fixed output prior.

### Method

Read before writing per user and head in scored review order. Match feedback across heads using AD23 rows, whereas AD37 used all KARL repeats. Set x=(release logit,1). At release probability p accumulate U=Σx(y−p) and H=Σp(1−p)xxᵀ. Solve (H+diag(32,4))⁻¹U for one Fisher correction from (1,0). Clip slope to [0.5,1.5] and intercept to [−1,1]. Main never reached the slope bounds. E uses frozen release gates and AD31's full-history six-channel mean without writing to calibration state. No target prefit.

Main has no decay. Tight and Equal set slope precision to 128 and 4. Month exponentially decays both accumulators over 30 days. Intercept estimates only the corresponding intercept. Raw is frozen release, LocalCal local offline calibration, LocalMLP the local behavior network. E adds semantics. Correct user-clustered intervals per panel and metric across heads and 8 contrasts, 6 on the supplement. Development AD17 QA and AD31 AllLin maximum errors were zero. The supplementary 384 AD34 users were previously seen.


### K, 139 users, 3058 events

Columns show Curve loss / AUC, then Instant loss / AUC.

- Raw 0.388563 / 0.843908 0.376751 / 0.850815
- RawE 0.383808 / 0.847934 0.371800 / 0.854409
- LocalCalE 0.375230 / 0.847269 0.370622 / 0.854084
- LocalMLPE 0.368805 / 0.854946 0.366226 / 0.857260
- Main 0.384908 / 0.842003 0.379381 / 0.845555
- MainE 0.381278 / 0.846097 0.375399 / 0.849202
- InterceptE 0.382566 / 0.845540 0.375225 / 0.849444
- Tight 0.385795 / 0.841632 0.379234 / 0.845692
- TightE 0.382135 / 0.845753 0.375236 / 0.849405
- Month 0.385181 / 0.841980 0.379571 / 0.845166
- MonthE 0.381571 / 0.845896 0.375620 / 0.848775
- Equal 0.383371 / 0.842072 0.381612 / 0.843806
- EqualE 0.379851 / 0.845704 0.377730 / 0.847131

### X, 960 users, 5651 events

Columns show Curve loss / AUC, then Instant loss / AUC.

- Raw 0.336032 / 0.740481 0.333620 / 0.753706
- RawE 0.334846 / 0.737702 0.331946 / 0.751977
- LocalCalE 0.323615 / 0.736774 0.316143 / 0.751546
- LocalMLPE 0.314237 / 0.762168 0.309404 / 0.772023
- Main 0.331783 / 0.744704 0.329624 / 0.756255
- MainE 0.330740 / 0.742441 0.328239 / 0.754557
- InterceptE 0.330973 / 0.741901 0.328427 / 0.754327
- Tight 0.331912 / 0.744479 0.329737 / 0.756126
- TightE 0.330886 / 0.742145 0.328357 / 0.754417
- Month 0.333650 / 0.743923 0.332104 / 0.755384
- MonthE 0.332581 / 0.741358 0.330582 / 0.753543
- Equal 0.333863 / 0.741723 0.331317 / 0.753468
- EqualE 0.332679 / 0.739454 0.329861 / 0.751721

### N, 384 users, 2152 events

Columns show Curve loss / AUC, then Instant loss / AUC.

- Raw 0.343959 / 0.742071 0.342041 / 0.746169
- RawE 0.343723 / 0.735779 0.341081 / 0.741995
- Main 0.344000 / 0.739904 0.342173 / 0.742130
- MainE 0.343610 / 0.735087 0.341272 / 0.738490
- InterceptE 0.343497 / 0.734943 0.341129 / 0.738514
- Tight 0.343834 / 0.740051 0.342015 / 0.742313
- TightE 0.343502 / 0.735039 0.341146 / 0.738584
- Month 0.343099 / 0.743241 0.341612 / 0.745886
- MonthE 0.342852 / 0.737332 0.340699 / 0.742053
- Equal 0.347610 / 0.733887 0.345497 / 0.738160
- EqualE 0.346865 / 0.729606 0.344361 / 0.734969

[Run scripts.text.ad38](#archived-source), [causality and analytic checks](#archived-source) (`check_ad30_38.py`), [folds and intervals](../../artifacts/text-pilot/ad38/results.json). Scoring 10861 cached records took 3.322 s. Revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, git_dirty=true, [Source](../../artifacts/sources/experiment-sources/a9699f644ee480e12eb1addc5d11e57f1874bf6e1bb7bcf84293d8211246fced/source.zip).

<a id="ad39"></a>

## AD39 · KARL bucket 1 and masking target-family history

[Original evidence](../../artifacts/text-pilot/ad39/)

Bucket 1 is now open and cannot count as unseen. The [preregistration](AD39_LOCK.md) and [lock record](../../artifacts/text-pilot/ad39/lock.json) pin the protocol and 18 checkpoint hashes. Retain the release shard and second-half cold-family filter with at least three steps between reviews. Merge aliases and near duplicates before excluding warm development families. The 46 users had 878 targets and 267 errors (30.4%) versus 654/3058 (21.4%) in development. Absolute losses cannot isolate generalization gaps.

### Full history

All nine Joint − Tune Instant differences were negative, averaging −0.003869 with adjusted user-clustered interval [−0.010194, +0.002456]. AUC difference +0.004860 [−0.002006, +0.011725]. The same 46 users were repeatedly evaluated. The primary criterion failed. Secondary Joint − TunePost −0.003372 [−0.005790, −0.000954] favors training with the prior when fine-tuning and using it anyway. Joint − Off −0.001294 [−0.008662, +0.006074]. Release plus inference correction had the lowest loss estimate. No prespecified test versus Joint justified selection.

### Simulated cold starts

Remove strictly earlier target-family events per query. Rebuild behavior prefixes, card IDs, intervals, statistics, release states, historical R and fine-tuned predictions. Replay independently with original review answers. Hidden prior learning still affects users, limiting extrapolation to natural first encounters. Curve defaults to 0.5 before E and can change afterward. Interpret only Instant.

At fold 2 seed 2041, Joint − Tune changed from −0.003808 with full history to +0.007635 [−0.000151, +0.015421] after masking. Masked AUC difference +0.017372 [−0.001739, +0.036483]. Matched Joint − Off loss difference +0.004546 [−0.003536, +0.012629]. Ranking and probability quality diverged. No reliable simulated cold-start benefit. No bucket 1 tuning or retraining.

### Definitions and reproduction

Base is frozen release. Post adds AD31 at inference. Tune only fine-tunes. TunePost adds the correction to Tune at inference. Joint uses it throughout. Off disables it on Joint at inference. No behavior MLP or online calibration. Average full-history metrics across folds 2–4 and seeds 2041–2043 without probability ensembling. Correct 95% user-clustered intervals per condition and metric across heads and three pairs. Single-checkpoint full history is a secondary match. Intervals exclude training variation.

[Preparation](#archived-source) (`ad39_data.py`) creates the lock exclusively. Never reopen an existing cache. After the sandbox encoder failed to start, resume on loopback encoded 1238 new texts with TXT07's Qwen GGUF. The [preparation record](../../artifacts/text-pilot/ad39/ready.json) feeds [batch replay](#archived-source), [prediction](#archived-source) (`ad39.py`) and [scoring](#archived-source) (`score_ad39.py`). See [development parity and masking checks](#archived-source) (`check_ad39.py`) and [results](../../artifacts/text-pilot/ad39/results.json). CPU FP32, single-threaded processes, 1 full-history job and 6 masked jobs. Throughput counts input events across multiple models and cannot be compared with single-model training.

Total 390477 input events in 1483.192 process seconds at 263.3 events/s.

#### full

Columns show Curve loss / AUC, then Instant loss / AUC.

- Base 0.476011 / 0.817025 0.457356 / 0.827961
- Post 0.474474 / 0.822542 0.454199 / 0.833569
- Tune 0.475351 / 0.815074 0.460193 / 0.830873
- TunePost 0.475094 / 0.821015 0.459696 / 0.836037
- Joint 0.474685 / 0.820941 0.456324 / 0.835732
- Off 0.475078 / 0.814988 0.457617 / 0.830667

#### single

Columns show Curve loss / AUC, then Instant loss / AUC.

- Base 0.476011 / 0.817025 0.457356 / 0.827961
- Post 0.474474 / 0.822542 0.454199 / 0.833569
- Tune 0.475575 / 0.815021 0.460032 / 0.830743
- TunePost 0.475065 / 0.821396 0.459480 / 0.836242
- Joint 0.474761 / 0.821420 0.456224 / 0.835917
- Off 0.475397 / 0.815155 0.457587 / 0.830498

#### mask

Columns show Curve loss / AUC, then Instant loss / AUC.

- Base 0.693147 / 0.500000 0.626001 / 0.693601
- Post 0.679577 / 0.555092 0.630218 / 0.709882
- Tune 0.693147 / 0.500000 0.621111 / 0.683401
- TunePost 0.679577 / 0.555092 0.625546 / 0.698002
- Joint 0.679577 / 0.555092 0.628746 / 0.700773
- Off 0.693147 / 0.500000 0.624200 / 0.685461

Revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, git_dirty=true. [Source 1](../../artifacts/sources/experiment-sources/7f18254989e5bf96af7ecc8577ee08fbadbdb23ccf95f1e66e0b5f59a8bb289f/source.zip), [Source 2](../../artifacts/sources/experiment-sources/e544022ef1173e37d61eb653911770b211f1e0480eb6f259755c050bb62cf776/source.zip)

<a id="ad40"></a>

## AD40 · Naturally occurring first responses in KARL

[Original evidence](../../artifacts/text-pilot/ad40/)

Use AD33 evaluation users from folds 2, 3, 4 in original order with actual answers and complete history. Take the first occurrence of each card ID within the first 800 events per user and separately report first family appearances. These 139 users had eligible repeats and cannot represent all new users. Prior outside learning remains possible. The 3058 late cold-family repeats differ in timing and items.

### Conclusion

Among 21291 natural first encounters, 650 had zero increment. With Joint J fixed, raising α from 0 to 1 raised Instant LogLoss from 0.788949 to 0.798938, difference +0.009989 [0.005633, 0.014345], and AUC from 0.673707 to 0.682440, difference +0.008734 [0.004968, 0.012499]. Loss rose in all three folds. Across 21081 first family encounters, loss difference +0.010088 and AUC difference +0.008873 also excluded zero after adjustment. Frozen release and prior-free fine-tuning agreed in direction.

All 9 first-strength fits per backbone reached the nonnegative floor 0. Observed first accuracy was 60.48%. J mean prediction across three seeds rose from 83.34% to 84.18%. Repeat figures were 78.61%, 78.40%, 79.44%. Positive increments exacerbated first-encounter overprediction. This cannot establish gains after calibration.

For probability loss on backbones without first supervision, disable the first correction and retain repeat α=1. First encounters may still contain associative information. Train dedicated heads on development users and compare semantics on/off with identical weights. Production predictions remain unchanged.

### Design

Instant LogLoss is primary, AUC secondary. First Curve is 0.5 without an estimable same-card interval. R is release, A prior-free tuning, J joint tuning. Use matching held-out AD32/33 weights per fold and average metrics across seeds 2041–2043. Only inference strength changes at first encounter.

Apply α × 4p(1−p) × full-history six-channel mean with frozen release p and live R. Exclude current, future and same-family events. Preserve Qwen, centered covariance scaled by 64, asinh and both focus settings. Empty history gives zero. Fixed α values are 0, 0.25, 0.5, 1, 2. Randomly split users in each outer fold three ways. Fit New or Rev on first or repeat labels from the other two groups by minimizing mean loss over [0,4]. Rev tests shared strength. No individual fits. Reuse first fits for the family subset.

Cluster by user and apply Bonferroni correction over 15 pairs and two metrics per panel. Conditional intervals exclude refitting and prior selection. The family subset overlaps the main panel. Fitting uses other local users and cannot demonstrate zero-shot transfer.

### Reproduction

[Launcher](#archived-source), [features and replay](#archived-source) (`ad40.py`), [user cross-fitting and scoring](#archived-source) (`score_ad40.py`), [causality and parity](#archived-source) (`check_ad40.py`), [full results](../../artifacts/text-pilot/ad40/results.json). Initially combining first and repeat similarities changed FP32 multiplication shapes and caused maximum fold 4 repeat error 1.099×10⁻⁶. Discard that run. Separate queries and rerun with original repeat shapes. Each fold records events, weight hashes and source.

Maximum repeat increment error 2.03e-07. Three concurrent single-threaded CPU folds including preparation and multi-model replay took 221.500 process seconds for 35368 inputs at 159.7/s. Scoring took another 0.600 s.

### first, 21291 events

Entries show Instant LogLoss / AUC.

- R, α=0 0.818358 / 0.658590
- R, α=0.25 0.820744 / 0.660572
- R, α=0.5 0.823279 / 0.662507
- R, α=1 0.828780 / 0.666213
- R, α=2 0.841375 / 0.672546
- R, α=fit on first encounters 0.818358 / 0.658590
- R, α=fit on repeats 0.841399 / 0.672553
- A, α=0 0.784654 / 0.676104
- A, α=0.25 0.786915 / 0.678470
- A, α=0.5 0.789328 / 0.680774
- A, α=1 0.794589 / 0.685129
- A, α=2 0.806727 / 0.691935
- A, α=fit on first encounters 0.784654 / 0.676104
- A, α=fit on repeats 0.796871 / 0.687014
- J, α=0 0.788949 / 0.673707
- J, α=0.25 0.791225 / 0.675989
- J, α=0.5 0.793651 / 0.678219
- J, α=1 0.798938 / 0.682440
- J, α=2 0.811127 / 0.689117
- J, α=fit on first encounters 0.788949 / 0.673707
- J, α=fit on repeats 0.803992 / 0.686253

### family, 21081 events

Entries show Instant LogLoss / AUC.

- R, α=0 0.825315 / 0.653849
- R, α=0.25 0.827724 / 0.655862
- R, α=0.5 0.830284 / 0.657826
- R, α=1 0.835840 / 0.661590
- R, α=2 0.848560 / 0.668024
- R, α=fit on first encounters 0.825315 / 0.653849
- R, α=fit on repeats 0.848584 / 0.668036
- A, α=0 0.791252 / 0.671527
- A, α=0.25 0.793536 / 0.673931
- A, α=0.5 0.795972 / 0.676271
- A, α=1 0.801285 / 0.680696
- A, α=2 0.813544 / 0.687610
- A, α=fit on first encounters 0.791252 / 0.671527
- A, α=fit on repeats 0.803589 / 0.682611
- J, α=0 0.795594 / 0.669092
- J, α=0.25 0.797892 / 0.671411
- J, α=0.5 0.800342 / 0.673677
- J, α=1 0.805682 / 0.677966
- J, α=2 0.817991 / 0.684749
- J, α=fit on first encounters 0.795594 / 0.669092
- J, α=fit on repeats 0.810785 / 0.681839

### repeat, 3058 events

Entries show Instant LogLoss / AUC.

- R, α=0 0.376751 / 0.850815
- R, α=0.25 0.375203 / 0.851952
- R, α=0.5 0.373863 / 0.852889
- R, α=1 0.371800 / 0.854409
- R, α=2 0.370077 / 0.855271
- R, α=fit on first encounters 0.376751 / 0.850815
- R, α=fit on repeats 0.371293 / 0.854087
- A, α=0 0.369890 / 0.853570
- A, α=0.25 0.369013 / 0.854522
- A, α=0.5 0.368329 / 0.855481
- A, α=1 0.367534 / 0.857033
- A, α=2 0.368151 / 0.858285
- A, α=fit on first encounters 0.369890 / 0.853570
- A, α=fit on repeats 0.368831 / 0.856081
- J, α=0 0.369630 / 0.853699
- J, α=0.25 0.368563 / 0.854609
- J, α=0.5 0.367691 / 0.855548
- J, α=1 0.366526 / 0.857125
- J, α=2 0.366442 / 0.858346
- J, α=fit on first encounters 0.369630 / 0.853699
- J, α=fit on repeats 0.367538 / 0.856649

Revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, git_dirty=true. [Source 1](../../artifacts/sources/experiment-sources/813a3480c8eef6c4e02de0ff6ae9462473f33705e1d128be6241d5fac6f4fcfe/source.zip)

<a id="ad41"></a>

## AD41 · A dedicated head for first encounters

[Original evidence](../../artifacts/text-pilot/ad41/)

2026-12-07. KARL retains fixed AD31 semantic strength as the default experimental control after first calibration. Bucket 1 and production predictions remain untouched.

### Main results

Reuse [AD40](unified.md#ad40) with 139 users and 21291 first responses, accuracy 60.48%. Adding one first intercept reduced J's nonsemantic mean prediction from 83.34% to 60.50% and Instant LogLoss from 0.788949 to 0.620073. With intercept fixed, semantics further reduced loss to 0.615112, difference −0.004961 [−0.006801, −0.003120], increasing AUC by 0.008821 [0.004982, 0.012660]. The probability baseline changes the loss benefit of the same correction, explaining AD40.

Fixed semantics lowered loss in each outer fold for all four heads. Adjusted pooled intervals supported both loss and AUC gains. The 21081 family subset agreed. MLP with fixed semantics had loss 0.609073, below no semantics by 0.004137 [0.002423, 0.005851], difference versus semantic Linear −0.002457 [−0.006179, +0.001265]. Fitted-strength MLP ranked lowest at 0.608163, difference versus fixed −0.000910 [−0.002451, +0.000630]. Dedicated calibration and fixed semantics have support. Extra complexity and learned strength remain optional. Without permutations, the gain cannot be attributed entirely to pairing.

### Protocol

Freeze AD32/33 J seeds 2041–2043 for each outer fold 2, 3, 4. Randomly split only held-out users into three groups using 40000 plus fold index as in AD40. Fit heads on two groups and evaluate on one. Pool events then average seed metrics. Labels come from other local users. Real history updates the backbone without output feedback. The unchanged 3058 repeats had Instant loss 0.366526 and AUC 0.857125. First Curve 0.5 is excluded.

Bias adds an intercept to J. Affine refits slope and intercept. Linear and MLP standardize the 64-dimensional pre-response query state using training statistics only. Linear has 65 parameters with L2 coefficient 10 and unpenalized intercept. Fit the first three with L-BFGS-B. MLP uses 64→16→1, SiLU, 1057 parameters, AdamW rate 0.002, batch 256 and 12 epochs. Fit each head once and compare raw, E and Fit. E adds AD40's frozen gate times the full-history six-channel mean at strength 1. Fit minimizes loss on training-group fitted logits over [0,4] without held-out labels. J omits first calibration.

Correct 95% user-clustered intervals per panel across 18 contrasts and both loss and AUC. Exclude refitting and historical selection. The family subset overlaps and first records may follow prior learning. Next permute similarities on development users while preserving behavior to isolate pairing.

### Reproduction

[Batch script](#archived-source), [query replay](#archived-source) (`ad41.py`), [training and scoring](#archived-source) (`score_ad41.py`), [checks](#archived-source) (`check_ad41.py`), [folds and paired intervals](../../artifacts/text-pilot/ad41/results.json). Test held-out label flips, current and future response perturbations, repeat routing and fixed increments. After NumPy multiplication warnings, refit with explicit einsum and runtime warnings treated as errors. Maximum main-panel loss change was below 4.4×10⁻⁸. Report rerun results.

Three concurrent single-threaded CPU folds replayed 35368 positions in 90.238 process seconds at 391.9/s. Each position passed through three seeded backbones. Maximum original prediction error 0. Training and scoring took another 3.118 s.

### first, 21291 events

Rows show loss, AUC, mean prediction and Brier score.

- J 0.788949 / 0.673707 / 0.833399 / 0.269024
- JE 0.798938 / 0.682440 / 0.841773 / 0.272258
- Bias 0.620073 / 0.673978 / 0.605002 / 0.215507
- BiasE 0.615112 / 0.682800 / 0.617905 / 0.213209
- BiasFit 0.613625 / 0.689564 / 0.632734 / 0.212544
- Affine 0.619878 / 0.672536 / 0.606855 / 0.215428
- AffineE 0.615884 / 0.682550 / 0.619998 / 0.213565
- AffineFit 0.615329 / 0.687709 / 0.631369 / 0.213347
- Linear 0.615640 / 0.684627 / 0.601043 / 0.213238
- LinearE 0.611530 / 0.691548 / 0.613500 / 0.211433
- LinearFit 0.610777 / 0.693998 / 0.623802 / 0.211091
- MLP 0.613210 / 0.687510 / 0.602639 / 0.212308
- MLPE 0.609073 / 0.694982 / 0.615242 / 0.210466
- MLPFit 0.608163 / 0.698251 / 0.625721 / 0.210055

### family, 21081 events

Rows show loss, AUC, mean prediction and Brier score.

- J 0.795594 / 0.669092 / 0.832121 / 0.271436
- JE 0.805682 / 0.677966 / 0.840574 / 0.274702
- Bias 0.624342 / 0.669416 / 0.602413 / 0.217264
- BiasE 0.619342 / 0.678381 / 0.615433 / 0.214946
- BiasFit 0.617851 / 0.685255 / 0.630397 / 0.214277
- Affine 0.623793 / 0.668086 / 0.604636 / 0.217095
- AffineE 0.619771 / 0.678268 / 0.617898 / 0.215217
- AffineFit 0.619219 / 0.683520 / 0.629372 / 0.215000
- Linear 0.618986 / 0.680900 / 0.599248 / 0.214718
- LinearE 0.614848 / 0.688015 / 0.611815 / 0.212900
- LinearFit 0.614096 / 0.690651 / 0.622211 / 0.212557
- MLP 0.617073 / 0.683176 / 0.600331 / 0.213961
- MLPE 0.612904 / 0.690782 / 0.613049 / 0.212103
- MLPFit 0.611991 / 0.694134 / 0.623624 / 0.211689

Revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, git_dirty=true. [Source 1](../../artifacts/sources/experiment-sources/5a079a957c37f38a744777257cb7bc9ce5e0ed882a817430a56b3a830d452d17/source.zip), [Source 2](../../artifacts/sources/experiment-sources/e2796dca20f910d9279ee51f2c5276ca385d200bed2ec663155f7f5051d1bafe/source.zip)

<a id="ad42"></a>

## AD42 · Permuting semantic matches for first encounters

[Original evidence](../../artifacts/text-pilot/ad42/)

2026-12-07. On KARL all four first heads had lower Instant LogLoss and higher AUC with real pairings versus all three permutations. Adjusted intervals excluded zero. First family encounters agreed. Knowledge transfer, correlated difficulty, topic scheduling and lexical overlap remain possible explanations. Causality is unresolved.

### Method

Reuse [AD41](unified.md#ad41) held-out predictions and [AD40](unified.md#ad40) queries, outer folds 2, 3, 4, seeds 2041–2043. Among 139 users and 21291 first encounters, 21081 were family firsts. No bucket 1 access, retraining or strength adjustment. Use strictly earlier other-family events. Fix time, labels, behavior features, release probabilities, latest card states and current R. Recompute full-history covariance and both focus deviations, averaging six channels and multiplying by 4p(1−p). Empty history gives zero. Evaluate only Instant with first Curve fixed at 0.5.

- Off uses the raw behavior head. Real uses original matches at strength 1.
- Stratified P separately shuffles first and repeat histories, preserving each stratum's similarities and counts.
- Local L further groups by distance in blocks of 16 raw presentations to preserve local similarity distributions without exact topic control.
- Additional whole-card C swaps similarities between cards of equal frequency, sharing one similarity across all responses per card. Run separately from L. Among 20 permutations, increments changed by more than 1e−7 at least once for 20641 queries each under P and L and 20632 under C. Score every query.

Average metrics over 20 permutations per method and model without averaging probabilities. Compare real versus each permutation, real versus off and each permutation versus off per panel and head. Apply Bonferroni correction to user-clustered 95% intervals across 4×7×2 tests. The 20 draws add no users. Conditional intervals exclude training and repeated selection. Verify the original two permutations and real increments elementwise after adding C.

### Interpreting the results

MLP real minus local loss −0.004698 [−0.006075, −0.003320], AUC +0.008172 [0.004933, 0.011411]. Versus whole-card, loss −0.004199 [−0.005724, −0.002674], AUC +0.007002 [0.003848, 0.010155]. Even intercept-only calibration lowered loss versus whole-card by 0.004324 [0.002773, 0.005874]. Simple readouts capture pairing gains. Compare Qwen with character similarity on identical heads to isolate gains beyond lexical matching.

[Batch script](#archived-source), [permutation and replay](#archived-source) (`ad42.py`), [scoring](#archived-source) (`score_ad42.py`), [strata and calculation checks](#archived-source) (`check_ad42.py`), [final details](../../artifacts/text-pilot/ad42/matched.json). Entries show Instant loss / AUC.

### first, 21291 events

- Bias off 0.620073 / 0.673978
- Bias real 0.615112 / 0.682800
- Bias stratified 0.620600 / 0.673283
- Bias local 0.619802 / 0.674860
- Bias whole-card 0.619436 / 0.675808
- Affine off 0.619878 / 0.672536
- Affine real 0.615884 / 0.682550
- Affine stratified 0.621242 / 0.671316
- Affine local 0.620417 / 0.673188
- Affine whole-card 0.620078 / 0.674351
- Linear off 0.615640 / 0.684627
- Linear real 0.611530 / 0.691548
- Linear stratified 0.617050 / 0.682064
- Linear local 0.616151 / 0.683781
- Linear whole-card 0.615662 / 0.684734
- MLP off 0.613210 / 0.687510
- MLP real 0.609073 / 0.694982
- MLP stratified 0.614666 / 0.685272
- MLP local 0.613771 / 0.686810
- MLP whole-card 0.613272 / 0.687980

### family, 21081 events

- Bias off 0.624342 / 0.669416
- Bias real 0.619342 / 0.678381
- Bias stratified 0.624880 / 0.668710
- Bias local 0.624073 / 0.670317
- Bias whole-card 0.623709 / 0.671274
- Affine off 0.623793 / 0.668086
- Affine real 0.619771 / 0.678268
- Affine stratified 0.625178 / 0.666850
- Affine local 0.624344 / 0.668758
- Affine whole-card 0.624007 / 0.669931
- Linear off 0.618986 / 0.680900
- Linear real 0.614848 / 0.688015
- Linear stratified 0.620418 / 0.678382
- Linear local 0.619508 / 0.680129
- Linear whole-card 0.619020 / 0.681101
- MLP off 0.617073 / 0.683176
- MLP real 0.612904 / 0.690782
- MLP stratified 0.618549 / 0.680916
- MLP local 0.617644 / 0.682480
- MLP whole-card 0.617145 / 0.683668

Concurrent single-threaded CPU folds replayed and permuted 35368 positions in 45.035 process seconds at 785.3/s. Scoring took 5.433 s. Maximum real increment error versus AD40 was 0.

Revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, git_dirty=true. [Source 1](../../artifacts/sources/experiment-sources/42b784de675d8c44c1acd85bf935e4c8a36bed27acce62180d5bf538b2be09af/source.zip), [Source 2](../../artifacts/sources/experiment-sources/b6a54d0797ad39cf8bdcc3599a74cccd1a4621f0e9d8390c04af901b0c1c491c/source.zip)

<a id="ad43"></a>

## AD43 · Lexical features and Qwen at first encounter

[Original evidence](../../artifacts/text-pilot/ad43/)

2026-12-07. Reuse [AD41](unified.md#ad41) KARL's 139 users, 21291 first encounters and four sets of held-out predictions. Fix strength 1. Qwen beat both character matches and retained significant gains after removing their predictions. Pairing helped without shared words. Evidence was insufficient without shared character bigrams or trigrams.

### Interpretation and limitations

On MLP, Qwen lowered Instant LogLoss versus off by 0.004137 and versus character TF-IDF by 0.004037 [0.002584, 0.005491], raising AUC by 0.007281 [0.003718, 0.010843]. Regression residuals alone reduced loss versus off by 0.003401 [0.001645, 0.005157] and versus permuted residuals by 0.004728. Equal Qwen and TF-IDF blending exceeded Qwen loss by 0.001843 [0.001124, 0.002562]. All heads and the family subset favored Qwen over TF-IDF and residuals over off. Other scales and lexical models remain open. Residuals may still encode form, language, difficulty and topic.

### Two definitions of disjoint text

At each first query recompute means, covariance and focus in both history groups using eligible events only. Empty history gives zero. Keep all queries in the primary analysis. Post hoc sensitivity requires at least two eligible events. Permute only eligible similarities within strata while holding times, outcomes, R, gates and heads fixed.

- No shared whole word. Use NFKC and casefold followed by Unicode word runs without stemming. Retain 1037119 of 4209191 pairs. At least one event remained for 20359 queries. Across 20 permutations, 17859 queries from 134 users changed by more than 1e−7 at least once. MLP real minus permuted loss −0.003000 [−0.004385, −0.001614], AUC +0.004885 [0.002023, 0.007748]. The 19567 queries with at least two events from 138 users gave loss difference −0.003264 [−0.004445, −0.002083]. Character fragments can still overlap.
- No shared character 2/3-gram. Retain 27917 pairs with at least one match for 3484 queries. Only 1621 queries from 28 users changed under permutation. MLP real minus permuted loss +0.000044 [−0.000197, +0.000285]. The 2401 queries with at least two events from 35 users gave +0.000390 [−0.001217, +0.001997]. Whole-word results cannot establish this stricter claim.

### Design and reproduction

Fit IDF on unique warm-family texts from other development folds. After NFKC, casefold and whitespace removal, use contiguous character bigrams and trigrams with whole strings for very short texts. Jac is set Jaccard. TF unit-normalizes raw counts times 1+ln((1+document count)/(1+document frequency)). Sample 400 first queries and random earlier events per training user, excluding missing history and same-family pairs. Fit Qwen by least squares on Jac, TF, their squares, interaction and intercept. LexFit denotes fitted values and Residual means Qwen minus fit. Held-out residual correlations with Jac and TF were −0.0347 and −0.0335. Blend averages Qwen and TF before readout. No answers enter similarity fitting.

Keep [AD42](unified.md#ad42) full-history six channels, live R, frozen gating and centering. Use 20 permutations per arm within first and repeat strata. Pool folds 2–4 and average seed metrics over 2041–2043. Adjust 95% user-clustered intervals per panel across 4 heads, 14 contrasts and 2 metrics. Correct 8 supplementary tests separately. The family subset overlaps. First Curve is 0.5 and only Instant is evaluated. No head retraining or production changes.

[Launcher](#archived-source), [similarity](#archived-source) (`ad43.py`), [scoring](#archived-source) (`score_ad43.py`), [coverage](#archived-source) (`ad43_subset.py`), [tests](#archived-source) (`check_ad43.py`), [full results](../../artifacts/text-pilot/ad43/results.json), [supplement](../../artifacts/text-pilot/ad43/subset.json). Entries give loss / AUC. RP, ZP and WP permute residuals, zero character overlap and zero whole-word overlap respectively.

### Bias

- Q 0.615112 / 0.682800
- Jac 0.619401 / 0.674689
- TF 0.619096 / 0.675321
- Residual 0.615835 / 0.681493
- Blend 0.616907 / 0.679288
- LexFit 0.619328 / 0.674877
- Off 0.620073 / 0.673978
- RP 0.620488 / 0.673291
- Zero 0.620143 / 0.673842
- ZP 0.620104 / 0.673994
- Word 0.618381 / 0.677477
- WP 0.621113 / 0.672607

### Affine

- Q 0.615884 / 0.682550
- Jac 0.619999 / 0.673086
- TF 0.619691 / 0.673812
- Residual 0.616612 / 0.681031
- Blend 0.617589 / 0.678535
- LexFit 0.619943 / 0.673334
- Off 0.619878 / 0.672536
- RP 0.621123 / 0.671346
- Zero 0.619949 / 0.672361
- ZP 0.619905 / 0.672536
- Word 0.618774 / 0.676108
- WP 0.621473 / 0.670477

### Linear

- Q 0.611530 / 0.691548
- Jac 0.615804 / 0.684023
- TF 0.615475 / 0.684634
- Residual 0.612271 / 0.690166
- Blend 0.613333 / 0.688387
- LexFit 0.615747 / 0.684205
- Off 0.615640 / 0.684627
- RP 0.616931 / 0.682224
- Zero 0.615728 / 0.684436
- ZP 0.615692 / 0.684527
- Word 0.613965 / 0.687186
- WP 0.616907 / 0.682390

### MLP

- Q 0.609073 / 0.694982
- Jac 0.613442 / 0.687135
- TF 0.613110 / 0.687701
- Residual 0.609809 / 0.693679
- Blend 0.610916 / 0.691639
- LexFit 0.613372 / 0.687299
- Off 0.613210 / 0.687510
- RP 0.614537 / 0.685413
- Zero 0.613288 / 0.687380
- ZP 0.613244 / 0.687466
- Word 0.611511 / 0.690413
- WP 0.614511 / 0.685528

Three concurrent single-threaded CPU processes replayed and extracted features for 35368 inputs in 55.111 process seconds at 641.8/s. Primary scoring took 5.593 s more. Maximum Qwen increment error 0.

Revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, git_dirty=true. [Source 1](../../artifacts/sources/experiment-sources/29e455f8ffbc394082dc55a92c2ccdfbb8266a17e5adca58fb3505dd29645bff/source.zip), [Source 2](../../artifacts/sources/experiment-sources/73afe0a5d7db2184b536b36df2318bc162dba5b87b447293c6af1c6f45fe30e3/source.zip), [Source 3](../../artifacts/sources/experiment-sources/77db6a3f3d821f892bd79424329856a698c396409984f64cb33942d001aec47e/source.zip)

<a id="ad44"></a>

## AD44 · First-encounter priors, backbone supervision, carryover to first review and association range

[Original evidence](../../artifacts/text-pilot/ad44/)

Use [AD40](unified.md#ad40) KARL outer folds 2, 3, 4 with 139 users, 21291 recorded first encounters and 3058 late cold-family repeats under the original protocol. Accuracy 60.48% and 78.61% respectively. Exclude bucket 1. No changes to production, scheduling or feature caches. Interpret only Instant at first encounter. Without prior card state Curve defaults to 0.5.

### Definitions

R denotes frozen release and J [AD33](unified.md#ad33) joint tuning. Use J batch seeds 2041, 2042, 2043 per outer fold, pool events across folds then average model metrics. Run deterministic R once. Preserve [AD17](dynamics.md#ad16) strictly earlier other-family history, Qwen cosine, live R, centered covariance, factor 64 and asinh, β=4/16 focus and equal weighting across six full-history first and repeat channels. Recompute all 24349 targets. Original release-gated increments matched AD40 with maximum error 0. Separately require AD17 QA error below 1e−6 during training.

Match users, events and seeds. Loss differences use first minus second, negative preferred. Correct user-clustered influence-function 95% intervals for contrasts and both LogLoss and AUC per experiment, doubling for two heads. Counts are 44 for pure priors, 18 for native first encounters, 3 for native repeats, 7 for carryover and 8 per panel for distance strata. Seeds and permutations add no users. Conditional intervals exclude retraining, selection and transfer errors.

### 1. First-encounter priors

Reuse [AD41](unified.md#ad41) three-way cross-fitting within each held-out user fold. Fit one global offset Δ by BCE on first encounters from the other two groups. Offset uses z−Δ. Online reads b=U/(4+V) before each first encounter to predict with z−Δ+b. After revealing y, accumulate y−p₀ in U and p₀(1−p₀) in V with p₀=sigmoid(z−Δ). No decay, current-answer leakage, repeat feedback or semantic residuals. Two scalars per user, zero new neural parameters and one fold-fitted parameter. Fix λ₀ at 4 without search.

Replace only the external confidence gate. Use calibrated p in α×4p(1−p)×six-channel mean with α of 1, 1.5, 2. OffsetE gates after global offset alone. Locked gates the online baseline with release probabilities. AD41 BiasE, LinearE and MLPE use original gates and add 1, 65 and 1057 parameters. Both gate and baseline may differ from AD41. Reuse [AD42](unified.md#ad42) permutations with 20 draws each. P separates first and repeat events, L further restricts to 16-event blocks and C matches whole cards by frequency. Fix each query's calibrated probability and average draw metrics.

On J, α=1 loss 0.612823 exceeded MLPE by 0.003750 [−0.004232, +0.011733]. Neither superiority nor equivalence is established. AUC 0.698570 rose at α=2 to 0.705809, above MLPE by 0.010827 [0.000621, 0.021033], while mean prediction reached 66.54%. Online bias at α=1 lowered OffsetE loss by only 0.000102 [−0.006003, +0.005798], limiting attribution to personalization. Against Online without semantics, α=1 reduced loss by 0.004691 [0.002109, 0.007273] and versus whole-card permutation by 0.005757 [0.003706, 0.007807]. Real pairing beat all permutation schemes on loss at all strengths for both R and J.

### 2. Native first-encounter supervision

Start A and B from identical release weights with AD33 users and warm-family sequences. Use batches of 4, truncation 64, three Adam epochs, backbone rate 0.00003, behavior and query projection rate 0.002 and clipping 1. Repeat labels per epoch were 8453, 8999, 9620 across folds. Retain mean repeat loss with head weights 0.25, 0.5, 0.25 and frozen corrections on Curve and Instant. Add 0.5 times mean first Instant BCE with its own denominator. Omit semantics in first training to measure alignment. A adds supervision alone. B also learns a first-only additive bias initialized at 0 with rate 0.03, recorded as −Δ. Update all backbone parameters for three fixed epochs without early stopping or holdout selection.

Raw A and B measure alignment. Locked uses release gating. E gates on the same model's first prediction with α=1. Card uses 20 frequency-matched whole-card permutations of E. Repeats retain AD33 release gating without the first bias. Shared updates may indirectly affect repeats. Compare with AD33 J held-out predictions. Nonsignificance cannot establish absence of harm.

#### Native fine-tuning results

The backbone has 334263 parameters. A adds none and lowers J's mean first prediction from 83.34% to 64.36%. B has 334264 parameters. Its added bias averaged -0.8906 over nine runs, range [-0.9388, -0.8130]. B predicted 61.52%, closer to observed 60.48%. New-gate semantics gave 63.65%, still high. BE lowered loss versus B by 0.006194 [0.003505, 0.008884], BCard by 0.006463 [0.004536, 0.008390] and AE by 0.006416 [0.002780, 0.010051]. BE's estimate 0.608037 was below AD41 MLPE by 0.001036 with difference interval [−0.008159, +0.006087]. Different training samples and update scopes prevent assigning the full effect to one scalar.

Repeat Instant losses increased in order J, B, A for every seed. AUC reversed. Versus J, A loss difference +0.003249 [−0.000091, +0.006589], AUC −0.001634 [−0.003287, +0.000018]. B loss difference +0.000826 [−0.000360, +0.002012], AUC −0.000552 [−0.001308, +0.000204]. Curve loss exceeded J by 0.002451 [0.000248, 0.004653] for A and 0.000358 [−0.000559, +0.001276] for B. The bias reduced shared-update costs without proving full protection. Prefer frozen J with a separate head for repeat preservation or B for joint training. Test lower first loss weights or restricted gradient scope at fixed bias structure.

### 3. Carryover to the first repeat

Count per card over complete user timelines. Among 3058 scored repeats, 1828 had n=1 (733, 606, 489 per fold) from 135 users with accuracy 78.94%. Actual gap quartiles were 2325.5, 95258, 430221.25 seconds. Base is J at the observed interval with current AD33 correction. Fit residual logistic regression per head over Base logits with L2 precision 4 on every coefficient. Cross-fit users and re-estimate the first offset on each training group. Read personal bias before writing. Use the first answer separately as known history at review.

Answer adds intercept and first answer (2 parameters). Prior adds calibrated first logit (3 parameters). Semantic substitutes the first logit including α=1 semantics (3 parameters). Split separates calibrated first logit and semantic increment (4 parameters). CardPerm permutes only first semantics at fitted Split inference while retaining the current review prior. Counts exclude the shared global first offset.

Curve fell from Base 0.390237 to Semantic 0.381564, difference −0.008672 [−0.016913, −0.000432]. Prior already achieved 0.380935. Split minus Prior was only +0.000003 and Split minus CardPerm −0.000032 [−0.000833, +0.000768]. Instant differences versus Prior and permutation were −0.000056 and −0.000109, both intervals including zero. Dedicated first-repeat calibration merits study. Independent semantic carryover remains unconfirmed. Evaluate observed intervals only without changing long-term state.

### 4. Association distance bands

Development training cosine median was about 0.34, P90 0.45–0.47, P99 0.57–0.59. Fix raw bands below 0.35, [0.35,0.47), [0.47,0.60) and at least 0.60. Use AD41 MLP for first encounters and AD33 J for repeats. Perturb one band at a time. P shuffles similarity 20 times within first and repeat strata in that band. D removes it and recomputes means, denominators and six channels. Keep other R values and backbone predictions fixed. Both diagnostics leave the primary baseline unchanged. Permutation tests fine pairing. Masking also changes counts and centering, so loss differences cannot be summed into contribution shares.

First loss increased significantly after permutation in each of the lowest three bands. The highest covered 22292/4209191 pairs. Masking raised loss by 0.000981 [0.000471, 0.001492], but only 2406 queries could change within-band increments under permutation and that contrast was inconclusive. For repeats, masking [0.47,0.60) raised loss by 0.001182 [0.000117, 0.002247]. No within-band permutation passed. Neither net interference at extreme similarity nor retaining only highest similarities is supported.

### Reproduction details

[Full pipeline](#archived-source), [backbone batch](#archived-source), [training](#archived-source) (`ad44_train.py`), [first priors](#archived-source) (`ad44.py`), [first repeat](#archived-source) (`ad44_carry.py`), [bands](#archived-source) (`ad44_bands.py`), [scoring](#archived-source) (`score_ad44.py`), [checks](#archived-source) (`check_ad44.py`). Reproduction requires AD17, AD32–33 and AD40–42 archives. Each process snapshots loaded sources. Check first read-before-write, user resets, full-sequence n=1 linkage, band masking, holdout label isolation and first-only Instant bias.

[First priors and permutations](../../artifacts/text-pilot/ad44/prior.json), [backbone results](../../artifacts/text-pilot/ad44/native.json), [first repeats and coefficients](../../artifacts/text-pilot/ad44/carry.json), [bands and coverage](../../artifacts/text-pilot/ad44/bands.json). Entries give LogLoss, AUC, mean prediction and Brier score. Suffixes 1, 15, 2 on R/J denote α=1, 1.5, 2. P, L, C identify permutations. P0–P3 and D0–D3 order bands from low to high.

#### prior / first, 21291 events

- Bias 0.620073 / 0.673978 / 0.605002 / 0.215507
- BiasE 0.615112 / 0.682800 / 0.617905 / 0.213209
- LinearE 0.611530 / 0.691548 / 0.613500 / 0.211433
- MLPE 0.609073 / 0.694982 / 0.615242 / 0.210466
- ROffset 0.633101 / 0.657856 / 0.604822 / 0.220736
- ROffsetE 0.625739 / 0.671519 / 0.626161 / 0.217376
- ROnline 0.623529 / 0.680585 / 0.632458 / 0.216416
- RLocked 0.619870 / 0.687679 / 0.644685 / 0.214773
- R1 0.619177 / 0.693027 / 0.651681 / 0.214449
- R1P 0.626968 / 0.679046 / 0.646513 / 0.217885
- R1L 0.625752 / 0.681238 / 0.646506 / 0.217355
- R1C 0.624806 / 0.683579 / 0.648479 / 0.216938
- R15 0.619350 / 0.697498 / 0.660781 / 0.214483
- R15P 0.630365 / 0.677035 / 0.653242 / 0.219316
- R15L 0.628614 / 0.680215 / 0.653195 / 0.218551
- R15C 0.627292 / 0.683737 / 0.656142 / 0.217970
- R2 0.620999 / 0.700590 / 0.669460 / 0.215098
- R2P 0.634835 / 0.674243 / 0.659726 / 0.221149
- R2L 0.632593 / 0.678349 / 0.659614 / 0.220166
- R2C 0.630956 / 0.682959 / 0.663519 / 0.219447
- JOffset 0.620073 / 0.673978 / 0.605002 / 0.215507
- JOffsetE 0.612926 / 0.689329 / 0.626512 / 0.212276
- JOnline 0.617514 / 0.685924 / 0.628028 / 0.214117
- JLocked 0.613777 / 0.693155 / 0.640277 / 0.212435
- J1 0.612823 / 0.698570 / 0.647429 / 0.211995
- J1P 0.620920 / 0.683960 / 0.642141 / 0.215588
- J1L 0.619737 / 0.686151 / 0.642094 / 0.215071
- J1C 0.618580 / 0.688850 / 0.644163 / 0.214547
- J15 0.612860 / 0.702915 / 0.656613 / 0.211976
- J15P 0.624326 / 0.681641 / 0.648894 / 0.217039
- J15L 0.622625 / 0.684837 / 0.648789 / 0.216293
- J15C 0.620987 / 0.688815 / 0.651879 / 0.215554
- J2 0.614395 / 0.705809 / 0.665372 / 0.212554
- J2P 0.628823 / 0.678530 / 0.655398 / 0.218903
- J2L 0.626644 / 0.682668 / 0.655213 / 0.217944
- J2C 0.624590 / 0.687816 / 0.659306 / 0.217020

#### carry / curve, 1828 events

- Base 0.390237 / 0.832483 / 0.784651 / 0.122453
- Answer 0.385278 / 0.835291 / 0.787226 / 0.122204
- Prior 0.380935 / 0.841165 / 0.791264 / 0.121011
- Semantic 0.381564 / 0.840347 / 0.791685 / 0.121265
- Split 0.380938 / 0.841210 / 0.791244 / 0.120991
- CardPerm 0.380970 / 0.841260 / 0.791284 / 0.121036

#### carry / instant, 1828 events

- Base 0.373445 / 0.846890 / 0.795708 / 0.118074
- Answer 0.373276 / 0.847324 / 0.788315 / 0.118354
- Prior 0.370025 / 0.851413 / 0.790397 / 0.117417
- Semantic 0.370495 / 0.850783 / 0.790773 / 0.117632
- Split 0.369969 / 0.851491 / 0.790411 / 0.117355
- CardPerm 0.370078 / 0.851373 / 0.790421 / 0.117439

#### bands / first, 21291 events

- Base 0.613210 / 0.687510 / 0.602639 / 0.212308
- Full 0.609073 / 0.694982 / 0.615242 / 0.210466
- P0 0.609560 / 0.694210 / 0.614666 / 0.210674
- D0 0.610538 / 0.692187 / 0.611234 / 0.211087
- P1 0.609397 / 0.694345 / 0.615166 / 0.210608
- D1 0.608750 / 0.695696 / 0.615519 / 0.210338
- P2 0.609241 / 0.694692 / 0.615211 / 0.210542
- D2 0.610169 / 0.693111 / 0.614911 / 0.210972
- P3 0.609129 / 0.694820 / 0.615227 / 0.210490
- D3 0.610054 / 0.693299 / 0.614825 / 0.210917

#### bands / repeat, 3058 events

- Base 0.369630 / 0.853699 / 0.784003 / 0.116668
- Full 0.366526 / 0.857125 / 0.794424 / 0.115403
- P0 0.366843 / 0.856792 / 0.794245 / 0.115534
- D0 0.368169 / 0.855526 / 0.793387 / 0.116130
- P1 0.366948 / 0.856787 / 0.794545 / 0.115594
- D1 0.366993 / 0.856499 / 0.794793 / 0.115557
- P2 0.366621 / 0.857014 / 0.794525 / 0.115460
- D2 0.367708 / 0.856293 / 0.794863 / 0.115959
- P3 0.366623 / 0.857002 / 0.794434 / 0.115463
- D3 0.366681 / 0.856895 / 0.794653 / 0.115468

#### native / first, 21291 events

- J 0.788949 / 0.673707 / 0.833399 / 0.269024
- BiasE 0.615112 / 0.682800 / 0.617905 / 0.213209
- LinearE 0.611530 / 0.691548 / 0.613500 / 0.211433
- MLPE 0.609073 / 0.694982 / 0.615242 / 0.210466
- Online 0.612823 / 0.698570 / 0.647429 / 0.211995
- A 0.617970 / 0.684534 / 0.643565 / 0.214159
- ALocked 0.615571 / 0.693421 / 0.656370 / 0.213066
- AE 0.614453 / 0.699130 / 0.664282 / 0.212596
- ACard 0.620460 / 0.687345 / 0.660769 / 0.215313
- B 0.614231 / 0.683092 / 0.615159 / 0.213003
- BLocked 0.610069 / 0.692092 / 0.628046 / 0.211081
- BE 0.608037 / 0.699044 / 0.636498 / 0.210228
- BCard 0.614500 / 0.686857 / 0.632793 / 0.213148

#### native / instant, 3058 events

- Joint 0.366526 / 0.857125 / 0.794424 / 0.115403
- A 0.369775 / 0.855491 / 0.766838 / 0.115881
- B 0.367352 / 0.856573 / 0.789869 / 0.115615

A loss / AUC for seeds 2041–2043 was 0.369813 / 0.855480, 0.369650 / 0.855577, 0.369861 / 0.855416.

B loss / AUC for seeds 2041–2043 was 0.367245 / 0.856653, 0.367249 / 0.856667, 0.367561 / 0.856400.

Joint loss / AUC for seeds 2041–2043 was 0.366555 / 0.857100, 0.366266 / 0.857338, 0.366757 / 0.856939.

#### native / curve, 3058 events

- Joint 0.378949 / 0.847564 / 0.778627 / 0.119021
- A 0.381400 / 0.846938 / 0.767565 / 0.119317
- B 0.379307 / 0.847789 / 0.776112 / 0.119031

A loss / AUC for seeds 2041–2043 was 0.381408 / 0.847041, 0.381136 / 0.847179, 0.381655 / 0.846594.

B loss / AUC for seeds 2041–2043 was 0.379172 / 0.847945, 0.379097 / 0.848012, 0.379652 / 0.847410.

Joint loss / AUC for seeds 2041–2043 was 0.378941 / 0.847758, 0.378607 / 0.847731, 0.379300 / 0.847202.

### Cost and version

CPU FP32, up to nine single-threaded training processes. Sum training process seconds rather than elapsed wall time.

A used 662634 presentations in 2794.138 training process seconds at 237.2/s, 2948.596 process seconds including preparation, saving and evaluation.

B used 662634 presentations in 2642.819 training process seconds at 250.7/s, 2788.559 process seconds including preparation, saving and evaluation.

Band replay took 142.436 process seconds. Priors, band scoring, carryover and native scoring took 5.464, 2.274, 1.031, 0.971 seconds respectively.

Revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, git_dirty=true. [Source 1](../../artifacts/sources/experiment-sources/128dd1e26fde398804106aca99f0e496c81fe3b1fafd9ab9940234949ba13a7f/source.zip), [Source 2](../../artifacts/sources/experiment-sources/3466b8dbca448efd2efafd96fed413912244ec2af9e3a6439498b1f70abaa3ad/source.zip), [Source 3](../../artifacts/sources/experiment-sources/3ce37c465af3d9a040a19408e0fe94866f8765cb4155d0be9b9e0f43d5f2b2bd/source.zip), [Source 4](../../artifacts/sources/experiment-sources/69a347d35229950723efefe461d5ab945e3bb245c1ed9e0f6312530e094b9fb7/source.zip), [Source 5](../../artifacts/sources/experiment-sources/8f10d871e845c9dca6aad632de7b7b8906eaa97ccbc7b2d95e0baee1ea566494/source.zip), [Source 6](../../artifacts/sources/experiment-sources/ab40136c8b8740e050769de3ccf70bf18bf529218895e62e9aeb1cb34b9becf3/source.zip), [Source 7](../../artifacts/sources/experiment-sources/c8ea1a20f0462e90c2cd59707c76e5e2cb33cbbabe0c5b056d0d9d7113438610/source.zip)

<a id="ad45"></a>

## AD45 · Controlling first-encounter gradients in a single-bias model

[Original evidence](../../artifacts/text-pilot/ad45/)

Retain [AD44](unified.md#ad44) KARL's 139 users, 21291 first targets and 3058 late cold-family repeats. Require unrounded pooled Instant LogLoss ≤0.609100 for first encounters and ≤0.366500 for repeats. AD33's 0.366526 reference slightly exceeds the repeat threshold. No post hoc tolerance.

### Conclusion

All 45 new runs completed. No arm met both thresholds. Head alone met the repeat criterion with first loss 0.612282. Only PC among new methods met the first criterion. Repeat loss 0.366932 exceeded threshold by 0.000432. PC had the best repeat estimate among first-qualified methods. For repeat preservation retain J and the separate AD41 first head without replacing production.

PC projected 609 of 1143 updates (53.3%) with 106 global clips. Versus B, repeat Instant loss difference −0.0004200 [−0.0008376, −0.0000024], AUC +0.0002500 [+0.0000302, +0.0004697], Curve loss −0.0003413 [−0.0006101, −0.0000726]. First loss cost +0.0004358 [+0.0001562, +0.0007155]. PC minus J repeat loss +0.0004057 [−0.0005700, +0.0013814] does not establish preservation. Head minus J loss −0.0000593 [−0.0008659, +0.0007473] also shows that passing the threshold cannot establish superiority.

Disabling first semantics on PC raised loss by 0.006109 [0.003467, 0.008751], demonstrating gains at identical weights. Next test a first shared-gradient budget relative to repeat norm while retaining full bias gradient and PC as control. Untested at this stage.

### Training and gradients

Add only a first Instant intercept to the 334263-parameter backbone for 334264 total. Match release initialization and start bias at 0. Outer folds 2, 3, 4 use warm-family sequences of 22941, 24115, 26570 positions including 8453, 8999, 9620 repeats, with the rest first responses. Per seed use 123, 123, 135 updates in three epochs. Batches of 4, truncation 64, CPU FP32 and up to 9 concurrent single-threaded jobs. Adam rates for backbone, input and Query-Curve projections, and bias are 0.00003, 0.002, 0.03 respectively. Batch-order seeds 2041, 2042, 2043. No early stopping or target-user selection.

Keep AD33 repeat weights 0.25, 0.5, 0.25 normalized by batch repeat count. During training only repeats receive original gated semantics. First supervision uses raw Instant plus intercept. At scoring follow AD44 BE with calibrated 4p(1−p) and α=1 on first encounters and frozen release gating on repeats. Keep all six full-history channels, Qwen, centering and R. Compare AD33 J, AD44 single-bias B and AD41 fixed-semantic MLP. Report first and repeat separately and keep both repeat heads distinct.

- W25 and W10 multiply mean batch first BCE by 0.25 and 0.1 respectively. Other candidates and B use 0.5.
- Head routes first gradients only to head_p, p_linear and the bias. Top also opens prehead_norm and the last three execution blocks (3,2), (4,2), (1,3). Repeat gradients always update the full backbone.
- PC accumulates first gradient g and repeat gradient r over complete user batches. For a negative shared dot product replace g on shared parameters only with g−(g·r)/(r·r)r. Keep repeat, first-only bias and Curve-specific gradients unchanged. Projection precedes global clipping and Adam, so actual updates need not be orthogonal to repeats.

Instant already supplies zero first gradients to parameters exclusive to gru, head_w and query_curve. Blocking those alone matches B. Head additionally protects shared representations. Global norm clipping at 1 and the shared Instant head still allow indirect effects. Check gradients before clipping.

### Statistics and reproduction

Pool folds and average seed metrics without probability ensembling. Compare each first candidate with B, MLP and itself without semantics. Correct user-clustered intervals for 15 pairs × 2 metrics. Repeat comparisons against J and B cover 10 pairs × both heads × 2 metrics. Conditional 95% intervals exclude development selection. Seeds and folds do not yield nine independent samples. Prespecified thresholds screen point estimates without testing equivalence.

[Batch script](#archived-source), [training](#archived-source) (`ad45.py`), [scoring](#archived-source) (`score_ad45.py`), [direction checks](#archived-source) (`check_ad45.py`), [scope checks](#archived-source) (`check_ad45_scope.py`), [folds, seeds and intervals](../../artifacts/text-pilot/ad45/results.json), [training log](../../artifacts/text-pilot/ad45/run.log). Match AD44 initialization, parameter counts, events, repeat labels and updates per fold and seed. Check scores against AD33 and AD44 loss and AUC archives.

### first, 21291 events

Entries show loss / AUC followed by pooled losses for seeds 2041, 2042, 2043. Raw disables first-encounter semantics.

- MLP 0.609073 / 0.694982 0.608882, 0.608360, 0.609977
- Linear 0.611530 / 0.691548 0.611618, 0.611685, 0.611287
- Bias 0.615112 / 0.682800 0.615305, 0.614433, 0.615599
- BRaw 0.614231 / 0.683092 0.614840, 0.613611, 0.614243
- B 0.608037 / 0.699044 0.609675, 0.606390, 0.608047
- W25Raw 0.615502 / 0.681208 0.615995, 0.614933, 0.615579
- W25 0.609307 / 0.696857 0.610621, 0.607903, 0.609398
- W10Raw 0.616857 / 0.679423 0.617209, 0.616427, 0.616936
- W10 0.610790 / 0.694855 0.611764, 0.609772, 0.610835
- HeadRaw 0.618048 / 0.677004 0.618368, 0.617235, 0.618541
- Head 0.612282 / 0.692973 0.613131, 0.611012, 0.612705
- TopRaw 0.617349 / 0.677772 0.617754, 0.616710, 0.617584
- Top 0.611484 / 0.693949 0.612490, 0.610352, 0.611609
- PCRaw 0.614582 / 0.682620 0.615194, 0.613930, 0.614622
- PC 0.608473 / 0.698486 0.610084, 0.606810, 0.608525

### instant, 3058 events

Entries show loss / AUC followed by pooled losses for seeds 2041, 2042, 2043. Raw disables first-encounter semantics.

- J 0.366526 / 0.857125 0.366555, 0.366266, 0.366757
- B 0.367352 / 0.856573 0.367245, 0.367249, 0.367561
- W25 0.367159 / 0.856610 0.367060, 0.367038, 0.367378
- W10 0.367035 / 0.856668 0.366973, 0.366844, 0.367287
- Head 0.366467 / 0.857102 0.366547, 0.366176, 0.366677
- Top 0.366617 / 0.857029 0.366689, 0.366350, 0.366812
- PC 0.366932 / 0.856823 0.366855, 0.366822, 0.367118

### curve, 3058 events

Entries show loss / AUC followed by pooled losses for seeds 2041, 2042, 2043. Raw disables first-encounter semantics.

- J 0.378949 / 0.847564 0.378941, 0.378607, 0.379300
- B 0.379307 / 0.847789 0.379172, 0.379097, 0.379652
- W25 0.379289 / 0.847568 0.379191, 0.379029, 0.379647
- W10 0.379249 / 0.847467 0.379190, 0.378953, 0.379604
- Head 0.379089 / 0.847344 0.379058, 0.378735, 0.379475
- Top 0.379377 / 0.847210 0.379326, 0.379070, 0.379735
- PC 0.378966 / 0.847894 0.378763, 0.378765, 0.379370

### Timing and sources

Sum three-epoch training time across nine processes. Throughput counts raw presentations. Report total time including preparation, saving and evaluation separately. PC and layer routing backpropagate both losses separately. Concurrency affects timing. After a NumPy boolean serialization failure, convert to Python booleans and rescore all original predictions.

- W25 covered 662634 presentations, trained in 2713.508 s, 244.2 presentations/s, 2859.958 s total.

- W10 covered 662634 presentations, trained in 2563.010 s, 258.5 presentations/s, 2705.470 s total.

- Head covered 662634 presentations, trained in 2531.549 s, 261.8 presentations/s, 2671.881 s total.

- Top covered 662634 presentations, trained in 2987.002 s, 221.8 presentations/s, 3131.366 s total.

- PC covered 662634 presentations, trained in 3961.841 s, 167.3 presentations/s, 4079.008 s total.

Scoring took another 0.609 s. Revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, git_dirty=true. [Source 1](../../artifacts/sources/experiment-sources/084eed769cb69ddd2b50ce906f0064204dfef2fbaab5696f7f94957b1babbc00/source.zip), [Source 2](../../artifacts/sources/experiment-sources/4107da36c3f4ef461d3658c109002c81ea8b877c26335b00d97952b5258c5673/source.zip), [Source 3](../../artifacts/sources/experiment-sources/c441c7d040fc47ab3d4869be63a88676cbad4ec395dedc1e3157fc5a45587b4e/source.zip)

<a id="ad46"></a>

## AD46 · Shared gradient budget for first encounters

[Original evidence](../../artifacts/text-pilot/ad46/)

2026-12-07. KARL 139 users, 21291 first encounters, 3058 repeats. Bucket 1 remained sealed. All four budgets met the first threshold 0.609100 and missed repeat Instant 0.366500 using unrounded values. Retain the original repeat path and take R50 forward for unified-model studies.

### Method

Reuse [AD45 PC](unified.md#ad45) across folds 2–4 × seeds 2041–2043 for 36 runs from release across four budgets. CPU FP32 with up to 9 single-threaded jobs. Batches of 4 users, truncation 64, 3 Adam epochs. Backbone, hash_projection/query_curve and bias rates 0.00003, 0.002, 0.03. Repeat weights 0.25/0.5/0.25, first weight 0.5. Total 334264 parameters including one new first bias. Lock E, add 4p(1−p)E only at evaluation for first encounters and retain repeat corrections.

Project conflicting components out of first shared gradients and cap the remaining norm at ρ times the repeat shared norm. Exclude the first bias from projection and budgeting. Apply global norm clipping at 1 after merging. This does not bound Adam steps. Historical command `bash scripts/text/run.sh ad46`. See [folds, seeds and paired statistics](../../artifacts/text-pilot/ad46/results.json).

### Summary

Each arm lists first Instant, repeat Instant and repeat Curve as LogLoss / AUC.

- Bias 0.615112 / 0.682800, —, —

- Linear 0.611530 / 0.691548, —, —

- MLP 0.609073 / 0.694982, —, —

- J —, 0.366526 / 0.857125, 0.378949 / 0.847564

- B 0.608037 / 0.699044, 0.367352 / 0.856573, 0.379307 / 0.847789

- PC 0.608473 / 0.698486, 0.366932 / 0.856823, 0.378966 / 0.847894

- R10 0.608189 / 0.699534, 0.366574 / 0.857106, 0.378964 / 0.847496

- R25 0.606577 / 0.701376, 0.366583 / 0.857068, 0.378919 / 0.847584

- R50 0.606205 / 0.702163, 0.366611 / 0.857042, 0.378881 / 0.847679

- R100 0.607430 / 0.702064, 0.366627 / 0.857049, 0.378844 / 0.847807

### Paired differences

User-clustered, seed-averaged 95% intervals with Bonferroni correction. Budget comparisons are exploratory. R50 improved first loss versus PC but the interval versus AD41 MLP included zero. R25 versus R10 repeat differences remain uncertain.

- first R50:PC LogLoss difference -0.0022676 [-0.0041563, -0.0003788]

- first R50:MLP LogLoss difference -0.0028678 [-0.0096612, +0.0039256]

- first R25:R10 LogLoss difference -0.0016119 [-0.0025996, -0.0006242]

- instant R25:R10 LogLoss difference +0.0000097 [-0.0001519, +0.0001713]

- instant R10:PC LogLoss difference -0.0003582 [-0.0012794, +0.0005631]

- instant R50:PC LogLoss difference -0.0003204 [-0.0009678, +0.0003270]

- instant R50:J LogLoss difference +0.0000853 [-0.0003977, +0.0005683]

### Run log

Maximum per-event QA error 0. Sum process time and count raw events for throughput.

- R10 trained in 4141.565 s, 160.0 presentations/s, 4284.974 s including preparation and evaluation. Budget capped in 1142/1143.

- R25 trained in 4043.966 s, 163.9 presentations/s, 4186.938 s including preparation and evaluation. Budget capped in 1065/1143.

- R100 trained in 3816.016 s, 173.6 presentations/s, 3927.826 s including preparation and evaluation. Budget capped in 538/1143.

- R50 trained in 4140.644 s, 160.0 presentations/s, 4277.666 s including preparation and evaluation. Budget capped in 843/1143.

Scoring took 0.546 s. Revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, git_dirty=true. [Source 1](../../artifacts/sources/experiment-sources/00bb6e2060456633fc30cc9ffcd2324731a85766e00337c6e5005eb7da52e613/source.zip), [Source 2](../../artifacts/sources/experiment-sources/c7839ad9aa2e72c3e57ce5da1d0b5135bf50df835e48fb4b2b1b34def45eedd2/source.zip), [Source 3](../../artifacts/sources/experiment-sources/cb014e7c65425b67c34927cef3305a844ae4a89f06c275ee63db26e3dad6f95a/source.zip)

<a id="ad47"></a>

## AD47 · Decreasing the shared gradient budget

[Original evidence](../../artifacts/text-pilot/ad47/)

2026-12-08. Development complete, uncommitted at run time. Both arms missed both thresholds, first ≤0.609100 and repeat Instant ≤0.366500. All three losses exceeded fixed R50. Retain [AD46](unified.md#ad46) as the fixed control and drop decreasing budgets.

KARL 139 users, 21291 first encounters, 3058 repeats, bucket 1 sealed. Folds 2–4, seeds 2041–2043. Per epoch 22941/24115/26570 raw events and 8453/8999/9620 repeats. CPU FP32, 9 processes, batches of 4, truncation 64, 3 Adam epochs with 123/123/135 steps overall. Start from release with 334264 parameters, AD46 step and locked semantics. First two budgets 0.5 and 0.25, final D10 0.1 and D0 0. All nine checkpoint pairs matched hashes and biases after epoch two. D0 removes the final first shared gradient but still updates bias and retains Adam momentum.

Historical command `bash scripts/text/run.sh ad47`. [Original scores](../../artifacts/text-pilot/ad47/results.json) and [training log](../../artifacts/text-pilot/ad47/run.log). Entries give LogLoss / AUC and first-minus-second differences with paired user-level Bonferroni-adjusted 95% intervals.

### First-encounter Instant

- R50 0.606205 / 0.702163
- D10 0.609534 / 0.697233
- D0 0.610206 / 0.695563
- D10:R50 loss difference +0.0033285 [+0.0013040, +0.0053529]
- D0:R50 loss difference +0.0040008 [+0.0017385, +0.0062631]
- D0:D10 loss difference +0.0006723 [+0.0003083, +0.0010364]

### Repeat Instant

- R50 0.366611 / 0.857042
- D10 0.366773 / 0.856892
- D0 0.366844 / 0.856817
- D10:R50 loss difference +0.0001614 [-0.0000208, +0.0003437]
- D0:R50 loss difference +0.0002332 [-0.0000044, +0.0004708]
- D0:D10 loss difference +0.0000718 [+0.0000068, +0.0001368]

### Repeat Curve

- R50 0.378881 / 0.847679
- D10 0.378987 / 0.847552
- D0 0.379042 / 0.847487
- D10:R50 loss difference +0.0001061 [-0.0000689, +0.0002811]
- D0:R50 loss difference +0.0001608 [-0.0000729, +0.0003944]
- D0:D10 loss difference +0.0000547 [-0.0000099, +0.0001192]

### Cumulative process time

- D0 trained in 5794.43 s, 114.4 presentations/s, 5923.38 s including preparation and evaluation.
- D10 trained in 5039.13 s, 131.5 presentations/s, 5277.94 s including preparation and evaluation.

Scoring took 1.001 s. Maximum QA error 0.0. Revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, git_dirty=true. [Source 1](../../artifacts/sources/experiment-sources/a2f05384e305a1da2f2aafc3ce0b86d5ae33d776972e30b3efbc7360353b4add/source.zip), [Source 2](../../artifacts/sources/experiment-sources/dd619c43ea7e8c1ecb081a69009d4e442bc3e5094d5f6f2255dcd4358fc95a89/source.zip)

<a id="ad48"></a>

## AD48 · Increasing the shared gradient budget

[Original evidence](../../artifacts/text-pilot/ad48/)

2026-12-08. KARL C passed first ≤0.609100 and repeat Instant ≤0.366500 over three folds and seeds with repeat margin 0.000011949. Only seed 2042 passed both. Adjusted repeat loss intervals versus fixed R50 and AD33 J crossed zero. End budget search and retain C as a development candidate. Bucket 1 remained sealed for this stage.

### Protocol

139 users, 21291 first encounters and 3058 repeats. Retain [AD46](unified.md#ad46) release weights, locked semantics, projection and Adam settings. One additional first bias gives 334264 parameters. Folds 2–4 have 22941/24115/26570 events and 8453/8999/9620 repeats per epoch. Seeds 2041–2043, CPU FP32, up to 9 processes, batch 4, truncation 64 and three epochs under each schedule with 123/123/135 total steps per seed by fold.

A uses 0.1 → 0.25 → 0.5, B0 uses 0 → 0.25 → 0.5, C uses 0.1 → 0.5 → 1. All nine A/C checkpoint hashes matched after epoch one. B0 excluded first shared gradients in epoch one while updating bias. Maximum QA error was zero. AD46 control losses and AUC matched within 1e-12.

Historical command `bash scripts/text/run.sh ad48`. Reuse 18 complete A and B0 runs and rerun 9 for C. [Original logs](../../artifacts/text-pilot/ad48/restart.log), [additional runs](../../artifacts/text-pilot/ad48/finish.log), [full scoring](../../artifacts/text-pilot/ad48/results.json).

### LogLoss / AUC

Order is first Instant, repeat Instant and repeat Curve.

- R10 0.608189 / 0.699534, 0.366574 / 0.857106, 0.378964 / 0.847496
- R50 0.606205 / 0.702163, 0.366611 / 0.857042, 0.378881 / 0.847679
- A 0.606519 / 0.700997, 0.366533 / 0.857143, 0.378931 / 0.847540
- B0 0.606611 / 0.700450, 0.366547 / 0.857146, 0.378928 / 0.847575
- C 0.606251 / 0.701233, 0.366488 / 0.857172, 0.378879 / 0.847610

### Arm C LogLoss by seed in the same order

- 2041 0.61048126, 0.36653526, 0.37886086
- 2042 0.60396481, 0.36622548, 0.37853892
- 2043 0.60430683, 0.36670341, 0.37923778

### Paired user loss differences with Bonferroni-adjusted 95% intervals

- first C minus R50 +0.00004564 [-0.00102659, +0.00111786]
- first C minus A -0.00026768 [-0.00065311, +0.00011776]
- first C minus MLP -0.00282214 [-0.00925606, +0.00361178]
- instant C minus R50 -0.00012325 [-0.00030582, +0.00005933]
- instant C minus A -0.00004513 [-0.00014876, +0.00005850]
- instant C minus J -0.00003793 [-0.00041631, +0.00034046]
- curve C minus R50 -0.00000191 [-0.00022515, +0.00022132]
- curve C minus A -0.00005140 [-0.00014595, +0.00004315]
- curve C minus J -0.00006985 [-0.00042843, +0.00028873]

### Cumulative process time for complete runs only

- A trained in 7745.49 s, 85.6 presentations/s, 8096.08 s including preparation and evaluation.
- B0 trained in 5662.50 s, 117.0 presentations/s, 5846.66 s including preparation and evaluation.
- C trained in 4651.39 s, 142.5 presentations/s, 4772.52 s including preparation and evaluation.

Scoring took 0.811 s. Revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, git_dirty=true. [Source 1](../../artifacts/sources/experiment-sources/1660dc3ddd0206ef24497e0b07329f38a73567532d3303b3417b9fc7df5ac575/source.zip)

<a id="ad49"></a>

## AD49 · Frozen evaluation of AD48 C on KARL bucket 1

[Original evidence](../../artifacts/text-pilot/ad49/)

AD39 already evaluated repeats on bucket 1. This replication uses users independent of training but reuses the repeat panel. Keep AD39's 46 users and first 800 events per user. First encounters are the first recorded card IDs. Repeats use the original 878 late cold-family targets. All users had eligible repeats, limiting first-encounter conclusions to that population. First items may overlap development. Repeat error was 30.4% versus 21.4% in development. Both thresholds were development screens.

First semantic gains replicated within the same model. C had slightly higher loss than fixed R50 on all three outcomes with adjusted intervals spanning zero. Retain first semantics. Increasing budgets remain unproven. Repeat differences versus Joint establish neither preservation nor superiority.

### Protocol

Freeze nine checkpoints each for AD48 C and AD46 R50 from folds 2–4 × seeds 2041–2043. Average individual model metrics. CPU FP32, single thread, batch 8, block 64, training updates 0. Reuse AD39 Joint and release references. Verify exclusion of development users, Qwen hashes, repeat user and label order. Maximum prediction error for release with and without semantics was zero. First history follows AD40 with calibrated probability gating. Repeats use release gating. CRaw disables semantic correction only at inference, retaining first bias and training effects. Cluster by user and apply separate Bonferroni corrections for first and repeat panels, including both repeat heads.

### First-encounter Instant(6566 events)

- C LogLoss 0.638837, AUC 0.654961
- R50 LogLoss 0.638418, AUC 0.655447
- CRaw LogLoss 0.647639, AUC 0.625519
- Base LogLoss 0.852868, AUC 0.603546
- Post LogLoss 0.863239, AUC 0.617090

LogLoss for C in seed order was 0.643520, 0.636030, 0.636960.

- C minus R50, loss difference +0.0004188, 95% CI [-0.0009523, +0.0017899]
- C minus CRaw, loss difference -0.0088025, 95% CI [-0.0134427, -0.0041623]
- C minus Base, loss difference -0.2140308, 95% CI [-0.2620279, -0.1660338]
- C minus Post, loss difference -0.2244023, 95% CI [-0.2735144, -0.1752901]

### Repeat Instant(878 events)

- C LogLoss 0.455984, AUC 0.835788
- R50 LogLoss 0.455737, AUC 0.835972
- CRaw LogLoss 0.457328, AUC 0.830694
- Base LogLoss 0.457356, AUC 0.827961
- Post LogLoss 0.454199, AUC 0.833569
- Joint LogLoss 0.456324, AUC 0.835732

LogLoss for C in seed order was 0.455801, 0.456021, 0.456129.

- C minus R50, loss difference +0.0002466, 95% CI [-0.0002200, +0.0007133]
- C minus CRaw, loss difference -0.0013447, 95% CI [-0.0097882, +0.0070989]
- C minus Base, loss difference -0.0013724, 95% CI [-0.0173470, +0.0146022]
- C minus Post, loss difference +0.0017848, 95% CI [-0.0088341, +0.0124038]
- C minus Joint, loss difference -0.0003399, 95% CI [-0.0009198, +0.0002400]

### Repeat Curve(878 events)

- C LogLoss 0.474778, AUC 0.820647
- R50 LogLoss 0.474595, AUC 0.820757
- CRaw LogLoss 0.475213, AUC 0.814662
- Base LogLoss 0.476011, AUC 0.817025
- Post LogLoss 0.474474, AUC 0.822542
- Joint LogLoss 0.474685, AUC 0.820941

LogLoss for C in seed order was 0.474530, 0.474534, 0.475270.

- C minus R50, loss difference +0.0001829, 95% CI [-0.0001641, +0.0005299]
- C minus CRaw, loss difference -0.0004346, 95% CI [-0.0099102, +0.0090409]
- C minus Base, loss difference -0.0012332, 95% CI [-0.0161145, +0.0136481]
- C minus Post, loss difference +0.0003042, 95% CI [-0.0108438, +0.0114522]
- C minus Joint, loss difference +0.0000932, 95% CI [-0.0002613, +0.0004476]

Run `data/text-data/mps-env/bin/python -m scripts.text.ad49`. Preparation, inference, saving predictions and scoring took 174.516 s. Revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, git_dirty=True. [Source](../../artifacts/sources/experiment-sources/3c67856be8d84c2b4c903f50aff104d7fb73a552617d3fd50824c590c7337ac9/source.zip), [scores and model hashes](../../artifacts/text-pilot/ad49/results.json), [predictions](../../artifacts/text-pilot/ad49/pred.npz)
