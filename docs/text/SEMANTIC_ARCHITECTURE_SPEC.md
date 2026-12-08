# Associative memory and first encounters · Validation specification

**AD46 R50 is the frozen candidate.** Use the AD49 R50 results on the same user panel as the external benchmark. The fixed budget simplifies reproduction. Keep AD48 C as a comparator. This protocol covers offline prediction. Scheduling benefits and on-device deployment require separate tests. See the [TXT01–38 and AD09–49 index](../GPU_OPTIMIZATIONS.md).

## 1. Model and information available at query time

Start from the released Anki-RWKV small. The experimental backbone has 334,263 parameters including the behavior projection and auxiliary Query-Curve. One zero-initialized first-encounter intercept $b_0$ brings the total to **334,264**. The associative readout adds 0 parameters and uses frozen Qwen3-Embedding-8B Q4_K_M and release RWKV weights. The five state streams track card, deck, note, preset and user. KARL indexes cards and notes by card ID and shares the other three streams within each user. The first 12 of 42 behavior columns encode $\log(1+N)/4$ and accuracy separately for first encounters and repeats over the full history and the periods before and after the last same-card review. The remaining 30 columns are zero. [Backbone](../../scripts/text/text_long_model.py) · [Behavior inputs](../../scripts/text/batches.py) · [Parameters](unified.md#ad45)

Query before writing the answer. $n_t$ counts previous answers on the same card. $n_t=0$ denotes its first recorded encounter. Let $y_i\in\{0,1\}$ indicate a correct historical response. Use all events in the visible user prefix strictly before the query, excluding the target card and its family. KARL groups aliases and near duplicates. The additional same-note exclusion for real Anki data awaits validation. Simultaneous events cannot enter each other's semantic history. Encode each card independently and cache its unit vector. Use only similarity $s_i=\langle q_t,q_i\rangle$, without absolute vectors or Top-K retrieval.

## 2. Frozen associative features and outputs

Retain the power-law mixture. For card $c$, read the parameters from its state after the latest available response $j$. Let $u=T_t-T_j$ in seconds.

$$
R_c(t)=\sum_k w_{jk}(1+u/S_{jk})^{-d_{jk}},\quad
w=\operatorname{softmax}(a),\quad S=\exp(\operatorname{clip}(b))+\epsilon_S,\quad d=\exp(\operatorname{clip}(h)).
$$

Keep release clipping and numerical constants. Historical weights $R_i=R_{c_i}(t)$ come from the **frozen release model**. All eligible events for a card share the current value from its latest state and count separately. The target's base Curve uses the fine-tuned backbone with its minimum interval and probability safeguards. The base Instant probability is $1-P(\mathrm{Again})$. [Historical curves](../../scripts/text/association.py) · [AD18](dynamics.md#ad18)

Use the full-history subset of AD17 QA. Group each event by its status at the time, $g\in\{F,R\}$ for first encounter and repeat. For each group use its count $N_g$ and arithmetic means $\bar s_g,\bar y_g$. Define $v_i=R_i(y_i-\bar y_g)$. Fill all three channels of an empty group with zeros.

$$
M_g=\operatorname{asinh}\!\left(\frac{64}{N_g}\sum_{i\in g}(s_i-\bar s_g)v_i\right),\qquad
F_{g,\beta}=4\frac{\sum_{i\in g}\exp[\beta(s_i-1)]v_i}{\max(10^{-30},\sum_{i\in g}\exp[\beta(s_i-1)])},\quad \beta\in\{4,16\}.
$$

$E_t=(M_{F},M_{R},F_{F,4},F_{R,4},F_{F,16},F_{R,16})$, $e_t=\sum_{k=1}^{6}E_{t,k}/6$. Only the main channel uses the factor of 64 and asinh. The normalized focus channels subtract the group accuracy baseline while retaining variation due to $R_i$. Equal similarities guarantee a zero only in the main channel. Use split index 0. [AD17](dynamics.md#ad17) · [Six-channel kernel](../../scripts/text/association.py) · [History replay](../../scripts/text/association.py)

Let $z_I,z_C$ denote the two base logits of the fine-tuned model and $p_I^{pub}$ the original frozen release Instant probability.

$$
z_B=z_I+\mathbf1[n_t=0]b_0,\quad
p_t=\begin{cases}\sigma(z_B)&n_t=0\\p_I^{pub}&n_t>0\end{cases},\qquad
\Delta_t=4p_t(1-p_t)e_t.
$$

$$
P_I=\sigma(z_B+\Delta_t),\qquad
P_C=\begin{cases}0.5&n_t=0\\\sigma(z_C+\Delta_t)&n_t>0.\end{cases}
$$

Score only Instant at first encounter. Both heads share the same increment on repeats. Return the base prediction directly when $e_t=0$, retaining the first-encounter intercept. Apply the semantic correction only to query outputs. Update state with the original response and leave the auxiliary Query-Curve unchanged. [AD31](unified.md#ad31) · [AD49 inference](../../scripts/text/ad49.py)

## 3. Joint training and reproduction

Average binary cross-entropy over valid events for each task within the batch. Include the frozen correction during repeat training. Train first encounters with the biased base logit alone and apply semantics at evaluation.

$$
L_r=0.25\,\mathrm{BCE}(P_C,y)+0.50\,\mathrm{BCE}(P_I,y)+0.25\,\mathrm{BCE}(P_Q,y),\quad
L_f=0.5\,\mathrm{BCE}(\sigma(z_B),y).
$$

$P_Q$ denotes the auxiliary Query-Curve. Accumulate gradients across truncated segments in each batch. Flatten the shared gradients into vectors $r=\nabla L_r,f=\nabla L_f$, then project in one direction and cap the norm.

$$
f_\perp=f-\min\!\left(0,\frac{f^\top r}{\max(\|r\|^2,10^{-30})}\right)r,\quad
g=r+f_\perp\min\!\left(1,\frac{0.5\|r\|}{\|f_\perp\|+10^{-12}}\right).
$$

Curve-only parameters receive only the repeat gradient. Apply the full first-encounter gradient to $b_0$. Clip the combined global norm to 1 before Adam. Learning rates are 0.00003 for the backbone, 0.002 for the behavior projection and Query-Curve, and 0.03 for the intercept. Use CPU FP32, 4 users per batch, 64-step truncation and 3 epochs. Run folds 2/3/4 with seeds 2041/2042/2043. [AD46 training](../../scripts/text/ad46.py) · [Scoring](../../scripts/text/score_ad46.py)

The commands below require the original fold caches, Qwen vectors and frozen weights. Maximum absolute error per prediction on the original AD17 QA panels must be $<10^{-6}$. Pool development folds before averaging seed metrics. Average metrics across nine models for bucket 1.

| R50 panel | First Instant LL / AUC | Repeat Instant LL / AUC | Repeat Curve LL / AUC |
|---|---|---|---|
| [AD46 development](unified.md#ad46), 139 users, 21,291 / 3,058 events | 0.606205 / 0.702163 | 0.366611 / 0.857042 | 0.378881 / 0.847679 |
| [AD49 bucket 1](unified.md#ad49), 46 users, 6,566 / 878 events | 0.638418 / 0.655447 | 0.455737 / 0.835972 | 0.474595 / 0.820757 |

Development thresholds are first LL ≤0.609100 and repeat LL ≤0.366500. R50 passed only the first. Bucket 1 users were independent of training, although [AD39](unified.md#ad39) already used the repeat panel. Its error rate was 30.4% versus 21.4% in development. Interpret paired differences within each panel.

## 4. Hypotheses and limits of the evidence

| Status | Hypothesis or variant | Evidence and next test |
|---|---|---|
| Supported | Semantic pairing adds predictive information beyond the controlled behavior statistics | [TXT38](covariance.md#txt38), [AD26](dynamics.md#ad26) and [AD42](unified.md#ad42) include paired controls. All four first-encounter heads improved against all three permutation schemes. Causal transfer remains unresolved. |
| Supported | Parameter-free readout and first-encounter calibration work together | [AD31](unified.md#ad31) KARL AllLin reduced Instant LL by 0.003353 versus permutation. [AD40](unified.md#ad40) through [AD44](unified.md#ad44) support separate first-encounter handling. In [AD49](unified.md#ad49) **arm C**, semantics reduced first LL from 0.647639 to 0.638837 with adjusted difference interval [−0.013443, −0.004162]. R50 lacks a direct on/off test on this panel. |
| Limited support | PC with a fixed budget limits repeat degradation | From [AD45](unified.md#ad45) PC to [AD46](unified.md#ad46) R50, repeat LL fell from 0.366932 to 0.366611. The interval crossed zero. Retain the constraint while testing for repeat degradation. |
| Excluded | Direct hash input, topic states, retrieval and character substitutes | [TXT01–06](../GPU_OPTIMIZATIONS.md), [retrieval](exploration.md#txt07), [matrix](exploration.md#txt09), [character features](exploration.md#txt12) and [AD43](unified.md#ad43) did not establish equivalence to Qwen. |
| Excluded | Uniform negative fan, cubic echo, static matrices, uncentered aggregation and separate response channels | [AD09–15](dynamics.md#ad09) lacked a stable cross-domain advantage. Retain covariance after [AD19](dynamics.md#ad19) through [AD21](dynamics.md#ad21). [AD22](dynamics.md#ad22) showed no aggregate gain from splitting responses on either head in either domain. |
| Excluded | User Time-Shift semantic gate and native matrix injection | [TXT13–14](exploration.md#txt13) found no Instant class flips across five gate settings. Real codes did not beat random codes. Keep native RWKV time shifting. [TXT15](exploration.md#txt15) tested learned reads and writes separately. |
| Excluded | Recent-history truncation, multiple time scales and extra reliability weighting | [TXT16](covariance.md#txt16) relational inputs evolved into [TXT17](covariance.md#txt17) within-group centering. [TXT21](covariance.md#txt21) failed to replicate the seven-day cutoff advantage. [TXT22](covariance.md#txt22) and [AD29](dynamics.md#ad29) found no consistent gain from complex windows or count weighting. |
| Excluded | Extra time modulation, learned gates, repeated saturation and online calibration in place of fine-tuning | [AD23](dynamics.md#ad23) through [AD30](dynamics.md#ad30), [AD35–36](unified.md#ad35), [AD37](unified.md#ad37) and [AD38](unified.md#ad38) found no stable advantage. |
| Excluded | Decreasing or increasing budgets | Both [AD47](unified.md#ad47) variants failed. [AD48 C](unified.md#ad48) passed in aggregate but only one seed passed both thresholds. All three AD49 losses were slightly higher than R50 with intervals crossing zero. |
| Pending | Multiple fields, four grades and cross-domain generalization in real Anki data | Verify fields, timestamps and note IDs in Anki Language Learning. Freeze text concatenation, binary Again mapping and user and family holdouts. Compare R50 on/off, within-group permutation and the original backbone. Report LL, AUC and paired user intervals separately for first encounters and repeats. [Language screen](TEXT_LANGUAGE_SCREEN.md) · [AD33](unified.md#ad33) · [AD34](unified.md#ad34) |
| Pending | Fraction of the Qwen gain retained by a small on-device encoder | Freeze weights and samples. Report (semantics-off LL − small-model LL) / (semantics-off LL − Qwen LL) by head. Report only absolute differences for nonpositive or near-zero denominators. Measure cache size, latency and memory. |
| Pending | Fewer reviews at fixed retention | Preregister retention, horizon and new-card flow. Compare cumulative reviews and achieved retention with intervals in closed-loop simulations on identical users. Recompute semantics as histories evolve, then validate with real scheduling. |

## 5. Reproduce from the repository root

Use `data/text-data/mps-env/bin/python`, local release weights and the [text-pilot cache](../../artifacts/text-pilot/). The [launcher](../../scripts/text/run.sh) defaults to checks. Scoring and replay checks write only to temporary directories.

- `bash scripts/text/run.sh check` runs the [core benchmarks](../../scripts/text/check_core.py) and [formula and history regressions](../../scripts/text/check_legacy.py).
- `bash scripts/text/run.sh ad17` compares 18 channels using the AD23 design matrix and independent AD26 cache. Load the historical readouts for three seeds and compare both heads prediction by prediction on the original AD17 KARL and XES panels. [QA reproduction](../../scripts/text/ad17_qa.py)
- `bash scripts/text/run.sh score` recomputes AD46 scores, adjusted intervals and thresholds. `bash scripts/text/run.sh ad46 /tmp/ad46-new` trains R50 in a fresh directory across three folds and three seeds and scores it alongside archived controls. For a single run use `data/text-data/mps-env/bin/python -m scripts.text.ad46 2 R50 2041 --output /tmp/ad46-single`.
- `bash scripts/text/run.sh ad49` replays the original AD39 panel using nine archived checkpoints each for AD46 R50 and AD48 C. Compare every prediction with AD49. AD48 C serves only as a frozen control.

Core modules cover [batching and behavior inputs](../../scripts/text/batches.py), [release weights](../../scripts/text/text_backbone.py), [Qwen encoding](../../scripts/text/qwen.py), [training alignment](../../scripts/text/training.py) and [statistics](../../scripts/text/metrics.py). See the [archive guide](README.md) for historical cache generation.

### Validation after consolidation

2026-12-08, revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5, git_dirty=true. Maximum per-prediction error was 0 for all six AD17 domain-fold combinations. All nine AD46 R50 retraining runs matched the archived parameters, biases, gradient diagnostics, predictions and aggregate scores. Training took 4808.972 process seconds for 662,634 presentations at 137.8 per process second, excluding preparation and evaluation. AD49 predictions matched individually. [Run sources](../../artifacts/sources/experiment-sources/92dde6ee70f8b7ec0db221d245e1a1b3f3314ab96898e7c0bcb72ad0462164f2/source.zip) · [Training log](../../artifacts/text-pilot/core-replay/training.log) · [Scores](../../artifacts/text-pilot/core-replay/results.json) · [Check log](../../artifacts/text-pilot/core-replay/checks.log)
