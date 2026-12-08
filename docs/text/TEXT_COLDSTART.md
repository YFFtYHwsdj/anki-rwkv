# KARL first-presentation screen

## Design locked before scoring

Secondary, exploratory follow-up to [TXT02](TEXT_DECISION_PROTOCOL.md), not an independent confirmation: can current card content predict a learner's first logged binary response on an unseen family, where the two-head upstream has no prior learner-card update and emits neither prediction? The lead contrast is the fixed, direct pretrained MiniLM representation versus history alone, not whichever arm wins. A predictive signal would not measure learning gain, forgetting, or a scheduler's value.

- Reuse TXT02 exactly for the user split, first 800 chronological presentations per user, and `text_decision.families()` over all capped, permitted content (including repeats and aliases). Use only release user IDs to select users: exclude 38, never read reserve bucket 1 into the experiment, train on residues 2/3/4, test on 0. Family key modulo 3 equal to 0 is held out. The unsupervised split sees permitted content, not responses. This is within-user chronological replay, not a global calendar split.
- Take the first occurrence of each learner-card pair only. Fit on training users' non-held-out firsts, all positions; test only positions `i >= len(prefix)//2`. Main group: held-out families. Known-item group: exact card IDs represented in training labels. Do not pool these groups or add untrained cards from non-held-out families. Record users, cards, families, labels and failures. No selection by response.
- Audit logged firsts against `is_new_fact` and the source prior learner-card total. Repeat the entire fit and both comparisons requiring `is_new_fact == True` and no evidence of prior presentations (count zero or missing); report missing counts separately, and recompute known-card membership from that fit. Non-new, positive-count, or missing-flag firsts are not treated as confirmed new. Even agreement cannot exclude exposure outside KARL.
- History-only logistic classifier, not RWKV: intercept, `log1p` prior presentation counts for this learner and this learner/deck, and their log success odds with one pseudo-success and one pseudo-failure each. Compute from chronological prior events including repeats, never the current label, answer time, source aggregate rates, deck identity or future events. For training users, exclude held-out-family events even from history updates. For test users, prior observed outcomes are available online; no test outcome updates any fitted parameter or item estimate.
- Same float64, zero-offset, mean binary log loss and existing `text_pilot.fit` (L2 0.02 except intercept) for history and history plus each representation: 64 signed sketch bits or pinned norm-8 MiniLM via `text_semantic_pilot.embed` on CPU, direct access as an offline oracle only. No student, sweep, early stopping on test, thresholds optimized by outcome, or extra encoder. Identity-only probability: `(training first successes for card + 10*p)/(training firsts for card + 10)`, `p` the training first success fraction. Unseen IDs back off to `p`. Also compare text directly against identity on known cards; identity has no learner covariates.
- Use `text_decision.summarize` for equal-user and label-weighted natural-log loss differences (arm minus reference; negative favors arm). Percentile paired 95% intervals for both: resample nonempty test users with replacement 5,000 times, seed 2026; recompute the ratio of summed differences to summed labels for the weighted interval. Conditional on one fitted model and family split; no independent family or training resampling. Report no result for empty groups. Call the lead contrast promising only with equal-user improvement of at least 0.002 nats, equal-user interval wholly below zero and favorable label-weighted direction; check source-new sensitivity before interpreting as first-ever. Descriptive only, no multiplicity adjustment or promotion. Do not open reserve regardless of result.
- Export aggregate metrics, cohort counts, software/input identity, protocol and source provenance only. No text, IDs, individual results, representations or coefficients. One bounded CPU run in the local NumPy 1.26 semantic environment.

## Findings

**Unseen-family transfer remains inconclusive.** Adding MiniLM lowered equal-user log loss from 0.63074 to 0.61319, but its paired interval includes zero. The magnitude and weighted direction met the predeclared criteria; the uncertainty criterion did not. The 64-bit sketch did not reproduce the favorable point estimate. The strongest narrower observation is for cards new to the learner but seen by the training cohort: MiniLM improved on the same history classifier there. This does not isolate semantic transfer from learning about recurring items or topics.

Coverage: 51,751 capped presentations from 424 permitted users. Training had 16,243 firsts (6,443 failures) from 320 users, 6,126 cards, 5,963 families. Of 99 test users, 88 contributed held-out-family firsts (1,176 labels, 577 failures, 943 cards in 943 families); 84 contributed known-item firsts (1,898 labels, 762 failures, 1,383 cards in 1,383 families). The groups are disjoint by card, not necessarily by learner. No outcomes or content from the 118 reserve users or learner 38 were evaluated or used for fitting, history or family construction.

**Was the card new?** All 33,451 first logged learner-card pairs in the permitted prefixes had both `is_new_fact=True` and `usercard_n_study_total=0`. Neither field was missing on any first. No false firsts were found, so imposing the source-new restriction removed zero rows; the refit and all metrics were identical. This establishes first presentation as recorded by KARL, not that the person had never learned the fact elsewhere.

Deltas below are nats per first response, arm minus reference, with paired 95% user-bootstrap intervals. Negative is better. The two columns answer different questions: a randomly weighted learner versus a randomly weighted presentation.

| Test group and contrast | Equal-user delta [95% interval] | Label-weighted delta [95% interval] |
|---|---:|---:|
| Held-out family: MiniLM + history vs history | -0.01754 [-0.04048, +0.00635] | -0.00903 [-0.02325, +0.00616] |
| Held-out family: sketch + history vs history | +0.00724 [-0.00528, +0.02066] | +0.00201 [-0.00435, +0.00843] |
| Held-out family: identity only vs history | +0.08902 [+0.04062, +0.13848] | +0.09998 [+0.03599, +0.19882] |
| Known item: MiniLM + history vs history | -0.02496 [-0.04580, -0.00346] | -0.02631 [-0.03869, -0.01468] |
| Known item: sketch + history vs history | -0.00775 [-0.01642, +0.00096] | -0.00517 [-0.01094, +0.00013] |
| Known item: identity only vs history | -0.00084 [-0.05292, +0.05181] | +0.02406 [-0.02961, +0.09228] |
| Known item: MiniLM + history vs identity only | -0.02412 [-0.07646, +0.02951] | -0.05037 [-0.11574, +0.00258] |
| Known item: sketch + history vs identity only | -0.00691 [-0.05769, +0.04306] | -0.02922 [-0.09694, +0.02376] |

The unseen-card identity estimate is necessarily a constant. On known cards, both text-plus-history models had lower point losses than identity alone, but neither direct contrast excluded zero. There was no history-plus-identity arm, so this does not establish that text adds information beyond learner history and item difficulty together. The offline oracle is not a deployment recommendation. No scheduling policy was changed, and these first-response losses measure neither forgetting nor learning gain.

## Evidence

[Aggregate JSON](../../artifacts/text-pilot/karl-coldstart.json) and [runner](#archived-source) (`text_coldstart_screen.py`). The JSON embeds the source ZIP, including the pre-results version of this design, with manifest fingerprint `c7f946834a3bbfa22ec1f27409733a08118fe41151cc4114220db32bba15fa65`. Captured at `2026-12-06T14:38:48Z`, base commit `ce093612ecf1b232ace6c7c46cd8abb8630e9fc5`, dirty/uncommitted. Shard and local teacher asset SHA-256 hashes, versions, fit steps, absolute losses and cohort counts are in the JSON. Elapsed 29.45 s from before source capture through aggregation, excluding interpreter startup and final serialization; arm64 CPU, Python 3.9.6, NumPy 1.26.4. No downloads, GPU, test-set tuning or reserve follow-up.

Command from the repository root (runner refuses to overwrite evidence):

```sh
/var/folders/f0/dh90nqcx6rsgf1558f91wmz40000gn/T/opencode/semantic-venv/bin/python -B -W error::RuntimeWarning -m scripts.text.text_coldstart_screen --output artifacts/text-pilot/karl-coldstart.json
```

## Post-hoc familiar-card comparison

Design fixed after seeing the findings above, before scoring the combined models. This is a secondary analysis on the same test users, not a new validation cohort. Use the original train and familiar-card masks without any outcome-based selection: all three arms train on the same non-held-out-family firsts and score the same latter-half familiar-card firsts. No held-out-family contrast, reserve, or tuning. The source-new mask was identical in the original fit; verify agreement rather than fit it twice.

Add the logit of the original smoothed item success probability to the original history design as one fitted covariate. For every training row, compute both card counts and the global smoothing mean from training firsts **excluding every row of its learner**. If no other learner saw the card, back off to that leave-learner-out mean. At test time compute both from all eligible training firsts only; freeze the item map and coefficients. Only the previously specified online history features consume a test learner's own past responses. Compare this combined baseline against adding norm-8 MiniLM or the 64 sketch bits, separately. Keep smoothing strength 10, fitting, loss and both 5,000-draw paired user intervals unchanged. No learned item or text features are exported.

Chronology matters for interpretation: section 5.4 of the [KARL paper](https://aclanthology.org/2024.emnlp-main.784.pdf) describes sorting study records chronologically for a 75/25 train/evaluation split. We do **not** reproduce that split. Our classifier and frozen item estimates can use other training learners' events later in calendar time than a given test event. This models an existing reference catalog, not what would have been available at every historical timestamp, nor a single learner's device with no catalog statistics.

### Post-hoc results

All three fits used 16,243 training firsts from 320 learners (6,443 failures; 6,126 cards). All three scored exactly the original 1,898 familiar-card firsts from 84 test learners (762 failures; 1,383 cards in 1,383 families; median 12.5 scored firsts per learner). Every training and scored first was source-new with zero prior learner-card studies. The original aggregate's training and familiar-card size records matched in every field. Synthetic checks verified the fallback on cards seen only by the excluded learner, invariance of that learner's training item features to flipping all their labels, and invariance of all item features to flipping test labels.

History plus item difficulty alone scored **0.57825** equal-user and **0.55539** label-weighted log loss. Deltas below are relative to that matched control, in nats per first response; negative favors adding text.

| Addition to history + item difficulty | Equal-user delta [paired 95% interval] | Label-weighted delta [paired 95% interval] |
|---|---:|---:|
| Direct MiniLM | -0.00255 [-0.01597, +0.01199] | -0.00848 [-0.01479, -0.00202] |
| 64-bit hash sketch | -0.00107 [-0.00653, +0.00420] | -0.00052 [-0.00411, +0.00293] |

**Local decision:** use history plus item difficulty as the default when a reference catalog is available. Compared with history alone, MiniLM's earlier equal-user delta was -0.02496; controlling for item difficulty leaves -0.00255 and an interval compatible with benefit or harm. The label-weighted advantage survives this control, so a local MiniLM prototype targeting average loss per presentation remains reasonable, but this post-hoc reused cohort does not justify enabling it for learners by default. No evidence here warrants adding the hash sketch. The comparison does not test unseen items, calendar-forward performance, an on-device implementation's cost, or learning gains. No reserve evaluation or further tuning was performed.

[New aggregate JSON](../../artifacts/text-pilot/karl-coldstart-combined-familiar.json), 25.37 s on CPU using the same local NumPy 1.26.4 environment. Reproduction: add `--combined-familiar` to the original command and use the new output path. The embedded snapshot includes the design of this addendum before the combined results (dirty base `ce093612ecf1b232ace6c7c46cd8abb8630e9fc5`, source fingerprint `1d0c87ff395fbc8951758f3058c9a9a2b9ce84c68d5e1aadb408d747ecaba19b`). The original aggregate was not overwritten; SHA-256 before and after: `951379e898d01b7f3aeffd673ac57d3f3833722ec5098a707c533ff34bfbc61b`.

<a id="archived-source"></a>

**Historical sources** · Run the scripts, commands and batch jobs on this page in a separate copy of the [complete archive](../../artifacts/sources/experiment-sources/9e90cd4efd0125d388fed2a46c811e5a6708832bd1708ef0ea2d08eceef35a03/source.zip) with the original `scripts/text/` layout. Each section and [experiment-sources](../../artifacts/sources/experiment-sources/) identify the original revision. See the [specification](SEMANTIC_ARCHITECTURE_SPEC.md) for current commands.
