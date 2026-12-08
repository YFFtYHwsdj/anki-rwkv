# TXT01–15 · Text representations, retrieval and native state

<a id="archived-source"></a>

**Archived source** · The scripts, commands and batch files on this page refer to `scripts/text/` in the [full snapshot before consolidation](../../artifacts/sources/experiment-sources/9e90cd4efd0125d388fed2a46c811e5a6708832bd1708ef0ea2d08eceef35a03/source.zip). Use a separate copy with the original directory layout. For the exact revision of each run, see its section and [experiment-sources](../../artifacts/sources/experiment-sources/). The [unified specification](SEMANTIC_ARCHITECTURE_SPEC.md) lists current entry points.

These experiments range from hash injection and topic state to frozen semantic readouts. Samples and targets vary across rounds. Interpret each result against controls on the same panel.

## Contents

- [Text disclosure: do not collect a global sketch](#text-disclosure)
- [TXT01 · KARL text representations in the first real-data experiment](#txt01)
- [Semantic teacher pilot: KARL user 38](#text-semantic)
- [Text sketch v1](#text-sketch)
- [TXT02 · Is a product for everyone worthwhile?](#txt02)
- [TXT03: end-to-end SimHash fine-tuning on Apple M5](#txt03)
- [TXT04: change the text input, not the underlying sketch](#txt04)
- [TXT05: language embeddings as addresses into a learner's memory](#txt05)
- [TXT06 continuous cross-card state on KARL](#txt06)
- [TXT07 · Research only](#txt07)
- [TXT08 · Can surprising responses on related cards improve accuracy?](#txt08)
- [TXT09 · Semantic memory matrix](#txt09)
- [TXT10 · Do prediction errors need true semantic addresses?](#txt10)
- [TXT11 · Replication across user folds](#txt11)
- [TXT12 · Can lightweight similarity replace semantic addressing?](#txt12)
- [TXT13 and TXT14 · Reusing native hidden state](#txt13)
- [TXT15 · Learning feature reads and writes on frozen native state](#txt15)

## Experiment records

These records preserve the original samples, decision criteria, timing and statistical conventions.

<a id="text-disclosure"></a>

## Text disclosure: do not collect a global sketch

**Decision:** keep content features on the device. In two bounded catalogs of real flashcards, a 16-bit prefix alone distinguished most texts. Even four bits became highly distinguishing when accompanied by the proposed three statistics bytes. Coarse length bins disclosed much less in the broad catalogs, but were not innocuous once a small deck was known. This is a disclosure screen, not evidence that any feature improves recall or that a particular observer knows a learner's deck.

### What the observer knows

Suppose an observer already has the same edition of a shared deck or course catalog, knows how the field was selected and normalized, and sees one deterministic feature value. How many **distinct normalized texts** in that catalog have the same value? The calculation uses exact equality only, in memory. A singleton distinguishes content under those assumptions; it does not identify a learner, prove membership, recover an arbitrary string, or distinguish two copies of the same text. No actual third-party catalog possession is asserted. Access to an exact Anki note snapshot, including retained fields in order, is a particularly strong assumption; a public front alone may not suffice.

The closed-catalog screen includes every target in its candidate catalog. Its partial-catalog counterpart drops a fixed approximately one-quarter of distinct texts by hash, including all their copies. A unique match for an absent target is necessarily false. For an unknown real coverage fraction `c`, the probability of a **correct singleton** is `c * P(singleton | covered)`; the probability of a **false singleton** is `(1-c) * P(singleton | absent)`. Transferring either conditional rate requires comparable catalogs and missingness. We did not estimate deployment coverage. A private or edited text missing from the catalog cannot be exactly recovered by selecting a catalog entry, even when a feature matches. Conversely, auxiliary knowledge, near matches, repeated uploads and sequences could disclose more than this one-observation test.

### Local protocol

- **KARL:** full official train shard, revision `198aa632c0e8dca71c579f0647041d27d479a9e7`. Before reading any row data, inspect Parquet footer statistics. Accept only a group proven non-null with one common `user_id`, not `38`, and `int.from_bytes(SHA256(raw user ID UTF-8), 'big') % 5 != 1`. Skip all mixed or unproven groups, even if some learners would qualify. Read only card ID and text from the accepted groups. This used 26 of 124 groups, 26,000 eligible presentations and 6,616 distinct (card, released text) versions; the sample favors learners with long contiguous runs. No reserve content, reviews or outcomes were read. Select the lowest 2,048 version-key hashes, not the most popular cards.
- **Anki Language Learning:** full local cards, notes and reviews tables, revision `849d482dbf4691ec770158d26ae1fcd31616b1a7`. Select the lowest 2,048 learner-scoped card-key hashes before checking for text or reviews. Join on learner plus note ID and concatenate retained nonblank fields in release order, without rendering HTML. Count graded presentations (ratings 1 to 4, excluding types 4 and 5); never condition selection on recall. Zero-review cards remain candidates. No profiles or other collections. Snapshots may postdate reviews and are not historical rendered fronts.
- **Known small deck:** independently select up to 64 actual learner-scoped decks with 1 to 10 cards before exclusions, ordered by deck-key hash. Compute ambiguity separately inside each deck and pool counts, never publishing per-deck results. All seven qualifying decks contributed 37 cards, 28 eligible within-deck texts and 425 presentations. This is descriptive, not seven independent learner replicates. KARL's shared trivia catalog was not arbitrarily partitioned into simulated decks.
- For selection and the partial-catalog split, hash the runner's compact JSON encoding of the key with SHA-256; withhold texts whose first digest byte is divisible by four. Normalize exactly as [v1](exploration.md#text-sketch). Exclude blank/missing and over-8,192-code-point normalized fields rather than fingerprint a truncated version. The broad KARL catalog had 2,048 eligible entries, 2,011 distinct texts and 7,889 presentations. Anki had 1,672 eligible entries after 376 exclusions, 1,664 distinct texts and 10,617 presentations. Repeated reviews weight popularity, not catalog size. Two different source cards (or KARL versions) can share text even with a perfect text discriminator.
- Compare no feature, 4/8/16/64 leading wire bits alone, the three v1 bytes alone, and every prefix plus all three bytes. The coarse alternative sends only one of four normalized code-point length bins: 1-16, 17-64, 65-256, or longer. The optional entropy flag indicates whether empirical character Shannon entropy is at least 4 bits per code point; exact length, entropy and character counts are not outputs. The no-feature control assumes the observer still knows the candidate scope. An actual device-only implementation sends no per-card observation at all.

### Results

**Closed catalog.** Fractions below are percentages of distinct normalized texts with exactly one candidate text, reported as KARL / Anki. Prefix alone: 4 bits **0 / 0**; 8 bits **0.50 / 1.62**; 16 bits **91.94 / 80.53**; 64 bits **100 / 96.88**. Exact v1 statistics alone gave **30.48 / 63.04**. Appending those bytes to just four bits gave **87.57 / 84.86**; the full 11-byte payload gave **100 / 99.10**. Merely configuring a model to consume fewer bits does nothing for privacy if the full payload is retained.

**Ambiguity and skew.** Zero singletons does not mean zero information. Under uniform sampling of distinct texts, optimal one-guess accuracy is the number of occupied feature values divided by the number of texts. With eight bits it was **12.43 / 14.30%**. Under the much stronger assumption that the observer knows exact in-sample presentation frequencies, sum the largest review count in each bucket and divide by presentations: **28.43 / 44.00%**, versus **0.29 / 1.57%** without content. This is an oracle prior sensitivity test, not a fitted or held-out predictor of popularity. The artifact separately counts buckets containing a single source entry (`unique_cards`), singleton distinct texts and reviews involving singleton texts. None of these counts measures user identity.

**Coarse features and small decks.** Length and length-plus-entropy each produced **zero** broad-catalog singletons. Their oracle presentation-weighted one-guess rates were **0.81 / 4.50%** and **1.29 / 5.29%**, respectively. In known tiny Anki decks, even without a feature **2/28** texts were already singletons. Length alone raised that to **7/28**, four bits to **14/28**, and 16 bits to **28/28**. Uniform one-guess accuracy was **25%** from deck scope alone and **50%** with length. Entropy added no distinction in this small sample; it cannot improve privacy by being appended. The coarse bins are a lower-disclosure comparator, not an anonymous upload format.

**Partial catalog.** With 509 KARL and 416 broad Anki texts absent, the 16-bit covered singleton rates were **93.41 / 81.81%**. Of *absent* texts, **5.11 / 16.59%** still matched at least one catalog text, including **4.72 / 5.29%** with exactly one wrong candidate. At 64 bits the false-singleton rates were **0 / 0.72%**. With length alone all absent broad-catalog targets matched some bin but none gave a singleton. This deliberately text-disjoint test is not a measurement of edit drift, partial front/back knowledge or real public-deck overlap. The tiny-deck split had only three absent texts; its conditional rates cannot support a stable estimate.

### Evidence and use

[Shu et al., KARL (EMNLP 2024), Table 2](https://aclanthology.org/2024.emnlp-main.784.pdf) report unseen-card AUC **0.740** for the BERT variant versus **0.612** without BERT in their ablation. Their abstract separately reports 123,143 study logs and an online teaching-policy comparison based on 32 study paths from 27 users. These are trivia cards, richer representations and a specific policy; neither comparison tests a short deterministic sketch or establishes a benefit from transmitting one.

[Settles and Meeder, A Trainable Spaced Repetition Model for Language Learning (ACL 2016), sections 3-4 and Table 2](https://aclanthology.org/P16-1174.pdf) model half-life using practice history and optional lexeme-tag indicators. On historical Duolingo data, HLR with/without lexeme features had MAE **0.128 / 0.128** at reported precision and AUC **0.538 / 0.537**. This comparison is about word identity in a curriculum, not arbitrary card semantics, and its metrics are not directly comparable to KARL's. Together the papers motivate testing content on-device, not assuming an accuracy gain or causal effect on retention from disclosure.

Use only authorized local research copies under their actual terms; [source and consent notes](datasets.md#text-data) link the releases. KARL's study approval and research release are not permission to redistribute individual records. The Anki release describes opt-in sharing of retained material with possible exclusions and a separate profile consent; gated research access is not blanket permission to build identifiable services, reuse private fields or collect new telemetry. No redistribution of notes, stable features, row identifiers, matches, examples or per-learner/deck outputs. No external lookup with participant material, exploit, intrusion, model fit or scheduling intervention was used.

Prefer computing any useful scalar or richer representation transiently at prediction time on the device, with a no-text fallback and no payload in sync, diagnostics, crash reports, backups or model updates. Device access and local logs still merit protection. Do not enable even coarse collection by default. Reconsider only for a specified purpose with evidence of incremental utility over no content, a reason it cannot stay local, explicit informed opt-in separate from ordinary review sharing, minimal retention/deletion controls, rights review and re-evaluation under realistic auxiliary knowledge. This screen authorizes no collection.

### Reproduce

From the repository root with the pinned local releases described above: `python3 -B -m scripts.text.text_disclosure_screen --local-research`. The command acknowledges permitted research use, uses CPU only, and replaces the fixed [aggregate JSON](../../artifacts/text-pilot/disclosure.json). No per-record output or intermediate catalog is written. Each scope contains raw numerators: divide `unique_texts` and `uniform_top1_numerator` by `distinct_texts_within_catalogs`, review numerators by `included_reviews`, `outside_*` match counts by `outside_texts`, and `covered_singletons` by the remaining text count. For `unique_cards` the denominator is included entries, not distinct texts. Scopes overlap and should not be added together.

Run provenance: Python 3.9, PyArrow 21.0.0; base `ce093612ecf1b232ace6c7c46cd8abb8630e9fc5`, dirty/uncommitted. `capture_source()` ran before data access; [local source-only snapshot](../../artifacts/sources/experiment-sources/2dd79a147faae38a2887459cfaf62844a433270b3c6076f1b335930813aa9858/source.zip). The aggregate stores the full snapshot digest and runtime versions, not unrelated worktree filenames. The snapshot is for local reproducibility, not a data release.

<a id="txt01"></a>

## TXT01 · KARL text representations in the first real-data experiment

**Hold off on finalizing or deploying 64-bit collection.** Two future windows for one real user gave opposite prediction results. A 16-bit prefix already matched most texts in this closed candidate pool. Gains lacked the consistency to justify that risk. This single-user screen establishes neither upstream quality nor causal transfer.

### Comparisons

Replay the frozen [upstream small two-head weights](#archived-source) (`text_backbone.py`) event by event in NumPy. Fit separate logit residuals per head without changing upstream recurrent state or the default model. Text-free intercept calibration isolates gains from additional KARL labels versus text. The first 64 bits of card ID SHA-256 provide a matched-width identity control only. Collecting ID hashes is outside the proposal. All fits start at zero with matched labels, full batches, L2 coefficient 0.02 and convergence conditions. Iteration counts may differ. Use CPU, float32 backbone, float64 residuals, no random sampling and entity encoding seed 0.

Select long-history user `38` from [pinned KARL](datasets.md#text-data) and sort by UTC. The first 1,500 events have no timestamp ties. Fit on the first 900, with 569 scorable repeats including 419 successes. Window A covers the next 300 and B the following 300. For B, advance history through A responses in order without retraining. Map correct to Good and incorrect to Again, treating these as binary observations. First encounters update state without scoring. Cards unseen in training were absent from the training prefix but had already been reviewed by scoring time. These are distinct from zero-shot first responses.

Fix Curve’s correction vector at the previous card review and let only the frozen curve decay thereafter. Instant reads current card and history before answering. Use at most the preceding 16 events, excluding past events on the current card and allowing repeated other cards. Read only card ID, UTC time, text and post-response Boolean outcomes from KARL, excluding cumulative accuracy and current duration. The [authors’ implementation](https://github.com/Pinafore/fact-repetition/blob/HEAD/karl/retention_phase1/data.py) obtains text separately from answer labels. Event time only approximates presentation time. The export lacks per-edit history. Missing deck/note/preset links remain unresolved, so this reproduces neither the paper’s original model nor full-metadata Anki evaluation.

### Two screens

Binary log loss on repeat reviews appears in **Curve / Instant** order. Lower is better. With one user, user-averaged and label-weighted means coincide and between-user uncertainty cannot be estimated.

- **Window A had 204 labels, 22 errors and 18 labels from cards unseen in training.** Frozen baseline `0.320032 / 0.310760`, text-free calibration `0.313360 / 0.310776`, 64-bit hash `0.333104 / 0.328991`, random identity `0.331468 / 0.334061`. Hashing lowered training loss and raised future loss on both heads, consistent with overfitting but insufficient to establish the cause.
- **Information statistics, window A.** Adding v1 length, word count and lexical diversity to the hash gave `0.333171 / 0.329041`. Adding one byte for Shannon entropy of UTF-8 byte frequencies gave `0.333171 / 0.329042`. Divide entropy by 8 before quantization. This experimental sidecar sits outside the v1 wire format. Results apply only to this encoding, sample and unstandardized regularized readout. Entropy could still help elsewhere.
- **Cross-card history, window A.** Adding counts of other-card appearances and signed responses to the current hash gave `0.332040 / 0.328565`. Adding mean bit similarity between current and historical hashes and its response-sign-weighted counterpart gave `0.332047 / 0.328546`. All denominators are 16. Negative and positive responses use -1 and +1. No consistent gain emerged.
- **Window B had 193 labels, only 9 errors and 136 labels from cards unseen in training.** Frozen baseline `0.158130 / 0.143273`, text-free calibration `0.147065 / 0.139673`, 64-bit hash `0.138109 / 0.136357`, random identity `0.169985 / 0.163773`. Hashing beat calibration and identity controls here. Window A remains relevant. Failure rates and card composition differed across windows.
- **Window B after adjusting for the first screen.** Learn only two historical similarity coefficients to avoid fitting 64 independent bit weights. Matched text-free count control `0.147642 / 0.138815`, 8-bit similarity `0.147544 / 0.138594` and 64-bit `0.147560 / 0.138743`. Small changes cannot establish cross-card memory transfer or rule out scheduling and topic confounds.
- **Semantic assistance and full embeddings, window B.** Fit the hash-to-MiniLM mapping on 331 distinct training-prefix texts only. No cards went to external services. Continuous distilled student `0.138259 / 0.135118`, discrete distilled student `0.145383 / 0.142044` and full 384-dimensional teacher research control `0.141895 / 0.139141`. The continuous student uses the same hash inputs. On unseen training-excluded texts, its mean teacher cosine fell below the constant-mean baseline. A small single-head gain cannot establish semantic recovery or quantify a percentage of semantics retained. See the [separate experiment record](exploration.md#text-semantic).

### Collection risk

The [candidate protocol](exploration.md#text-sketch) uses 11 bytes for a complete present payload excluding schema identifiers and nullable overhead. The closed-pool diagnostic assumes an observer knows the 427 distinct candidate texts across the training prefix and window A. Draw targets uniformly and guess randomly among exact prefix matches. Expected top-1 equals distinct fingerprints divided by candidates. No labels, identity or optional statistics enter. Results were **43.3%** at 8 bits, **98.8%** at 16 bits and **100%** at both 32 and 64 bits. This measures candidate matching only. It estimates neither recovery from unknown text space nor population attack success. Truncating at inference while storing or reporting all 64 bits leaves collection exposure unchanged. Noise, purpose-specific keys and different candidate coverage remain untested. Avoid describing this as anonymization.

### Reproduction and scope

Raw aggregates for [window A](../../artifacts/text-pilot/karl-38-verified.json), [window B](../../artifacts/text-pilot/karl-38-compact.json) and [distillation](../../artifacts/text-pilot/karl-38-semantic-numpy126.json). The first two used a dirty working tree at `ce093612ecf1b232ace6c7c46cd8abb8630e9fc5` with this [source snapshot](../../artifacts/sources/experiment-sources/105ac9b4ac98e7dea2b67af868ca9696fdb4ab66d52e3b1b3a8004e4c308d343/source.zip). Implementation was uncommitted. JSON records versions, weight and input digests, updates per head, card subgroup losses and timings. It excludes card text, fingerprints and individual predictions.

Run from the repository root after confirming data and weight terms before downloading. Verification used Python 3.9.6, NumPy 1.26.4, SciPy 1.13.1 and PyArrow 21.0.0. Write new files only. NumPy 2.0.2 raised local matrix multiplication runtime warnings. Keep the [initial results](../../artifacts/text-pilot/karl-38-v1.json). A successful rerun with 1.26.4 treated those warnings as errors. The maximum absolute difference in overall window A test loss across both heads and all arms was `2.03e-8`.

```sh
uvx --from huggingface-hub hf download nbalepur/KARL data/train-00000-of-00001.parquet --repo-type dataset --revision 198aa632c0e8dca71c579f0647041d27d479a9e7 --local-dir data/text-data/karl-release
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.text.text_backbone --fetch --self-test
python -m scripts.text.check_text_sketch
python -m scripts.text.check_text_pilot
python -W error::RuntimeWarning -m scripts.text.text_pilot --output artifacts/text-pilot/replicate-a.json
python -W error::RuntimeWarning -m scripts.text.text_pilot --warm 300 --compact --output artifacts/text-pilot/replicate-b.json
```

Backbone replay took 2.58/3.21 seconds for windows A/B. In-process time including preparation, fitting and scoring was 3.43/4.06 seconds excluding startup, downloads and output writes. Concurrent verification runs cannot support speedup claims. Training involved only full-batch residual L-BFGS-B, with no RWKV weight updates or end-to-end joint-training throughput measurement.

Two other datasets received real-row ingestion checks only. Of the first 2,000 raw Anki Language Learning reviews, 1,641 passed rating/type filters and had text. The first 2,000 timestamped Revlogs 10k reviews for user 1 retained four ratings and had no text. Neither dataset entered KARL fitting or testing. Language Learning snapshot text may postdate historical events and cannot establish the card face seen then.

**Next decision.** Fix independent user and unseen-content splits first. Compare text-free data, current hashes and training-time distillation under matched exposure before considering greater capacity. Require sufficient failures, paired user intervals, card and near-duplicate isolation and privacy checks across candidate coverage levels. A later window for the same user cannot validate new-user behavior. Large-scale, multi-seed and other-dataset quality gains and scaling laws remain unmeasured.

<a id="text-semantic"></a>

## Semantic teacher pilot: KARL user 38

**Result:** On the matched 193 held-out repeat presentations, the direct 64-bit text sketch beat both the predicted teacher hash and the true full MiniLM embedding on both heads. Predicting the continuous embedding from the sketch instead produced a small split result: Curve loss increased by 0.000150 and Instant decreased by 0.001239 versus the direct sketch. This is one user's later reviews, with only nine held-out failures. It does not establish a semantic gain or justify replacing the sketch.

### Matched contrast

Mean held-out binary log loss, **Curve / Instant**, lower is better:

- Frozen backbone, no correction: **0.158130 / 0.143273**.
- Intercept-only calibration: **0.147065 / 0.139673**.
- Current hash (64 signed sketch bits): **0.138109 / 0.136357**.
- Predicted teacher hash (64 bits; sketch-only inference): **0.145383 / 0.142044**.
- True teacher hash (64 bits from MiniLM): **0.159476 / 0.158455**.
- Predicted full embedding (from the same sketch): **0.138259 / 0.135118**.
- True full embedding (384 coordinates, research-only oracle): **0.141895 / 0.139141**.

The full oracle did better than the sketch on the 136 repeats of cards absent from training (0.136522 / 0.128914 versus 0.137356 / 0.134271), but worse on the 57 repeats of training-known cards (0.154714 / 0.163542 versus 0.139906 / 0.141333). There were only seven and two failures in those groups, respectively. These are descriptive subsets, not additional experiments. “Oracle” means access to the actual teacher features at inference, not future outcomes or an upper bound on held-out performance.

Teacher fidelity on the 164 distinct test texts absent from training also argues against interpreting the student's Instant result as semantic recovery. Predicted bits agreed with the teacher on 57.28% of coordinates, below the training-majority bit baseline (60.73%). Mean cosine to the actual embedding was 0.1960 for the predicted embedding, below using the same normalized training-mean embedding everywhere (0.2542).

### Protocol

Use the [local KARL release](datasets.md#text-data), revision `198aa632c0e8dca71c579f0647041d27d479a9e7`, user `38` only. Sort by UTC timestamp, reject ties. Process events `[0,1500)` continuously with frozen `text_backbone.base_predictions`, success mapped to rating 3 and failure to 1. Fit review corrections on `[0,900)` (569 repeats, 419 successes); `[900,1200)` only advances history; score `[1200,1500)` (193 repeats, 184 successes). A first sighting updates history but has neither head score. Curve takes the text feature from that card's **previous update**; Instant takes it from the **current query**, before its rating. No reduced-dimensional history features are used. KARL timestamps are presentation-time proxies; card text is assumed available at presentation, not a verified historical edit log.

The fixed teacher is [sentence-transformers/all-MiniLM-L6-v2 at `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41), Apache-2.0, using the published ARM64 int8 ONNX export and `tokenizer.json`. The runner verifies both SHA-256 digests. Each distinct text is encoded independently, one CPU thread, at most 256 tokens including special tokens, no padding, mean pooling then L2 normalization. The in-memory cache avoids recomputing identical strings; a later text cannot affect an earlier embedding. The teacher is never adapted to KARL. No text is sent to a service and no sketches, embeddings, fitted maps, identifiers of individual cards, or raw events are exported.

For the discrete target, take the signs of the teacher embedding projected on 64 fixed Gaussian directions (NumPy `default_rng(0)`). For distillation, take the existing 64 signed `text_pilot.features` bits as inputs and fit ridge least squares to the teacher coordinates and hash signs, once per distinct training text (331 examples, no review labels). The intercept is unpenalized; the normal-equation diagonal adds `0.02 * 331`. Only the training prefix contributes to feature means and coefficients. Threshold predicted hash signs at zero. For either full-vector arm, normalize to L2 norm 8, the norm of a 64-sign vector, before fitting the correction. Neither student uses teacher inference on test texts; actual test embeddings are computed solely for the oracle arms and fidelity measurement. This tests a map from the existing sketch, not whether a new encoder reading raw text could distill MiniLM better.

Each head uses its own frozen probability as a logit offset and its own intercept and weights from the existing `text_pilot.fit` (float64, mean binary log loss, L2 coefficient 0.02 except intercept, full-batch L-BFGS-B). No test-based hyperparameter selection, no recurrent retraining, torch, or GPU. All feature/label masks are matched across arms. The single user's label-weighted and user-averaged head scores coincide. No multi-user validation was run.

### Reproduction

From the repository root, provision the pinned public assets outside the repository (no data in these requests):

```sh
cache="$HOME/.cache/anki-rwkv"
mkdir -p "$cache"
url=https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41
curl -fL "$url/onnx/model_qint8_arm64.onnx" -o "$cache/minilm-4278337f.onnx"
curl -fL "$url/tokenizer.json" -o "$cache/minilm-cb202bfe-tokenizer.json"
```

The local dataset and [frozen backbone](#archived-source) (`text_backbone.py`) must already be available. Primary runtime: macOS ARM64, Python 3.9.6, numpy 1.26.4, scipy 1.13.1, pyarrow 21.0.0, onnxruntime 1.19.2, tokenizers 0.21.4. Exact measured command (replace the interpreter path on another host; use a new output path for a repeat):

```sh
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 /var/folders/f0/dh90nqcx6rsgf1558f91wmz40000gn/T/opencode/semantic-venv/bin/python -W error::RuntimeWarning -m scripts.text.text_semantic_pilot --output artifacts/text-pilot/karl-38-semantic-numpy126.json
```

[Primary aggregate JSON](../../artifacts/text-pilot/karl-38-semantic-numpy126.json): 5.224 s including source capture, input, backbone replay (2.952 s, 508 presentations/s), teacher load and encoding of 534 distinct texts (1.545 s), student fit/prediction (0.0019 s), and head fits/scoring; excludes interpreter startup, downloads and output write. These are pilot timings, not a production latency comparison. The [initial NumPy 2.0.2 run](../../artifacts/text-pilot/karl-38-semantic-v1.json) emitted matrix-multiply runtime warnings despite finite losses. The primary run treated these warnings as errors and completed without one; all 14 overall test losses agreed within `1.52e-8`. Both captured base commit `ce093612ecf1b232ace6c7c46cd8abb8630e9fc5`, dirty, implementation uncommitted, [source snapshot `276f107f61bb`](../../artifacts/sources/experiment-sources/276f107f61bb296dd141305283b57890675273acf51a117bd5e8243f62f1761e/source.zip). The aggregate JSONs record full source and weight hashes, versions, counts, iterations, timings, and losses.

<a id="text-sketch"></a>

## Text sketch v1

`scripts/text/text_sketch.py` encodes one supplied plain-text field independently. It uses only the Python standard library: no learned vocabulary, corpus statistics, random seed, locale, or other fields. The encoder does not render HTML, expand clozes, remove media references, or select a field for you. Supply only text authorized and available at the intended prediction time; do not mix in labels, future edits, identifiers, or other records.

### Encoding

1. `encode(text: str | None) -> bytes | None` accepts Unicode scalar values, not pre-encoded bytes. `None` is missing. Collapse each maximal run of U+0009..000D, 0020, 0085, 00A0, 1680, 2000..200A, 2028, 2029, 202F, 205F, or 3000 to one ASCII space; trim leading and trailing spaces. An empty result is missing. Map ASCII A..Z to a..z only. Preserve all other code points literally, including punctuation, combining marks, and zero-width characters. There is no Unicode normalization or non-ASCII case folding. Unpaired surrogate code points are rejected by strict UTF-8 encoding. These rules do not use the host Unicode database.
2. Split the result on ASCII spaces. For each word occurrence emit byte `0x77` followed by its UTF-8 bytes. Independently slide a window of `min(3, normalized code-point length)` code points over the whole normalized text, including spaces, with stride one and no padding. For each window emit `0x63` followed by its UTF-8 bytes. Thus even one code point contributes to both families. Both families vote in the same hash; duplicates retain their full multiplicity.
3. Hash each emitted token with unkeyed BLAKE2b, digest size **8 bytes** (not a truncated 64-byte digest), otherwise default parameters. At each bit position output one iff strictly more than half of the emitted tokens have a one there; ties produce zero. Write the resulting eight bytes in digest order, most significant bit first within each byte.
4. Append three unsigned bytes, in order: `min(255, normalized code-point length)`, `min(255, word occurrences)`, and `floor(255 * distinct words / word occurrences)`. The ratio uses unclipped counts. A present payload is exactly 11 bytes with no padding, header, or version tag; persist the v1 schema identifier separately. Missing is `None` (e.g. a nullable column), never an empty or all-zero byte string. Incompatible changes require a new schema.

### Decoding

`vector(payload, bits=64, stats=True) -> list[float]` returns `[missing flag, hash prefix..., optional stats...]`. The flag is `0.0` for present and `1.0` for missing. For a present payload, read the first `bits` hash bits in wire order, mapping zero to `-1.0` and one to `+1.0`; if `stats` is true, append the three bytes divided by 255. For `None`, every coordinate except the flag is `0.0`. Thus width is `1 + bits + 3 * stats`; `bits=0` permits stats-only or flag-only controls. Compare widths by decoding the same stored payload, not by changing the digest size.

`bits` must be a built-in integer in `[0, 64]` (not a boolean), and `stats` a boolean. The decoder accepts any 11-byte `bytes` value but does not verify its origin, schema, or statistical consistency; other sizes raise `ValueError`. There is no input truncation before hashing: the caller should bound untrusted input sizes before encoding.

### Golden vectors

- `"X"` produces hex `100801151a5000200101ff`.
- `"Q7 q7 z"` produces hex `218428ab7323d1870703aa`.
- `"\u03a9\u3000\U0001f7e3"` (Python escapes) produces hex `7bee8be23f64c8a70302ff`.

Run `python3 -m scripts.text.check_text_sketch` for the synthetic stdlib checks.

### Privacy limits

This is a similarity feature, not anonymization, encryption, or an identity key. Equal and similar text can be linked across records, and an observer can encode likely strings and compare them offline. The stats also expose approximate length, word count, and repetition. Shortening the prefix increases collisions but provides no privacy guarantee. Keep payloads and derived vectors under the source data's access and retention controls; do not publish them or log source text. Collisions and normalization also make exact deduplication unsafe.

<a id="txt02"></a>

## TXT02 · Is a product for everyone worthwhile?

**Decision. Avoid default worldwide collection, finalizing cross-user text fingerprints or changing default scheduling on this evidence. Retain one narrow on-device research use case, estimating initial difficulty on first presentation in authorized shared question banks.** Only this concrete use still shows a testable gain against competitive controls. Learning efficiency remains unproven. If resources allow one product investment, prioritize learning-history calibration and existing question-bank difficulty baselines over fingerprint upload infrastructure.

### Four findings

1. **Real repeat reviews on KARL.** The [primary test recorded before scoring](TEXT_DECISION_PROTOCOL.md) jointly held out users, content families and the latter half of each test user’s timeline, scoring only repeats. The 55 unseen users contributed 923 dual-head labels with 224 failures and a median of just 7 labels per user. Against text-free intercept and slope calibration on the same frozen RWKV, equal-user loss differences for 64-bit hashing were Curve **−0.00438** (95% paired user interval −0.01348 to +0.00504) and Instant **−0.00596** (−0.01417 to +0.00165). Event-weighted differences were also favorable at −0.00337 and −0.00255, with 30/55 users improving per head. Both equal-user intervals span zero, missing the preset threshold. Random card IDs also give favorable equal-user point estimates while worsening event-weighted scores. Semantics alone cannot explain the full hash estimate.
2. **Independent language-learning data.** [Leave-one-out across eight users](TEXT_LANGUAGE_SCREEN.md) retained 4,612 test repeats and 997 failures after excluding exact and near duplicates of training texts. Hashing **increased** equal-learner loss by **0.00272** on Curve and **0.00298** on Instant. The same six users worsened on both heads. Event weighting agreed. Coarse statistics alone or other-card similarity over the preceding 16 reviews gave no useful gain. These retrospective note snapshots from eight learners cannot represent all languages or users. They failed to reproduce KARL’s favorable direction.
3. **Separate forgetting from initial difficulty.** The frozen backbone gives no two-head prediction on first presentation. A [first-response test with difficulty controls](TEXT_COLDSTART.md) therefore examines a separate task outside the memory curve. On 1,176 unseen-family first responses from 88 learners, MiniLM’s equal-user difference versus history was −0.01754 (−0.04048 to +0.00635) and 64-bit hashing gave +0.00724. On training-known cards with 1,898 first responses from 84 learners, MiniLM beat history alone by −0.02496 with equal user weights. A stronger post-hoc control gave both arms learner history and smoothed item difficulty from other learners. MiniLM’s advantage shrank to **−0.00255** (−0.01597 to +0.01199) but remained **−0.00848** (−0.01479 to −0.00202) by event. Both 64-bit hash intervals against this control span zero. This warrants a low-cost on-device trial for specific banks while leaving defaults unchanged. Training item statistics exclude the current training learner. Cross-user splitting lacks a global calendar cutoff, so historical deployment might have lacked some item statistics.
4. **Leakage and utility carry different uncertainties.** The [candidate-pool trial](exploration.md#text-disclosure) assumes no recovery from arbitrary unknown strings. Given the correct candidate pools, 16-bit prefixes uniquely identify **91.94% / 80.53%** of distinct texts and full 11-byte payloads identify **100% / 99.10%**. Even 4 bits plus the three original statistics bytes give **87.57% / 84.86%**. Incomplete pools can produce confident mismatches. This establishes conditional content linkage under realistic assumptions while leaving population identification rates unknown. No evidence shows that prediction gains require transmitting these values off-device.

### Distillation and external evidence

On the primary KARL endpoint, predicting full teacher vectors from the same 64-bit inputs gave equal-user Curve / Instant differences of −0.00408 / −0.00463, trailing direct hash point estimates. At 8 bits the differences were +0.00023 / +0.00045. Full MiniLM gave −0.00821 / −0.01340 by user with both intervals spanning zero and +0.00311 / +0.00242 by event. Quantized statistics had near-zero effects. Switching teachers has no demonstrated reliable benefit under this protocol. One teacher and linear readout cannot rule out other methods. Training samples, label masks and regularization stay fixed. Diagnostic arms cannot replace the failed primary comparison.

The [original KARL paper](https://aclanthology.org/2024.emnlp-main.784/) reports unseen-card AUC of 0.740 with BERT and 0.612 without, supporting predictive value for content in some tasks. Its controls, inputs, tasks and metrics differ. It never tested uploads of short hashes alongside an already strong temporal model. A separate language-learning study found small effects from ablating item features. See [sources and numbers](exploration.md#text-disclosure). Avoid pooling these results or attributing learning gains to scheduling.

### Verification

- [KARL primary test code](#archived-source) (`text_decision.py`) and [aggregate JSON](../../artifacts/text-pilot/karl-decision.json). Pin the KARL shard and frozen weights. Install [pinned MiniLM assets and package versions](exploration.md#text-semantic). Bucket user IDs by modulo on the full unsigned big-endian SHA-256 integer. Remove prior pilot user 38 and keep 118 users outside outcome evaluation. Replay up to 800 events each for the remaining 424 users, totaling 51,751 events. The 163 users meeting both training masks contribute 9,333 fit labels. The 424 replayed users exceed the effective test count.
- Isolate content by connected components over card ID, NFKC case-folded word sequences and word-trigram set Jaccard ≥0.8. Text versions sharing an ID stay in one family. Holdout uses minimum original-text SHA-256 per family modulo three across 10,736 texts and 10,719 families. Use **unlabeled** content from all nonreserved inputs to prevent cross-boundary duplication, without estimating online frequency. Paraphrases can still cross splits. No global forward calendar split or multilingual fairness check was performed. Keep domain scores separate from any global mean.
- Per head, use frozen probability logits as offsets and fit an intercept, slope correction and optional features. Use a float32 backbone, float64 full-batch L-BFGS-B, L2 0.02 on nonintercept coefficients and all-zero initialization. Curve uses text only at the card’s **previous update**. Instant uses text before the current answer. Compare natural log loss per repeat presentation, experimental arm minus calibration. Use 5,000 user-cluster resamples with seed 2026, keeping review rows grouped by user. Intervals describe user variation conditional on fixed fits and this question bank. They exclude retraining on resampled users, resampling banks and scheduling interventions.
- `OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 python -W error::RuntimeWarning -m scripts.text.text_decision --output artifacts/text-pilot/karl-decision-repeat.json` and separately `python -m scripts.text.check_text_decision`. Source revision `ce093612ecf1b232ace6c7c46cd8abb8630e9fc5`, dirty and uncommitted, with [actual source snapshot](../../artifacts/sources/experiment-sources/76ef7c0092738f6bdd0eebde9a054a3a0124076d72ab2337b5152060d9e8e84e/source.zip). One CPU run took 136.19 in-process seconds, including 92.22 seconds for replay (about 561 presentations/second), excluding downloads and output writes. This supplies no hardware optimization benchmark. The other two within-domain screens and first-response comparisons document exact commands, individual source snapshots and aggregates in their respective reports.
- Revlogs 10k lacks text and cannot establish hashing gains. This round uses a frozen model trained on it. Its users do not count toward text experiments. Joint training from scratch and the repository’s 500-user release gate remain unevaluated here. No randomized learning-strategy trial was run.

### What would change the decision?

Invest in **testing one local feature** before any worldwide data warehouse. Compute on authorized shared banks locally or at the bank publisher, preserving a text-free fallback on every device. Transmit no original text, fingerprints, per-card statistics or teacher vectors. Give controls the same learning histories and item difficulty actually available at the time. Replicate positive results on new courses, users and globally future dates. Then conduct a randomized trial with informed consent comparing delayed retention at fixed study time or review time at fixed retention, checking for harm across languages and users. Stop this product line if simple controls still match it. Even a successful on-device intervention supports only that feature. Worldwide collection would still require separate evidence of necessity, usage rights and adequate privacy.

<a id="txt03"></a>

## TXT03: end-to-end SimHash fine-tuning on Apple M5

**Result:** fitting the recurrent backbone, not just a readout, did not demonstrate a held-out gain in this four-position KARL experiment. Adding text reduced in-training losses but increased event-weighted test loss on both heads in three matched runs. Equal-user Curve leaned the other way; all six paired equal-user intervals included zero. This result does not answer whether full-history end-to-end training or a different hash encoder would help.

The [trainable model](#archived-source) (`text_mps_model.py`) starts from the hash-verified official small two-head release. It updates the input encoder, 13 active RWKV blocks and both prediction heads by backpropagation. A zero-initialized, bias-free `64 -> 92` projection adds signed SimHash bits at each input position. The control executes the same projection with all-zero inputs. Both arms start with the exact same parameter digest and see the same batches. On actual training data the control changed 354 parameter tensors, the hash arm 355 (the extra is the projection); every block's `W_k` changed. No external embedding or distillation in this experiment. It is fine-tuning, not training from scratch.

**Data:** [window builder](#archived-source) (`text_mps_data.py`), [TXT02 split](TEXT_DECISION_PROTOCOL.md). Train: 4,104 windows, 136 users, 849 failures; test: 908 windows, 55 disjoint users, 224 failures, second half of each capped history and unseen target content families. Train windows exclude held-out families at all four positions. Reserve bucket unused. Grades are Good/Again. Each window resets recurrent state, replays the last same-card answer plus the last two intervening answers, and predicts the current repeat with its rating masked. Full-prefix causal time/count features are retained. Only 18 training and 2 test windows contain the whole contiguous interval; neither these scores nor their absolute baseline should be compared against the earlier full-history baseline as though only the optimizer had changed.

**Training:** M5 10-core GPU, PyTorch 2.9.1 ARM64 MPS, fallback disabled, fp32. Batch 128, 2 epochs including final short batches, 66 Adam updates per arm, 3e-5 backbone and 3e-4 projection, global gradient norm clipped to 1.0, equal average of Curve and Instant binary cross-entropies. Use the final weights; no checkpoint selection. Each arm sees 8,208 labeled window presentations or 32,832 event-position presentations, not that many distinct events. The pre-score ledger names seed 2026; 2027 and 2028 are post-hoc robustness checks of training order only, using identical data, initial weights and hyperparameters. Not three independent test cohorts.

**Measured differences (hash minus control, nats per repeat, negative better):**

- Seed 2026, event-weighted Curve/Instant: **+0.01051 / +0.00493**. Equal-user: **-0.00255 / +0.00183**, paired 95% user intervals **[-0.03380, +0.02901] / [-0.01023, +0.01532]**. Epoch-two online train losses were 0.42346 / 0.39950 with text vs 0.43021 / 0.40533 without. Test event losses were 0.47655 / 0.46029 with text vs 0.46604 / 0.45536 without.
- Seed 2027, event-weighted **+0.00810 / +0.00316**; equal-user **-0.00624 / -0.00052**. Seed 2028, event-weighted **+0.00767 / +0.00319**; equal-user **-0.00409 / +0.00016**. Per-seed paired cluster intervals and exact losses are in the artifacts. Across training orders, mean event-weighted differences **+0.00876 / +0.00376**; mean equal-user differences **-0.00429 / +0.00049**. No pooled significance calculation treating seeds as independent people.

**Verification:** synthetic CPU/MPS comparisons at T=3/4/8 against the upstream NumPy recurrence showed MPS max absolute error 7.75e-7 Curve and 1.79e-7 Instant, nonzero recurrent gradients and zero-bit identity. The NumPy 2.2.6 CPU reference issued Accelerate matmul runtime warnings; the actual finite outputs passed the 1e-6 bound, and the MPS training loop rejects nonfinite gradient norms and checks all test probabilities. Four data and causal alignment tests passed. Full-history sequence fine-tuning is unmeasured.

**Reproduce:** install Python 3.12, `torch==2.9.1 numpy==2.2.6 scipy==1.15.3 pyarrow==26.0.1`, the pinned [KARL shard and research checkpoint](exploration.md#txt01). From the repo root:

```sh
export PYTORCH_ENABLE_MPS_FALLBACK=0
python -m scripts.text.check_text_mps_model
python -m scripts.text.check_text_mps_data
python -m scripts.text.train_text_mps --seed 2026 --output artifacts/text-pilot/replicate-mps-2026.json
```

Raw [2026](../../artifacts/text-pilot/karl-mps-pair.json), [2027](../../artifacts/text-pilot/karl-mps-pair-2027.json), [2028](../../artifacts/text-pilot/karl-mps-pair-2028.json). Base `ce093612ecf1b232ace6c7c46cd8abb8630e9fc5`, dirty, implementation uncommitted; preserved [initial source](../../artifacts/sources/experiment-sources/d89b554d7965cb1f7556e37f16fedc9408d03d3cb2ffd50d5038a83dc711f8e9/source.zip) and [seed-flag source](../../artifacts/sources/experiment-sources/d45fa0e6e2b3f1811e152d663248f31965d3807fa4dfe40e289ef712b94e9956/source.zip). Training took 7.44/4.58 s (no-text/hash, primary seed; 4,410/7,171 window positions/s). Including preparation, capture and evaluation: 17.95 s for the first pair, 15.07/14.93 s for the two later pairs, excluding downloads, interpreter startup and JSON write. Control always ran first, so compilation/cache warmup is not balanced: no speed superiority claim. No production code or research weights were overwritten.

<a id="txt04"></a>

## TXT04: change the text input, not the underlying sketch

**Finding:** the earlier raw-input projection was a poor choice by event-weighted loss on these windows. Moving the same bits to a separate branch after the review encoder nearly eliminated the penalty. That is evidence for a better way to fuse inputs, not proof of useful extra information over no text. Train-only semantic initialization showed a small favorable direction, especially on Instant; the prefix similarity channels were virtually tied with counts alone. No candidate met the pre-score gate; no fresh or reserve users were scored.

### Matched contrasts

All differences below are binary log loss (nats/repeat); negative is better. Each pair is **Curve / Instant**, averaged over three training orders on the same 908 development labels. These are not three new test cohorts. Compared with the no-text control:

- Original 64 signed bits projected onto the 92 raw feature coordinates: **+0.008759 / +0.003759** event-weighted; **-0.004293 / +0.000490** equal-user. Raw fusion was worse under event weighting but not under every aggregation.
- Same bits linearly projected into the learned representation **after** the review encoder and before the first RWKV block: **-0.000013 / -0.000044** event-weighted; **-0.000463 / -0.000589** equal-user. This changes both injection location and projection output width; not a parameter-count-controlled proof of the mechanism.
- Add a trainable `64 -> 32` centered SiLU encoder before the late projection, random initialization: **-0.000020 / -0.000106** event-weighted; **-0.000127 / -0.000148** equal-user.
- Same nonlinear branch, initialized from [MiniLM distillation on 3,525 distinct training texts](#txt04-teacher), then trained jointly with RWKV: **-0.000073 / -0.000368** event-weighted; **-0.000546 / -0.001082** equal-user. Both heads had lower event and equal-user point losses than their matched random-initialization arm for every seed. For the primary seed, equal-user student minus random differences were **-0.000480** (95% paired interval -0.001257 to +0.000315) and **-0.001020** (-0.002119 to +0.000160). The held-back train-text fidelity diagnostic actually favored a constant teacher-mean prediction over the student (mean cosine 0.17568 vs 0.14572). Do not interpret the downstream shift as proof that general semantics were recovered. No teacher needed at inference.
- Relations only, **no hash bits supplied directly**. From the prior 16 real learner events at each position (not only the four replayed), drop same-card and missing sketches and, in training, cold families. Compute two matched count channels and four relation channels: signed bit agreement sum/16, past-response-weighted agreement sum/16, largest positive agreement, and last eligible agreement. Similarity is `dot(bits_a,bits_b)/64` (one minus twice normalized Hamming distance). Counts alone: **-0.000092 / -0.000026** event-weighted. Counts plus similarity: **-0.000100 / -0.000028**. The incremental equal-user difference was only **-0.000028 / -0.000046**, with both primary-seed paired intervals crossing zero. The small benefit of the whole bundle cannot all be attributed to text.

### Protocol and reproduction

Same [TXT03 data, optimizer and weights](exploration.md#txt03): KARL, 4,104 train windows/136 learners, 908 evaluation windows/55 disjoint learners and 224 failures. Each evaluation target belongs to a held-out family and the later half of its learner's capped prefix. For every arm all 13 RWKV blocks updated. The new branch outputs start at zero; backbone bytes, masks, training-label exposures, permutations and final-update scoring are matched. Only the two nonlinear arms use teacher-artifact initial tensors: the control uses the exact pre-distillation initialization. No full embedding supplied to the memory model. Events replayed into the backbone remain noncontiguous four-position windows, although the relation side channel sees a longer causal prefix. The primary cohort was already explored during TXT02/03, not a fresh confirmatory result. The remaining 118 reserve users were not opened for text or label evaluation.

Seed 2026 primary, 2027/2028 order checks. Each arm: two complete epochs, 66 Adam steps, fp32 MPS, batch 128, 8,208 labeled presentations/32,832 replay positions. LRs 3e-5 for backbone and 3e-4 for every trainable side branch; this was not a per-branch LR/scale sweep. No selection of epochs or tuning on the 908 labels. All six original no-text/raw seed-specific head-score dictionaries matched TXT03 exactly. The pre-score decision rule in the ledger required negative event deltas for all seeds, >=0.002 equal-user improvement on both heads and upper paired bounds below zero for the primary seed (also vs count control for relations). No claim of larger-population validation.

Use the TXT03 runtime and pretrained release; generate the local teacher state first as described in [TXT04_TEACHER.md](#txt04-teacher), using `--output artifacts/text-pilot/txt04-teacher.pt` in a fresh workspace. From repository root:

```sh
export PYTORCH_ENABLE_MPS_FALLBACK=0
python -m scripts.text.check_text_relations
python -m scripts.text.check_text_mps_data
python -m scripts.text.check_text_fusion
python -m scripts.text.train_text_mps --feature-screen --seed 2026 --output artifacts/text-pilot/txt04-repeat-2026.json
```

Repeat with `--seed 2027` and `2028`, using new output names. Tests check causal cutoff and missing inputs, same-card exclusion, neutral initialization and gradient flow, Curve invariance to subsequent text, and byte identity of original data tensors. Raw aggregate JSONs with updates, parameter changes, train losses, training seconds/positions per second, both score weightings, matched intervals and provenance: [2026](../../artifacts/text-pilot/txt04-2026.json), [2027](../../artifacts/text-pilot/txt04-2027.json), [2028](../../artifacts/text-pilot/txt04-2028.json). Base `ce093612ecf1b232ace6c7c46cd8abb8630e9fc5`, dirty/uncommitted, [training source snapshot](../../artifacts/sources/experiment-sources/d4c8aee9163410ff6a9f6ebc92d0711fd0ddf96ccc89fc841265bc82408af2b9/source.zip). Seven arms together took 45.50/43.01/43.60 process seconds, excluding downloads, teacher pretraining and output serialization. Arm order fixed; not a speed benchmark.

<a id="txt05"></a>

## TXT05: language embeddings as addresses into a learner's memory

**Result:** a full frozen language embedding was not reliably better than a sketch for predicting repeat responses on these KARL windows. Giving the model access to decayed cross-card success and failure history helped some point estimates. Correctly aligning that history by semantic topic, however, was virtually tied with uniform or deliberately misaligned retrieval. This tests a particular representation and retrieval rule, not the necessity of language models or the existence of knowledge transfer.

### What changed

The [CPU state builder](#archived-source) (`text_topic_state.py`) embedded 10,736 distinct nonreserve texts locally using the [pinned MiniLM assets](exploration.md#text-semantic). It selected 16 farthest-point prototypes from the 3,525 distinct texts in the **training windows only**. Each text receives soft topic assignments by cosine to the prototypes, temperature 0.1; a topic here is a mathematical prototype, not an annotated skill. For each learner, accumulate successful and failed answers by topic, decaying the counts on one-day and 30-day half-lives. At each position, read the state *before* incorporating that response, subtracting all prior mass from its own content family. Training updates omit held-out content families. Thus this is a state of the entire observed prefix (up to the 800-event cap), not just the two intervening examples in the RWKV window.

At each time scale, read effective exposure `log1p(S+F)` and balance `(S-F)/(1+S+F)` with the current card's topic weights. Controls read identical records with uniform weights or cyclically shifted topic weights. The reader sees the same four channels in all three cases, not each of the 16 prototype coordinates. The frozen encoder is not fine-tuned; all 13 memory-model blocks and the initially zero, bias-free 388-channel side projection are trained. Full-vector arms intentionally need the local embedding model at inference: these are research comparators, **not** a change to the proposed hash-only predictor. No curriculum, prerequisite or directional confusion labels used.

### Results

Mean binary log-loss differences across three training orders, **Curve / Instant**, negative better. Same data, same per-seed batches and starting parameter digest for the seven arms. Each comparison uses the same 908 labels, 224 failures, 55 users, target content families disjoint from training. These are reused development users, not a new independent test population.

- **Embedding alone vs no text:** with MiniLM on target-card positions only, equal-user **+0.000297 / +0.000587**. With MiniLM on all four positions, equal-user **+0.000158 / +0.000486**, but event-weighted **−0.000070 / −0.000104**. The directly comparable all-position late-fused hash arm was **−0.000463 / −0.000589** equal-user and **−0.000013 / −0.000044** event-weighted. No evidence here that a full embedding is necessary, nor that the sketch has more semantic information. The secondary target-only arm differs from all-position hash in both representation and placements; use the all-position arms for like-for-like comparison.
- **Add pooled practice history to the all-position MiniLM arm:** equal-user differences about **−0.000757 / −0.000948**. This is practice volume and balance in time, not evidence of topic specificity. It excludes the current family and retains the same embedding inputs.
- **Proper topic alignment vs global weighting:** equal-user **+0.000014 / +0.000011**, event-weighted **−0.000013 / −0.000027**. **Proper vs shuffled alignment:** equal-user **+0.000016 / +0.000016**, event-weighted **−0.000007 / −0.000030**. Seed 2026 paired equal-user 95% intervals vs shuffled: **[−0.000049, +0.000080] / [−0.000070, +0.000122]**. Primary gate (both heads ≥0.002 improvement vs both controls, upper paired bounds below zero and event-weighted sign replicated) not met. Reserve not used.
- **Was the negative control broken?** A [label-free contrast check](../../artifacts/text-pilot/txt05-contrast.json) found the aligned and shuffled four-channel vectors differed at **all 908 test queries**. Median absolute difference in one-day log exposure was 0.130 and in one-day balance 0.023. The tie in quality is not because the arrays were identical. It also does not prove the four-channel compression retained the relevant semantic distinctions.

Possible next falsifiable hypothesis: model a *directed* relationship (e.g. cue recalls target vs target gets confused with a different answer), and use errors relative to an item/learner difficulty baseline rather than raw counts. To distinguish prerequisite effects from shared difficulty one needs suitable directional supervision or held-out checks conditioned on known prerequisite/confusion pairs. KARL `response` is binary; it does not tell which wrong answer the learner produced. No such directed relation, causal mechanism or learning benefit is established by this screen.

### Reproduce

Use [TXT03 environment and weights](exploration.md#txt03) plus the [TXT04 local teacher worker](#txt04-teacher). `TOPIC_PYTHON` below is the interpreter with the pinned ONNX/tokenizer environment; the outer interpreter is the PyTorch MPS one. Teacher vectors stay in process memory. From the repository root:

```sh
export PYTORCH_ENABLE_MPS_FALLBACK=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m scripts.text.check_text_topic_state
python -m scripts.text.train_text_mps --topic-python "$TOPIC_PYTHON" --seed 2026 --output artifacts/text-pilot/txt05-repeat-2026.json
```

Repeat with 2027 and 2028 and unique filenames. [2026](../../artifacts/text-pilot/txt05-2026.json), [2027](../../artifacts/text-pilot/txt05-2027.json), [2028](../../artifacts/text-pilot/txt05-2028.json): aggregate losses, paired intervals, timings, per-arm updates, parameter changes, teacher digests and split metadata. KARL train 4,104 windows/136 users, test later half, fp32 batch 128, two epochs, 66 Adam steps per arm, all side inputs added after encoding; 64-bit signs and 384-dimensional MiniLM both have L2 norm 8, unused channels zero. Seeds change order, not users. Bootstrap seed 2026, 5,000 paired user resamples. Recurrent backbone still replays four noncontiguous positions, not the full prefix seen by the side state. No global calendar holdout. Local setup, source capture, embedding, training and scoring in 81.21/84.12/78.32 process seconds (downloads and JSON write excluded); full per-arm training seconds and replay positions/sec in artifacts. Not a speed benchmark. Implementation uncommitted on dirty base `ce093612ecf1b232ace6c7c46cd8abb8630e9fc5`; [initial source snapshot](../../artifacts/sources/experiment-sources/7e70a9cc671003a671766d27cbf8e0c57cf6c68a6c9dc492c5bc60b45f2b9154/source.zip), [last snapshot including diagnostic](../../artifacts/sources/experiment-sources/9e45e37c57ba5abfee300a645af28cba62b8ca7039c84b864e71b47d053b5ec2/source.zip).

<a id="txt06"></a>

## TXT06 continuous cross-card state on KARL

[Raw evidence](../../artifacts/text-pilot/txt06/)

### Protocol

TXT06 asks whether frozen card semantics improve chronological RWKV recall forecasts and make those forecasts more sensitive to an earlier related card's outcome. The principal prediction endpoint is Instant binary log loss. The principal intervention is the BGE-minus-no-text difference in Good-minus-Again sensitivity for a related A versus a lag-matched unrelated A, with the same target B. Original Curve, query-time Curve and binary accuracy at 0.5 are parallel endpoints. The original plan was recorded as `2026-12-07-txt06.md`. See the [coverage protocol](../../artifacts/text-pilot/txt06/coverage-protocol.json) and [run records](../../artifacts/text-pilot/txt06/run/) for the archived settings.

The [loader](#archived-source) (`text_long_data.py`) uses the pinned KARL shard, excludes user 38, assigns SHA-256 buckets 2–4 to training and 0 to test, and applies the TXT02–TXT05 bucket-1 row filter before using content or outcomes. It caps each selected user at their first 800 chronological events and reuses the legacy content-family grouping. It keeps 25,576 warm-family training commits and 9,333 eligible warm repeat labels (2,057 failures) across 163 users with supervision. Histories with zero training labels do not form optimizer groups. Engineered inputs retain the original causal timing/count prefix. Evaluation replays full selected histories and scores the same 908 later cold-family repeats from 55 users (224 failures). Masked features, labels, users, and elapsed intervals match the old endpoint exactly. The cohort was already used for TXT03–TXT05, so confirmation on new users is pending.

The [model](#archived-source) (`text_long_model.py`) starts with the hash-pinned small two-head release. Per entity and layer it carries the WKV matrix and time/channel shifts; per card it saves the last committed readout for the original Curve. Each masked query reads the same incoming state as its paired answer; only the answer enters later states. For each head, the answer map is (S'=S[\operatorname{diag}(w)-kk_b^\top]+vk_b^\top). The model composes those maps with an entity-segmented scan. This preserves the recurrence up to ordinary fp32 rounding. Each 32-review boundary detaches the backward graph and carries the forward state. Adam updates after all chunks in a matched user group. BGE vectors are added after the release input encoder through a zero-initialized projection; the no-text arm uses the same initialized parameters and zero inputs. A separate zero-initialized query-time logit correction adjusts the cached Curve. Its output predicts recall at the observed query time.

The [coverage protocol](../../artifacts/text-pilot/txt06/coverage-protocol.json) fixes the primary cosine threshold at 0.80 and sensitivity thresholds at 0.75 and 0.85. It requires different content families and reports both the entire preceding history and the interval after the last committed B. The paired intervention only uses the latter interval. Both variants overwrite the observed grade channel at A while leaving timing, identity, other features, later rows, and the queried B fixed. The probes measure the model's response to a counterfactual entered outcome. They leave the learner and the scheduler outside the intervention.

### Coverage before fitting

At cosine ≥0.80, 22/908 queries (2.42%, 9/55 users) had an eligible earlier high-similarity card anywhere in the observed history. For the stricter interval between B's last answer and the query, 14/908 (1.54%, 7/55 users) qualified. At ≥0.75 those counts were 53/908 (5.84%, 15 users) and 32/908 (3.52%, 14 users). At ≥0.85 they were 7/908 (0.77%, 5 users) and 5/908 (0.55%, 4 users). All 14 primary in-interval targets had a lag-matched unrelated control. The three lag bins (<1 hour, 1 hour to 1 day, ≥1 day) contribute 5, 4 and 5 targets. These are counts under the named encoder, threshold and observed prefix. [Coverage metrics](../../artifacts/text-pilot/txt06/coverage.json) · [Frozen embedding metadata](../../artifacts/text-pilot/txt06/embeddings.json)

The outcome-blind spot check judged 15/17 sampled pairs to share substantive content. Ten were probable near-duplicates even after family filtering, including 7/11 audited pairs at the primary threshold. Two pairs primarily shared a topic or query format. One content pair appeared in both orientations. The probe cohort therefore has both few independent users and limited evidence about transfer between distinct retrieval targets. BGE inference took 105.71 s on CPU, with 0.62 s setup and 6.90 s to load the split. An independent float64 calculation reproduced every coverage count and matched intervention, with maximum absolute pair cosine difference 7.64e-8. [Qualitative audit](../../artifacts/text-pilot/txt06/coverage-audit.json) · [Coverage verification](../../artifacts/text-pilot/txt06/coverage-verification.log)

### Replay checks

The six data checks and two runner checks passed, including the unchanged legacy data checks. The synthetic CPU and MPS comparisons covered padded lanes, first appearances, interleaved cards, query non-commit, within-user and cross-user intervention isolation, and finite nonzero recurrent gradients. Across the 908 real held-out queries, 32-review MPS blocks agreed with the sequential NumPy reference within 6.56e-7 (Curve) and 8.34e-7 (Instant) in probability. Changing the chunk length from 32 to 17 changed probabilities by at most 2.98e-7 and 1.79e-7 respectively. The largest absolute difference in any user's log loss against NumPy was 4.40e-7 across the two heads. These checks use the pinned initialization and no semantic side input. NumPy emitted Accelerate matmul warnings and produced finite values that passed these checks. The repository-wide `scripts/check.py` stopped at the main training pipeline import because the MPS environment lacks `lmdb`. [Real replay verification](../../artifacts/text-pilot/txt06/verify-mps.json)

### Held-out prediction

BGE reduced log loss on every head in all three training orders. The figures below average the three seeds and use no-text → BGE order. Accuracy is binary at a fixed threshold of 0.5. The comparisons reuse the same 55 users, so seed agreement measures stability to training order on this cohort.

- **Original Curve** reached review-weighted log loss 0.41248 → 0.40759 and equal-user log loss 0.44613 → 0.44020. Accuracy moved from 79.04% to 79.52% by review and from 77.62% to 79.68% by user.
- **Instant** reached review-weighted log loss 0.39135 → 0.38646 and equal-user log loss 0.40594 → 0.40100. Accuracy moved from 79.63% to 80.54% by review and from 80.70% to 79.82% by user.
- **Query-time Curve** reached review-weighted log loss 0.40491 → 0.39957 and equal-user log loss 0.43069 → 0.42495. Accuracy moved from 78.78% to 80.18% by review and from 76.72% to 79.58% by user. Its log loss also improved over original Curve within each arm.

Instant equal-user differences were −0.00471, −0.00444 and −0.00566 nats for seeds 2026–2028. Their paired user 95% intervals were [−0.01193, +0.00270], [−0.01126, +0.00244] and [−0.01240, +0.00108]. The improvement clears the 0.002 nats point-estimate threshold in all three seeds, with lower review-weighted loss across seeds. The confidence-bound criterion was not met. [Seed 2026](../../artifacts/text-pilot/txt06/run/2026-comparison.json) · [Seed 2027](../../artifacts/text-pilot/txt06/run/2027-comparison.json) · [Seed 2028](../../artifacts/text-pilot/txt06/run/2028-comparison.json)

### Cross-card interventions

Across 14 paired target events from seven users, flipping A from Again to Good changed B's Instant probability on average by +0.434 percentage points for related A and +0.428 for unrelated A in the no-text arm, versus +0.436 and +0.399 in the BGE arm. These are equal-user, three-seed means. The associated BGE-minus-no-text contrast in related selectivity was +0.0313 percentage points. It pointed in the same direction for all three seeds, with each paired interval crossing zero. The corresponding mean contrast for query-time Curve was +0.0009 percentage points. Original Curve changes were exactly zero in all six arms.

Restoring the factual final carry in deck, preset and user streams together eliminated the probe effect exactly on these targets. Restoring only user carry left a measurable effect. This final-carry intervention localizes the observed response to the shared stores in aggregate for these probes. Interactions earlier in the sequence can write information into multiple streams. The large response to unrelated A, small added selectivity, sparse users and probable near-duplicates leave a distinct semantic knowledge map unestablished. The observed loss gains are evidence for the matched semantic-input bundle on this development cohort.

### Runtime and provenance

The fp32 MPS run completed six arms of 256 updates without CPU fallback. Per arm, seeds 2026 / 2027 / 2028 processed 294,523 / 296,897 / 291,080 raw review presentations and 114,208 / 116,021 / 112,537 scored training labels. Synchronized training seconds and raw reviews/s in seed order were 202.20 / 1,457, 182.10 / 1,630 and 183.92 / 1,583 for no text, and 182.68 / 1,612, 185.10 / 1,604 and 178.82 / 1,628 for BGE. Evaluation took 2.75–3.62 s and probe replay took 8.90–9.99 s per arm. Training timing excludes embedding generation, setup, checkpoint writes, evaluation and probes. Peak driver-allocated memory sampled at synchronized boundaries was 2.58 GB across arms. Arm order was fixed, with potential MPS warm-up and caching effects.

The first process stopped after logging step 188 of the 2027 no-text arm. The subsequent process reused both completed 2026 arms and resumed 2027 from its step-176 checkpoint. Recorded training seconds exclude the interrupted work after that checkpoint and the time between processes. The training base was `ce093612ecf1b232ace6c7c46cd8abb8630e9fc5`, dirty, with source digest `7044960732273828c99e5dccc7bb8bdf98f9ace9a705a18fa56d6c0ad804c10b`. Implementation is uncommitted. [Run manifest](../../artifacts/text-pilot/txt06/run/run.json) · [Source snapshot](../../artifacts/sources/experiment-sources/7044960732273828c99e5dccc7bb8bdf98f9ace9a705a18fa56d6c0ad804c10b/source.zip) · [Console log](../../artifacts/text-pilot/txt06/run/console.log)

### Reproduction

For the training run use Python 3.12.13, Torch 2.9.1, NumPy 2.2.6 and PyArrow 26.0.1 with the pinned [KARL shard and release weights](exploration.md#txt03). Both arms use eight or fewer length-bucketed histories per update, Adam rates 3e-5 (backbone) and 3e-4 (new projection and residual), gradient clipping at 1.0, and original Curve / Instant / query-time Curve BCE weights of 0.25 / 0.50 / 0.25. The runner uses 256 updates for each arm and reports bootstrap intervals from 5,000 paired user draws.

To regenerate the embedding inputs in a separate output directory, copy the fixed coverage protocol into that directory. The generation script uses the official BGE-base-en-v1.5 revision `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a` with `onnx/model.onnx` and `tokenizer.json` under its model directory. Use ONNX Runtime 1.22.1 and tokenizers 0.21.4. The audit pass uses an outcome-blind sample and saves aggregate judgements only. The runner checks the prepared artifact and vocabulary fingerprints before training.

```sh
python -B -m unittest scripts.text.check_text_long_data scripts.text.check_text_mps_data
python -B -m unittest scripts.text.check_text_long_runner
PYTORCH_ENABLE_MPS_FALLBACK=0 python -B -m scripts.text.check_text_long_model --device mps
PYTORCH_ENABLE_MPS_FALLBACK=0 python -B -m scripts.text.train_text_long --inputs artifacts/text-pilot/txt06 --output artifacts/text-pilot/txt06/reproduction --progress-every 4
```

<a id="txt07"></a>

## TXT07 · Research only

[Raw evidence](../../artifacts/text-pilot/txt07/)

Keep even favorable results out of production scheduling. Use KARL stems only. Released data lack answer keys. Retain TXT06 nonreserved users and chronology, with 163 users and 9,333 training events and 55 users and 908 development events. For each user take only the latest strictly earlier response per other content family. Select the top five among these candidates or all if fewer. Training uses warm families only. Reuse TXT06 test histories without adding test users.

### Prespecified protocol

Freeze the TXT06 seed 2026 text-free RWKV, retain raw probabilities and train separate fixed-L2 logistic corrections for each head. Training baselines are in-sample original predictions. Development users were excluded from training. Match events, feature slots and fitting budgets. Target text uses frozen vectors. Controls include calibration only, stem only, random, recent and time-gap-matched histories. Semantic retrieval selects five highest stem cosines. Time matching excludes those five when at least ten candidates exist. BGE serves as reference and Qwen3-Embedding-8B Q4_K_M as primary encoder. Use seed 2026. Also shuffle semantic history responses to test their contribution.

Prioritize Instant event accuracy (threshold 0.5). Also report equal-user accuracy, both binary log losses, ten equal-width bin ECE and paired 95% user bootstrap intervals. Compare semantic retrieval against stem only, recent and time-matched histories. Stable gains require consistently higher accuracy against all three without worse loss. Separately report targets with at least ten candidates. Reused development data make this exploratory. Corrected Curve is a query-time prediction.

### Results

**Across 908 Instant predictions, the raw model got 723 correct, calibration 726, Qwen stems 735 and additional semantic history 737.** Retrieval fixed 8 errors and introduced 6 versus stems alone, and fixed 9 while introducing 7 versus recent history. Paired user 95% intervals for semantic accuracy differences were [−0.35, +0.83] and [−0.70, +0.95] percentage points respectively, and [0.00, +1.12] against time matching. The stability criterion failed. Among 906 queries with at least ten candidates from 53 users, semantic accuracy was 81.13% and stem-only and recent accuracy both 80.91%.

Rows give correct counts, event-weighted loss and equal-user loss in Instant / query-time Curve order. The raw row retains uncorrected Curve. See [Qwen](../../artifacts/text-pilot/txt07/qwen-run.json) and [BGE](../../artifacts/text-pilot/txt07/bge-run.json) for full accuracy, ECE, intervals and fit counts.

- Raw text-free model, 723 / 717, 0.39142 / 0.41250, 0.40543 / 0.44555.
- Calibration only, 726 / 719, 0.39024 / 0.40939, 0.40722 / 0.43837.
- Qwen stem only, 735 / 726, 0.38216 / 0.40079, 0.38670 / 0.41609.
- Qwen semantic, 737 / 731, 0.37937 / 0.39587, 0.38652 / 0.40982.
- Qwen most recent, 735 / 734, 0.38058 / 0.39805, 0.38906 / 0.41633.
- Qwen time-matched, 732 / 730, 0.38189 / 0.39814, 0.38646 / 0.41148.
- Qwen random, 732 / 728, 0.38111 / 0.39919, 0.38412 / 0.40911.
- Qwen shuffled responses within the selected five, 733 / 730, 0.37996 / 0.39673, 0.38431 / 0.40841. This control preserves the total number correct.
- BGE stem only, 731 / 721, 0.38702 / 0.40602, 0.39770 / 0.42749. BGE semantic 731 / 724, 0.38573 / 0.40194, 0.39693 / 0.41995.

Qwen semantic versus stem-only Instant event loss differed by about −0.00279 [−0.00513, −0.00002], but only −0.00018 by user. Versus recent history, event loss differed by about −0.00121 [−0.00424, +0.00214]. Equal-user accuracy was 81.93% for semantic and 82.20% for recent, with ECE 0.03855 and 0.03329 respectively. History gains cannot be clearly attributed to semantic matching or cross-card transfer.

In a [post-hoc breakdown](../../artifacts/text-pilot/txt07/contrasts.json), Qwen stem-only Instant event loss differed by −0.00808 [−0.01418, −0.00342] versus calibration alone and −0.00486 [−0.00782, −0.00201] versus BGE stems alone. Both accuracy intervals span zero. Encoders agreed on the first history choice in 321/908 queries with 40.73% top-five overlap. Training, dimension and quantization differ, preventing attribution to parameter count alone. There were no answer keys, causal transfer verification, independent confirmation set, multi-seed checks or blinded human review. If continued, first independently replicate stem-only probability gains. Keep retrieval out of production.

### Reproduction and checks

Run the [entry point](#archived-source) (`txt07.py`) with base, encode, bge and qwen in sequence using data/text-data/mps-env/bin/python -m scripts.text.txt07 MODE. Encoding uses verified llama.cpp b13040 macOS arm64 in the research directory and official Qwen3-Embedding-8B-GGUF Q4_K_M (revision 69d0e58a13e463cd99a9b83e3f5fee7c10265fab). Use raw stems without instructions, last-token pooling and normalization. The [encoding record](../../artifacts/text-pilot/txt07/encode-run.json) contains weight and matrix hashes. BGE uses the TXT06 cache. CPU fp32 replay uses batches of 8 users and 32-step chunks, with maximum probability difference within 8.35×10⁻⁷. See [baseline and original checkpoint details](../../artifacts/text-pilot/txt07/base-run.json).

[Scoring](#archived-source) (`txt07_score.py`) fits calibration, stem and separate history corrections sequentially per head, freezing earlier stages. Use float64 full-batch L-BFGS, summed binary loss, L2 coefficients 1, 10 and 100 and at most 100 iterations, actually 5–23. History features include similarity, time gap, accuracy and weighted interactions. Match greedily without replacement on log(1+seconds). Use 5,000 paired user resamples without multiplicity correction. In-sample training baselines may affect calibration. No new RWKV training, raw review throughput —. Replay took 26.41 seconds, encoding 10,736 Qwen inputs 1,545.17 seconds and BGE / Qwen scoring 13.40 / 4.65 seconds including reads and statistics but excluding encoding and baseline. Retrieval and features took 2.09 / 2.81 seconds and all fits across heads 0.15 / 0.39 seconds. Single timings cannot rank speed.

All main processes started at ce093612ecf1b232ace6c7c46cd8abb8630e9fc5 with local changes and uncommitted implementation. Each run.json source field links the actual snapshot. NumPy 2.2.6 matrix multiplication warnings also reproduced on matrices filled with 1. An [independent check](#archived-source) (`verify_txt07.py`) recomputed test top-five rankings and both aggregations’ accuracy, loss and paired intervals by double-precision termwise sums. [BGE](../../artifacts/text-pilot/txt07/bge-verification.json) and [Qwen](../../artifacts/text-pilot/txt07/qwen-verification.json) rankings matched exactly and maximum metric differences were below 3.2×10⁻¹⁶. The optimizer was not independently refitted.

<a id="txt08"></a>

## TXT08 · Can surprising responses on related cards improve accuracy?

[Raw evidence](../../artifacts/text-pilot/txt08/)

### Prespecified design

Research only. Reuse TXT07 KARL splits, frozen text-free RWKV 2026, Qwen 8B Q4_K_M stems and top-five histories. Training has 163 users and 9,333 repeats, development 55 users and 908 repeats. Leave the reserved bucket sealed. A uses stems only, B fixed aggregation, C the latest five with similarity hidden, D the semantic five with similarity hidden, E adds true cosine, F adds historical Instant predictions and actual minus predicted and G matches F with a fixed similarity shuffle within each target. Retain time, response and repeat status per row. Zero both probability-related features for first encounters without valid probabilities. Use only the latest strictly earlier event from each other family. Sort by time without positional encoding. Training baselines are in-sample. Test users were excluded from fitting.

C–G share two 32-unit SiLU layers producing attention scores and two signed corrections per row. Add weighted corrections to A’s logits without state writes. Use CPU fp32, seeds 2026–2028, AdamW 0.002, batch 256, 8 epochs, final step and equally weighted two-head BCE. Match initialization and order. Prioritize Instant event accuracy (0.5), also reporting equal-user accuracy and both losses. Average metrics across three seeds and draw 5000 paired user resamples. F versus E tests prediction information, G tests semantic pairing and C tests total gain over recent history. Stable gains require all three accuracy lower bounds above zero without worse event loss. This development screen cannot justify deployment.

### Conclusions

The full network failed to beat TXT07 fixed aggregation or satisfy the three paired criteria. F and G Instant probabilities differed on 908, 908 and 906 queries across seeds, with mean absolute changes of 0.0101, 0.0190 and 0.0065 percentage points. Threshold classifications matched across all 2,724 seed–query combinations. Both arms receive the semantic top five. Shuffling tests only internal similarity pairing, leaving potential selection benefits open.

Rows give Instant event accuracy, equal-user accuracy, event loss (Instant / query-time Curve) and equal-user loss in the same order. A and B reuse TXT07. C–G average run metrics without ensembling probabilities.

- A stem only, 80.95%, 81.73%, 0.382156 / 0.400786, 0.386703 / 0.416092.
- B fixed aggregation, 81.17%, 81.93%, 0.379367 / 0.395866, 0.386518 / 0.409821.
- C latest five, 80.80%, 81.58%, 0.381383 / 0.400897, 0.388090 / 0.416569.
- D semantic selection, 81.02%, 83.55%, 0.381062 / 0.398513, 0.384907 / 0.409971.
- E add similarity, 81.06%, 83.55%, 0.381070 / 0.398494, 0.385017 / 0.410252.
- F add probabilities and errors, 81.02%, 83.49%, 0.380548 / 0.398118, 0.384246 / 0.409348.
- G shuffle similarity, 81.02%, 83.49%, 0.380554 / 0.398132, 0.384261 / 0.409377.

F got 738, 737 and 732 correct across seeds. Instant accuracy differences and paired user 95% intervals versus E, G and C were −0.04 [−0.53,+0.42], 0 [0,0] and +0.22 [−0.76,+1.01] percentage points. Event loss versus E differed by −0.000522 [−0.00113,+0.00009]. Conditional on responses, probability and error are linearly dependent, preventing separation of contributions. F loss differed by −0.001608 [−0.00281,−0.00025] versus A and increased by 0.001181 versus B. Equal-user accuracy versus C differed by about +1.91 percentage points [−0.16,+5.81]. No independent confirmation supports causal or deployment conclusions.

### Reproduction record

Run data/text-data/mps-env/bin/python -m scripts.text.txt08 followed by -m scripts.text.score_txt08 with the same interpreter. Set VECLIB_MAXIMUM_THREADS=1 for training. Training began at ce093612ecf1b232ace6c7c46cd8abb8630e9fc5 with local changes and uncommitted implementation. [Source snapshot](../../artifacts/sources/experiment-sources/e61a7c5af2f5dd85c7bc49f8ea5801c0cf439914152f40c6116ab618691a6cef/source.zip) · [Training and inputs](#archived-source) (`txt08.py`) · [Statistics](#archived-source) (`score_txt08.py`) · [Run record](../../artifacts/text-pilot/txt08/run.json) · [Predictions](../../artifacts/text-pilot/txt08/predictions.npz) · [Seeds and intervals](../../artifacts/text-pilot/txt08/metrics.json) · [Log](../../artifacts/text-pilot/txt08/run.log).

Each arm and seed had 296 updates and 74,664 label presentations. The 15 fits took 1.63 seconds, preparation 13.24 seconds and main run 15.37 seconds excluding TXT07 vector precomputation and independent statistics. No RWKV training, raw review throughput —. Repeat probabilities existed in 24,782/46,522 training and 2,082/4,540 test top-five slots. Maximum test replay difference from original Instant was 0. Zeroing one history response channel changed that step’s query by 0. All test candidate orders matched TXT07. Stem refitting produced the same NumPy matrix warning as TXT07. Development predictions on both heads differed from cache by less than 1e-5. All final probabilities were finite. All 5 targeted tests passed.

<a id="txt09"></a>

## TXT09 · Semantic memory matrix

[Raw evidence](../../artifacts/text-pilot/txt09/)

### Prespecified design

Research only, with no scheduling changes. Reuse the TXT06 text-free RWKV 2026 frozen in TXT07/08 and Qwen3-Embedding-8B Q4_K_M. KARL training buckets 2–4 contain only warm families, 163 users and 9,333 labels. Development bucket 0 has 55 users and 908 second-half cold-family repeat queries. Exclude 38 and keep bucket 1 sealed. Retain the 800-event user cap. Align target stems and calibrated baselines with TXT07.

Maintain per-user matrices with exponential time constants of 1 hour, 1 day and 30 days. Write an outer product per event with counts, signed responses, repeat flags and, for repeats, actual response minus pre-answer Instant probability. Addresses combine a constant channel and unit vectors from the first 128 PCA dimensions of unique training stems. Reads and writes share addresses. Read strictly earlier cumulative state minus same-family contributions. Read all tied events before writing any. Train positive per-dimension weights and two 32-unit SiLU layers to predict logit corrections for both heads. No Top-K. Training baselines are in-sample. Test inference requires Qwen vectors.

A uses stems only, B TXT07 fixed retrieval as historical reference, C global history only, D fixed shuffled stem addresses separately within training and development vocabularies, E true addresses without semantic prediction-error writes and F the full model. C–F all retain global prediction errors. Use CPU fp32, AdamW 0.002, batch 256, 8 epochs, equally weighted two-head BCE, seeds 2026–2028, matched order and initialization and the final step. Prioritize Instant event accuracy (0.5) and report equal-user accuracy and both losses. Average seed metrics and draw 5,000 paired user resamples. Stable semantic gains require both F versus C and D accuracy 95% lower bounds above zero without worse event loss. F versus E tests additional error writes. Query-time Curve is supplementary only.

### Results

**The primary criterion failed.** F got 735, 739 and 732 Instant predictions correct across seeds. Accuracy differences were +0.37 percentage points versus C with paired user 95% interval [−0.52,+1.13] and +0.95 [−0.09,+2.02] versus D. F gained only +0.04 versus stem-only A and lost −0.18 percentage points versus TXT07 fixed retrieval B. Shuffling addresses may introduce noise, overstating gains against D alone. D uses one fixed permutation. Three seeds share the same sample.

Each arm gives event accuracy, event loss and equal-user loss in Instant / query-time Curve order. See [statistics](../../artifacts/text-pilot/txt09/metrics.json) for complete equal-user accuracy and intervals.

- A stem only, 80.95% / 79.96%, 0.382156 / 0.400786, 0.386703 / 0.416092.
- B TXT07 retrieval, 81.17% / 80.51%, 0.379367 / 0.395866, 0.386518 / 0.409821.
- C global history, 80.62% / 81.06%, 0.382407 / 0.396124, 0.389489 / 0.409000.
- D shuffled addresses, 80.03% / 80.84%, 0.382064 / 0.397064, 0.389490 / 0.412523.
- E semantic matrix storing only counts, responses and repeat flags, 80.95% / 81.17%, 0.380692 / 0.393757, 0.387961 / 0.409253.
- F full, 80.98% / 81.20%, 0.379668 / 0.391977, 0.386524 / 0.405655.

**Secondary finding.** With global history already storing errors, additionally writing them to semantic matrices (F versus E) reduced event loss for both heads on all three seeds. Instant differed by −0.001024 [−0.00163,−0.00034] and query-time Curve by −0.001780 [−0.00312,−0.00035]. Equal-user Instant differed by −0.001437 [−0.00271,−0.00030] while the equal-user Curve interval spanned zero. Instant accuracy differed by +0.04 [−0.20,+0.35] percentage points. Both heads’ event loss intervals span zero for F versus C and D. These unadjusted intervals cannot establish semantic transfer. If continued, test semantic versus random error addresses on fresh data first, matching all other channels.

### Reproduction and limitations

At the repository root use data/text-data/mps-env/bin/python -m scripts.text.txt09 and the same interpreter with -m scripts.text.score_txt09. Set VECLIB_MAXIMUM_THREADS=1 during training. Training started at ce093612ecf1b232ace6c7c46cd8abb8630e9fc5 with local changes and uncommitted implementation. [Run record](../../artifacts/text-pilot/txt09/run.json) · [Actual source snapshot](../../artifacts/sources/experiment-sources/5b0bdb4aec4bddc0cbf276a4f463c4b8f2c8cdd41b683f22a751da836f250ad2/source.zip) · [Training](#archived-source) (`txt09.py`) · [Scoring](#archived-source) (`score_txt09.py`) · [Predictions](../../artifacts/text-pilot/txt09/predictions.npz) · [Log](../../artifacts/text-pilot/txt09/run.log).

Fit randomized PCA on only 5,685 training stems. Fix addresses and decay. The readout learns diagonal weights per timescale and write channel without end-to-end address learning. Cache accumulation uses float64 and readout fp32. Storing family contributions separately for exclusion grows memory with family count. Each arm and seed took 296 steps and 74,664 label presentations. Preparation took 12.40 seconds, 12 fits totaled 4.02 seconds and the main run took 16.98 seconds excluding prior encoding and independent scoring. No RWKV retraining, raw review throughput —. Baseline refitting raised the same NumPy matrix multiplication warning as TXT07. Maximum development differences from cache were zero for both heads. Replay and masking checks showed zero difference. All 7 targeted tests passed. Independent log1p recomputation of both event losses across four trained arms differed by less than 1e-12.

<a id="txt10"></a>

## TXT10 · Do prediction errors need true semantic addresses?

[Raw evidence](../../artifacts/text-pilot/txt10/)

### Prespecified protocol

Retain [TXT09](exploration.md#txt09) global errors, other semantic channels, frozen model, three decays, PCA, KARL split and optimizer. Keep bucket 1 sealed. Use three seeds 2026–2028 per configuration, CPU fp32, batches of 256, 8 epochs and 296 steps. Training has 163 users and 9,333 labels, development 55 users and 908 targets. Change only semantic channel 4. A disables it, B writes y−p, C writes y−p with independently permuted channel addresses (fixed 3100–3111, matched reads and writes, separate training and development vocabularies), D writes p and E writes y. Skip this channel on first encounters. Pre-answer Instant p includes personal, time and card information. B and A must reproduce TXT09. Primary comparison is B−C Instant event accuracy. Average seed and permutation metrics before 5,000 paired user resamples. Report accuracy gains only if the 95% lower bound exceeds zero without worse loss. Secondary analyses cover both heads’ event and equal-user losses and B versus A/D/E. Replicate any loss signal on separate user folds. Repeated changes on the same development set cannot confirm it.

Intervene only inside B’s readout. For each query, among strictly earlier other-family events with repeat predictions, choose the highest PCA cosine and the nearest time-gap match below the candidate median in the same time bin (cutoffs 1 hour and 1 day). Hold other predictions and histories fixed. Change one prior outcome from incorrect to correct, updating global and semantic response and error contributions. Compare Instant probability changes and stratify by similarity, gap, prior probability and original surprise direction. No human intervention occurred.

### TXT10 results

Every prediction from A and B on both heads matched TXT09 bit for bit across all three seeds. Rows give Instant / query-time Curve event accuracy followed by event and equal-user losses. C averages metrics over 12 permutations and three seeds.

- A disabled, 80.95% / 81.17%, 0.380692 / 0.393757, 0.387961 / 0.409253.
- B true errors, 80.98% / 81.20%, 0.379668 / 0.391977, 0.386524 / 0.405655.
- C shuffled error addresses, 80.91% / 81.06%, 0.381067 / 0.394064, 0.388408 / 0.409625.
- D predicted probabilities only, 80.95% / 81.24%, 0.380441 / 0.393682, 0.387666 / 0.408712.
- E actual responses only, 81.02% / 81.28%, 0.380439 / 0.393712, 0.387441 / 0.407815.

B versus C Instant accuracy differed by +0.070 percentage points [−0.185,+0.316], missing the primary criterion. For all 12 permutations both event losses were lower on three-seed averages, differing by −0.001399 [−0.002165,−0.000584] and −0.002087 [−0.003496,−0.000561]. B versus D and E Instant loss intervals both span zero. Other encodings may also work.

Across 884 intervention pairs from 50 users, correcting an error raised mean target Instant probability by 0.116 percentage points for related cards and lowered it by 0.429 for lower-similarity controls, a difference of +0.545 [0.409,0.741]. Lower similarity does not guarantee unrelatedness. Gaps use only nearest within-bin matches, so facilitation cannot explain the whole contrast with certainty. Mean responses by PCA cosine below 0, from 0 to below 0.3 and at least 0.3 were −0.511, −0.228 and +0.120 percentage points. See statistics for gap, prior and surprise-direction strata. The intervention changes global and semantic response and error channels together while holding downstream state fixed. It cannot establish learning transfer.

[Implementation](#archived-source) (`txt10.py`) · [Statistics code](#archived-source) (`score_txt10.py`) · [Run](../../artifacts/text-pilot/txt10/run.json) · [Detailed statistics](../../artifacts/text-pilot/txt10/metrics.json) · [Predictions and probes](../../artifacts/text-pilot/txt10/predictions.npz) · [Log](../../artifacts/text-pilot/txt10/run.log) · [Training source snapshot](../../artifacts/sources/experiment-sources/f187404a6f967200008a9e69975610cc75c85887f720f22c4c6d358405c8917b/source.zip). Started at ce093612ecf1b232ace6c7c46cd8abb8630e9fc5 with uncommitted changes. The 48 fits took 12.16 seconds and main training 29.42 seconds excluding existing vectors and independent statistics. Raw review throughput —. Reuse TXT09 environment and thread counts. Run python -m scripts.text.txt10 followed by python -m scripts.text.score_txt10.

<a id="txt11"></a>

## TXT11 · Replication across user folds

[Raw evidence](../../artifacts/text-pilot/txt11/)

### Prespecified protocol

This research replication follows TXT10. Use the upstream small model without KARL fine-tuning. Seal bucket 1 and exclude user 38. Evaluate buckets 0, 2, 3 and 4 in turn, training only on warm families from the other three. Within each user’s first 800 events, score second-half cold-family repeats with at least two intervening events. Pool only folds 2, 3 and 4 for primary replication to avoid dominance by the original 908 development targets. Each user appears in one evaluation fold. Overlapping training data make this internal cross-validation. Preserve family definitions, chronology and content isolation. Fit calibration, stem regression and PCA independently per fold.

Compare A with errors disabled, B with correct addresses, C with four error-address permutations (3100–3103), G global history only, T current stem only and N text-free calibration. Use TXT09 training budget and three seeds. Prioritize B versus C and A on Instant event accuracy and log loss. Resample users 5000 times. Replicated probability gains require both loss intervals below zero and consistent directions across three folds. Judge accuracy separately. Report B versus G and T and T versus N to distinguish personal history from stems. Reserve high-similarity exclusion sensitivity for follow-up. Reuse TXT06 fitted parameters only to check the old 908 targets. This is exploratory.

### Conclusions

**Writing prediction errors to corresponding semantic locations gives small, reproducible event-weighted probability gains.** Against shuffling only this channel’s addresses, true addresses improved Instant accuracy by 0.300 percentage points (95% paired user interval +0.023 to +0.670), about 3 additional correct predictions per 1,000. Against disabling this channel, accuracy rose 0.294 percentage points (−0.009 to +0.678), spanning zero. Instant losses fell against both controls in folds 2, 3 and 4, and both pooled intervals lay below zero, meeting the prespecified probability criterion. The error channel cannot take credit for the entire gain over text-free prediction.

The primary sample contains 139 users, 3,058 queries and 654 incorrect responses. Rows give event accuracy, event loss and equal-user loss in Instant / query-time Curve order. Average metrics across seeds and permutations without pooling predictions before classification.

- N text-free calibration, 83.26% / 83.06%, 0.373284 / 0.378645, 0.448208 / 0.463812.
- T current stem only, 82.86% / 83.00%, 0.368630 / 0.374855, 0.441391 / 0.458322.
- G stem plus global history, 83.59% / 83.30%, 0.365039 / 0.374300, 0.431405 / 0.446757.
- A semantic errors disabled, 83.95% / 83.41%, 0.364055 / 0.373860, 0.431542 / 0.447588.
- C shuffled semantic error addresses, 83.95% / 83.40%, 0.364069 / 0.373953, 0.431764 / 0.447871.
- B full, 84.25% / 83.79%, 0.363166 / 0.371975, 0.429884 / 0.445904.

B versus C event loss differences were Instant −0.000903 [−0.001722,−0.000166] and query-time Curve −0.001978 [−0.003629,−0.000447]. B versus A gave −0.000889 [−0.001727,−0.000165] and −0.001885 [−0.003584,−0.000367]. Equal-user Instant accuracy was 82.39% for B and 82.13% for C, differing by +0.261 percentage points [−0.028,+0.588]. Equal-user loss differed by −0.001880 [−0.004136,+0.000238]. Both intervals span zero. B gained +0.654 percentage points in event accuracy over G while the event loss interval spanned zero. Stems alone reduced event loss versus text-free prediction despite lower point accuracy.

For evaluation bucket 2, training had 164 users and 8,453 labels and evaluation 53 users and 1,204 labels. B−C Instant loss was −0.000336. Bucket 3 had 164 users and 8,999 training labels, 49 users and 998 evaluation labels, difference −0.001471. Bucket 4 had 178 users and 9,620 training labels, 37 users and 856 evaluation labels, difference −0.001038. Separately reported bucket 0 had 163 users and 9,333 training labels, 55 users and 908 evaluation labels, difference −0.002060. It stays outside the main sample. Training and evaluation users and target families were disjoint within each fold. Earlier project experiments trained on these users. This run re-split them without using those fine-tuned weights.

### Post-hoc robustness

- Across all 12 seed–permutation combinations, B had higher accuracy and lower loss on both heads pooled across three folds. Combinations are dependent. Leaving out any one user retained an Instant accuracy advantage of 0.165 to 0.332 percentage points.
- Keeping queries with no historical other-family repeat reaching Qwen or BGE cosine 0.75 against the target left 2,901 queries and Instant loss difference −0.000999 [−0.001868,−0.000205]. Removing roughly the top 10% by maximum Qwen similarity left 2,749 queries, difference −0.001001 [−0.001948,−0.000180]. Filtering occurred at query level without retraining. Cosine cannot exclude all near duplicates.
- Removing the 5 most frequent users left 2,449 queries, Instant loss difference −0.001085 [−0.002091,−0.000208] and accuracy difference +0.334 percentage points [−0.007,+0.792]. Probability loss remains the main finding.
- Intervals use fixed predictions and 5,000 paired user resamples. They omit some training-set uncertainty and have no multiplicity correction. Results support content-related predictive information that may include format, topic and scheduling differences. Actual memory transfer remains unproven and learning efficiency unmeasured. Inference still requires vectors. Keep this research out of production scheduling.

### Reproduction

Started at ce093612ecf1b232ace6c7c46cd8abb8630e9fc5 with local changes and uncommitted implementation. [Training source snapshot](../../artifacts/sources/experiment-sources/7749550b4eae5155d741dfc2f8f231d432fb5ed56e48273e764aba58419637a9/source.zip) · [Run record and user IDs](../../artifacts/text-pilot/txt11/run.json) · [Log](../../artifacts/text-pilot/txt11/run.log) · [Statistics and paired intervals](../../artifacts/text-pilot/txt11/metrics.json) · [Sensitivity](../../artifacts/text-pilot/txt11/sensitivity.json) · [Prediction directory](../../artifacts/text-pilot/txt11/).

At the repository root use data/text-data/mps-env/bin/python -m with [scripts.text.txt11](#archived-source), [scripts.text.score_txt11](#archived-source), [scripts.text.audit_txt txt11](#archived-source) and [scripts.text.verify_txt11_baseline](#archived-source) in order. Set VECLIB_MAXIMUM_THREADS=1 for training. Reuse TXT09 training parameters and 8 epochs. Folds 0, 2, 3 and 4 used 296, 272, 288 and 304 steps per arm and seed, CPU fp32 and batch 256. The 84 network fits took 15.51 seconds. The main run took 95.14 seconds including replay, stem fitting and preparation, excluding cache generation and independent checks. Raw review throughput —. Independently recomputed B−C event and equal-user accuracy and loss differed by less than 1e-12.

NumPy stem regression raised a matrix multiplication runtime warning. An [independent double-precision check](../../artifacts/text-pilot/txt11/baseline-check.json) recomputed calibration and stem regression objectives and gradients across four folds with PyTorch. Maximum absolute development prediction difference was within 8.45×10⁻¹². All 11 targeted TXT07–11 tests passed.

<a id="txt12"></a>

## TXT12 · Can lightweight similarity replace semantic addressing?

[Raw evidence](../../artifacts/text-pilot/txt12/)

### Prespecified protocol

Research only, outside scheduling. Use the TXT11 small RWKV without fine-tuning and text-free calibration from each fold’s training users. Remove Qwen stem regression. Reuse KARL user folds, seal 1, exclude 38 and cap histories at 800 events. Main folds 2, 3 and 4 contain 139 users and 3,058 second-half cold-family repeat queries. Report fold 0 separately with 55 users and 908 queries. Train only on warm families from the other three folds. Read strictly before writing in chronological order, excluding the whole target family. Only past repeats write y−p, where p is frozen pre-response Instant. Retain TXT09 decay scales of 1 hour, 1 day and 30 days and global counts, responses, repeat flags and errors. Text enters the small network only as cosine-weighted error sums per scale, excluding stem vectors and other similarity-weighted channels.

A uses global history, B legacy 64-bit SimHash, C character 3-grams, D character 2/3/4-grams, E adds word 1/2-grams, F applies TF-IDF per E channel, G uses frozen 4096-dimensional Qwen cosine as an offline reference only and H applies fixed permutations of F across distinct texts per partition (4100–4102). Separate characters and words. Apply NFKC, casefold and whitespace collapse. Characters include punctuation and words use contiguous Unicode word characters. Normalize term frequency independently per channel. Fit IDF only on distinct training stems per fold as 1+log((1+N)/(1+df)). Zero unused channels. Standardize inputs on training statistics. Two 32-unit SiLU layers correct both logits. Use CPU fp32, matched initialization and batches for 2026–2028, AdamW 0.002, batch 256, 8 epochs, equally weighted two-head BCE and the last step. Average metrics across seeds and permutations before 5,000 paired user resamples.

Primary comparisons are F versus A and H on Instant event accuracy. Stable improvement requires both 95% lower bounds positive without higher event loss. Replicated probability gains require both loss intervals below zero with consistent directions across three folds. Report other arms as exploratory to avoid post-hoc selection. Include equal-user and query-time Curve metrics. Check sparse recurrence against direct event sums and measure state arrays and update time, distinguishing offline computation from the on-device prototype. No deployment or formal validation.

### Post-hoc diagnostic design

Even raw Qwen cosine failed to beat A on Instant loss in the main experiment. Restore the TXT11 four history channels (counts, signed responses, repeats and errors), scale normalization and readout while keeping stem regression disabled. Against global history compare the equal-weight mean of five TF-IDF cosines, that kernel centered on training means and renormalized, shuffled centered addresses, raw Qwen cosine, centered Qwen cosine and TXT11 Qwen PCA 128-dimensional addresses. Fixed cosine learns only overall gains per timescale and channel. PCA retains trainable per-dimension weights. Compare centering and representation types. Exploratory diagnostics leave original criteria unchanged.

### Main results

**Prespecified criteria failed.** There were 139 users, 3,058 targets and 654 incorrect responses. F versus A Instant accuracy differed by +0.0545 percentage points with paired 95% interval [−0.3095,+0.3897], and versus H by +0.1453 [−0.2082,+0.4876]. Event loss differed by +0.000841 [−0.000690,+0.002489] versus A and +0.000117 [−0.001688,+0.001939] versus H. Instant loss differences versus A on folds 2, 3 and 4 were +0.001534, −0.000486 and +0.001412. Separate bucket 0 gave −0.000545. Results neither establish lightweight text-overlap gains nor rule out all lightweight features.

Rows give event accuracy, event loss and equal-user loss in Instant / query-time Curve order. See [main statistics](../../artifacts/text-pilot/txt12/metrics.json) for fold results, equal-user accuracy and paired intervals.

- A global, 83.07% / 83.12%, 0.371187 / 0.376721, 0.443704 / 0.457294.
- B SimHash, 82.90% / 83.07%, 0.371131 / 0.376967, 0.444054 / 0.457421.
- C character trigrams, 83.16% / 82.94%, 0.372071 / 0.377063, 0.444425 / 0.457757.
- D multiscale characters, 83.17% / 82.92%, 0.371903 / 0.377528, 0.444519 / 0.458795.
- E add word terms, 82.91% / 82.80%, 0.372498 / 0.378329, 0.444374 / 0.458591.
- F multiscale TF-IDF, 83.13% / 82.91%, 0.372027 / 0.377795, 0.445072 / 0.459212.
- G raw Qwen cosine, 83.01% / 83.30%, 0.371250 / 0.376032, 0.443122 / 0.456091.
- H shuffled TF-IDF, 82.98% / 83.09%, 0.371910 / 0.377236, 0.444346 / 0.457696.

### Diagnostic results

Restoring TXT11’s four history readouts requires a separate global control. Stem regression remains disabled. All predictions use only similarity aggregates or matrix readouts. Here the raw lightweight kernel averages five channels that entered separately in the main experiment. Rows give event accuracy and event loss in Instant / query-time Curve order. See [diagnostic statistics](../../artifacts/text-pilot/txt12/diagnosis.json) for both equal-user losses and full intervals.

- Global, 83.27% / 83.28%, 0.369496 / 0.377935.
- Raw TF-IDF, 83.36% / 83.19%, 0.369560 / 0.377189.
- Centered TF-IDF, 83.18% / 82.88%, 0.370017 / 0.378648.
- Permuted centered TF-IDF, 83.24% / 83.07%, 0.369891 / 0.378600.
- Raw Qwen, 83.38% / 83.27%, 0.369814 / 0.376520.
- Centered Qwen, 83.93% / 83.53%, 0.366269 / 0.374743.
- Qwen PCA, 84.07% / 83.63%, 0.365654 / 0.373826.

With the same four-channel readout, subtracting training means from Qwen vectors and renormalizing changed Instant event loss by −0.003545 [−0.006653,−0.000679] versus raw Qwen. Versus global history, accuracy differed by +0.665 percentage points [0.177,1.212] and loss by −0.003227 [−0.006258,−0.000488]. Loss fell on all three main folds. The equal-user loss interval [−0.009518,+0.001686] spans zero. Centered TF-IDF had higher Instant loss than global history on all three folds. Raw TF-IDF slightly reduced Curve event loss without consistent Instant improvement. PCA also changes dimensions and weight flexibility, limiting attribution to dimensionality reduction. Qwen still requires semantic vectors per card even without direct stem prediction. These post-hoc diagnostics have no multiplicity adjustment and cannot independently confirm results on a new cohort.

### State and checks

Across 35,368 history events from 139 main users, write errors on each repeat and read at 3,058 targets. Preallocate numeric state from the union of stem features each user touches. Include token IDs, three float64 accumulators, timestamps and numeric contributions for family and text subtraction. Exclude Python dictionary keys and objects, vocabulary, IDF tables, card indexes, baseline model and temporary arrays. All segment token IDs inform capacity only. Future values are never written early. Loop times exclude tokenization, index construction, model prediction and allocation, so full on-device latency remains unknown.

- SimHash median numeric state 3.2 KiB, amortized 3.84 microseconds per history event.
- Character trigrams median 89.4 KiB, amortized 4.11 microseconds per event.
- Multiscale characters median 285.7 KiB, amortized 12.00 microseconds per event (sum of three weighted channels).
- Five-channel TF-IDF median 365.3 KiB, 90th percentile 775.0 KiB, maximum 1,182.3 KiB, amortized 18.39 microseconds per event.

Offline direct batch summation and sparse lazy decay differed by at most 4.45×10⁻¹⁵ across checked SimHash, character trigram and five TF-IDF channels. Recomputed event and equal-user statistics across both heads and all main arms differed by at most 2.23×10⁻¹⁶. Text-free calibration probabilities differed from TXT11 cache by at most 6.06×10⁻⁷. The reserved bucket stayed sealed and scheduling unchanged.

### Reproduction

Started at ce093612ecf1b232ace6c7c46cd8abb8630e9fc5 with uncommitted changes. From the repository root use data/text-data/mps-env/bin/python -m with [scripts.text.txt12_replay](#archived-source), [scripts.text.train_txt12](#archived-source), [scripts.text.score_txt12](#archived-source) and [scripts.text.diagnose_txt12](#archived-source) in order. Set VECLIB_MAXIMUM_THREADS=1 for training and diagnostics. [Features](#archived-source) (`txt12.py`) · [Targeted tests](#archived-source) (`check_txt12.py`) · [Replay record](../../artifacts/text-pilot/txt12/replay.json) · [Training and fold user IDs](../../artifacts/text-pilot/txt12/run.json) · [Predictions and logs](../../artifacts/text-pilot/txt12/) · [Replay snapshot](../../artifacts/sources/experiment-sources/a568f9ba562a106ed8d537b46bb5c986f8629bf4aaa7f084e239c1cb31ae6042/source.zip) · [Training snapshot](../../artifacts/sources/experiment-sources/5b66b9d313a06850fe5e0af20d3a01639662566f30dc9a4ec3660ddb189425e6/source.zip) · [Diagnostic snapshot](../../artifacts/sources/experiment-sources/6f200fcea4e5f9be50218c8ba6685842b08f1767a58baa01c82da5288e99cc8c/source.zip).

Folds 0, 2, 3 and 4 had 9,333, 8,453, 8,999 and 9,620 training labels and 296, 272, 288 and 304 steps per arm and seed. Frozen backbone replay took 73.66 seconds. The main run took 25.77 seconds (120 fits totaled 6.91 seconds, including preparation such as vocabulary generation and state checks in the main run but excluding independent statistics). Diagnostics took 24.48 seconds (84 fits totaled 11.78 seconds). Existing Qwen cache generation was excluded. No RWKV training, raw training review throughput —.

<a id="txt13"></a>
<a id="txt14"></a>

## TXT13 and TXT14 · Reusing native hidden state

### Prespecified protocol

Research only, production unchanged. Reuse [TXT12](exploration.md#txt12) KARL four folds, upstream small weights without fine-tuning, warm training and cold test families, 800-event cap per user, exclusion of 38 and reserved bucket 1. Main folds 2/3/4 contain 139 users and 3058 targets. Report fold 0 separately with 55 users and 908 old targets. Fit text-free baseline intercept and slope on training labels per fold and reuse calibration across treatments. Target Instant only. Supplement with raw Curve from the most recent commit for that card before querying. Queries never write back. KARL deck/preset/user share one timeline and note equals card, preventing separation of actual Anki stream effects.

Encode each text independently. Apply NFKC, casefold and whitespace collapse. Hash character 2/3/4-gram counts into 128 signed BLAKE2b buckets, quantize by maximum absolute value to −7…7 at 4 bits×128 and normalize decoded vectors to unit length. Each card uses 64 bytes without vocabulary or embeddings. Three fixed shuffles permute distinct stems within each partition (5100–5102), preserving identity consistency and code distribution.

TXT13 multiplies the eight original time interpolation coefficients in the final User layer’s query branch by 1+g. A zero-initialized linear gate followed by 0.5 tanh computes g from bias, previous signed response, log time gap, similarity and its product with response. Disable it for same-family, missing or simultaneous events or absent predecessors. A has no gate, B uses time and responses, C true similarity, D shuffled similarity and E exact character trigram cosine for diagnostics. Train by linear interpolation between logits at five equally spaced anchors from −0.5 to 0.5 with fixed L2 and deterministic full-batch optimization. Replay actual gate values for evaluation. Success requires positive paired 95% lower bounds on Instant event accuracy for C versus both B and D without higher loss.

TXT14 fixes head 0 of the last User layer and folds the 128-dimensional code into a 16-dimensional unit direction. Add that direction scaled by 1/4 of each original vector norm to query r and answered-row k, modifying k before original normalization. Preserve value, decay and erase formulas with no new trainable parameters. A is original, B true reads and writes, C shuffled reads and writes, D read only, E write only and F stable random codes per text. B must meet TXT13 criteria against both A and C to claim accuracy gains. Separately check responses after removing the immediately preceding write intervention to probe beyond adjacent events. Both rounds average permutation metrics before 5000 paired user resamples and report equal-user and event metrics. Replays share the same sample.

### TXT13 results

All 3,058 main targets had an eligible predecessor, as did 11,953 of 12,135 rows in the four-fold training pool. The 10,736 stems generated 10,734 distinct nonempty fingerprints. Short-code and exact character 3-gram cosines between predecessor and target correlated at 0.655. Their feature sets differ, so this reflects more than quantization. The query gate changes Instant while leaving raw Curve unchanged. All arms got 2,546 Instant predictions correct (83.257%), with 80.178% equal-user accuracy. Curve event / equal-user losses stayed at 0.37864519 / 0.46381235.

- A ungated, Instant event-weighted / equal-user loss, 0.37328359 / 0.44820847.
- B time and responses only, 0.37319723 / 0.44806011.
- C true fingerprints, 0.37319448 / 0.44805456.
- D mean of three permutations, 0.37319542 / 0.44805704.
- E exact trigrams, 0.37319632 / 0.44805796.

C reduced event loss by 0.00008911 versus A. B already reduced it by 0.00008636. C gained only another 0.00000275 over B, with mean absolute probability change 0.00078 percentage points. C versus D differed by −0.00000093 with interval [−0.0000019024,+0.0000000019] spanning zero. Accuracy missed the criterion. The text-free gate drove the largest change, limiting attribution to text. Each gate per fold trained for 150 full-batch Adam steps at learning rate 0.025 with summed loss plus 0.5×sum of squared weights and 5 coefficients. Anchors serve fitting only. Evaluation replays the actual interpolation gate.

**Post-hoc reachability check.** Replay each target at five fixed mixing changes of −50%, −25%, 0, +25% and +50%. Even selecting a level after seeing the answer flipped 0 classifications among 3,058 targets. Per-question probability ranges averaged 0.0943 percentage points and peaked at 1.051 percentage points. See [raw statistics](../../artifacts/text-pilot/txt-native/reachability.json). This constrains only the specified layer, five levels and current threshold. Continuous parameters and multilayer changes have no theoretical bound from this check. Runtime was 30.08 seconds.

### TXT14 results

Every Instant classification matched baseline across arms. Rows give Instant event / equal-user loss followed by raw Curve event / equal-user loss.

- A no intervention, 0.37328359 / 0.44820847, 0.37864519 / 0.46381235.
- B true reads and writes, 0.37327603 / 0.44813974, 0.37872247 / 0.46391700.
- C shuffled, 0.37327964 / 0.44820089, 0.37864967 / 0.46393646.
- D read only, 0.37327616 / 0.44814632, 0.37864519 / 0.46381235.
- E write only, 0.37328447 / 0.44820522, 0.37872247 / 0.46391700.
- F random codes, 0.37327507 / 0.44819996, 0.37865224 / 0.46391716.

True reads and writes changed Instant event loss by −0.00000756 [−0.00002332,+0.00000863] versus original and −0.00000361 [−0.00001780,+0.00001112] versus shuffled. Random codes had a slightly better point estimate. True reads and writes beat read-only by just 0.00000013 while raw Curve worsened by 0.00007727. The criterion failed.

The alternating probe enables reads and writes only at even indices starting at 0. Compare even targets against read-only, matching current read vectors while leaving the immediately preceding write key untouched. Of 1,563 targets, 1,442 changed probability by more than 1e-6, with mean absolute change 0.00396 percentage points and no classification flips. Earlier writes can have persistent effects. The probe cannot separate contributions from same-card history, other cards and later Deck state or establish learned semantic matching.

### Cost and reproduction

Started at ce093612ecf1b232ace6c7c46cd8abb8630e9fc5 with local changes and uncommitted implementation. Freeze upstream weights. Use CPU fp32, batches of 8 users, chunks of 32 events and float64 calibration and gate fitting. Folds 0/2/3/4 have 9,333 / 8,453 / 8,999 / 9,620 training rows and 908 / 1,204 / 998 / 856 test rows. Separate main and old folds and resample users 5,000 times. TXT13 and 14 share the baseline without Qwen or new RWKV training. Raw training throughput —.

Independent encoding and decoding took 1.34 seconds. Full two-head replay generated the first 11 steps’ cache in 57.17 seconds including input preparation and encoding. Maximum difference from TXT12 uncalibrated predictions was zero. Separate two-layer replay differed by at most 4.77×10⁻⁷. Treatment arms apply logit differences relative to this replay to one calibrated baseline. TXT13 training anchors took 21.35 seconds and fitting and evaluation 43.81 seconds. TXT14 evaluation and probes took 53.12 seconds. Timings exclude independent statistics and post-hoc diagnostics. Experimental caches only reduce repeated computation. Full client latency remains unmeasured. TXT13 needs only the previous fingerprint and metadata. TXT14 preserves matrix size, but changing writes prevents direct reuse of old state as new state.

Use data/text-data/mps-env/bin/python -m with [scripts.text.txt_native](#archived-source), [scripts.text.txt13_grid](#archived-source), [scripts.text.txt13](#archived-source), [scripts.text.txt14](#archived-source), [scripts.text.score_txt_native](#archived-source) and [scripts.text.txt13_ceiling](#archived-source) in order. [Last two layers replay](#archived-source) (`txt_native_tail.py`) · [Tests](#archived-source) (`check_txt_native.py`) · [Statistics and intervals](../../artifacts/text-pilot/txt-native/metrics.json) · [Predictions, failures and retry logs](../../artifacts/text-pilot/txt-native/) · [Prefix snapshot](../../artifacts/sources/experiment-sources/d6ba1411e54ad015042b90a6cdbf13ed058c63ec6fc3f8e01a02d6032cc6bf68/source.zip) · [Anchor snapshot](../../artifacts/sources/experiment-sources/58d4f3fd2a8e3bec24530165d3f19475607fbff29f6a29f10254f07c2da83c43/source.zip) · [TXT13 snapshot](../../artifacts/sources/experiment-sources/e446f4f4bbcde0ea2a68e7ea527e8a525e88bdeb4522141c2b984767ef19dd61/source.zip) · [TXT14 snapshot](../../artifacts/sources/experiment-sources/dfe9431ed82d0e80097650ec2da931d9d24665cab0219a03e227e1b1127729f7/source.zip).

<a id="txt15"></a>

## TXT15 · Learning feature reads and writes on frozen native state

[Raw evidence](../../artifacts/text-pilot/txt15/)

### Prespecified protocol

Offline research only. Production stays unchanged. Reuse [TXT13–14](exploration.md#txt13) frozen upstream small backbone, independent 64-byte signatures, first 11 steps’ cache and shared text-free calibration fitted on training users. Exclude KARL user 38 and seal bucket 1. Rotate buckets 0, 2, 3 and 4, training on warm families from the other three. Within each user’s first 800 events evaluate second-half cold-family repeat queries. Main folds 2/3/4 have 139 users and 3,058 targets. Report original development fold 0 separately with 55 users and 908 targets. Training labels per fold are 9,333, 8,453, 8,999 and 9,620.

Adjust query-row r and pre-normalization response-row k independently for four heads in the last User layer. Directions are unit vectors from a shared bias-free 128→16 linear projection. Residual amplitude equals each head’s original norm times an independent tanh gate. There are 2,056 parameters and no new recurrent state. Retain random entity codes. Compare A original model, B true fingerprints, C randomly permuted fingerprints and D fixed independent random codes per question. Train B/C/D separately with matched initialization and batch order. Replay B’s learned weights with write or read gates disabled separately to diagnose contributions. All three arms exclude Qwen and auxiliary retrieval.

Use CPU fp32, length-grouped batches of up to 8 users, 32-step truncated backpropagation and forward state carried across chunks. Update once after each group for 3 epochs with AdamW, projection learning rate 0.01, gate learning rate 0.05, initial gate parameters 0.05 and gradient norm cap 1. Optimize calibrated Instant BCE and report raw Curve as secondary. Avoid test-based checkpoint selection. Use seeds 2026–2028, varying permutations and independent random codes per seed. Average seed metrics before 5,000 paired user resamples. Primary success requires positive 95% lower bounds for all three Instant event accuracy contrasts of B versus A, C and D without higher loss. Also report both heads’ event and equal-user losses, gate strengths and actual probability changes. No formal validation occurred.

### Results

**The accuracy criterion failed.** True codes substantially changed probabilities without reliably improving accuracy. The baseline got 2,546 of 3,058 main-fold reviews correct. True reads and writes for seeds 2026/2027/2028 corrected 3/1/3 errors and introduced 6/5/6, reducing correct predictions by 3/4/3. B versus A Instant event accuracy differed by −0.109 percentage points with paired user 95% interval [−0.268,+0.041]. Event loss differed by +0.000012 [−0.000523,+0.000495] and equal-user Instant loss by −0.001454 [−0.003669,+0.000851]. Neither gain nor consistent deterioration was established.

Rows give Instant event accuracy, Instant / Curve event loss and Instant / Curve equal-user loss. Average metrics across three seeds without pooling probabilities. Read-only and write-only reuse B’s weights without separate training.

- A original model, 83.257%, 0.373284 / 0.378645, 0.448208 / 0.463812.
- B true codes, 83.148%, 0.373296 / 0.378882, 0.446754 / 0.464033.
- C permuted codes, 83.083%, 0.374190 / 0.378345, 0.445894 / 0.463308.
- D random codes, 83.203%, 0.373707 / 0.378725, 0.449171 / 0.462944.
- R read only, 83.192%, 0.373187 / 0.378645, 0.447240 / 0.463812.
- K write only, 83.246%, 0.373325 / 0.378882, 0.448202 / 0.464033.

B versus C Instant event loss differed by −0.000894 [−0.001608,−0.000275] and versus D by −0.000411 [−0.001016,+0.000116]. C permutes separately within training and evaluation text sets. Identical texts may map differently across sets. D uses independent random codes determined by text and seed. B versus A event loss differences on folds 2/3/4 were −0.000043, −0.000351 and +0.000514. Old development fold 0 gave −0.000233 with unchanged accuracy. Beating C alone cannot establish cross-card transfer.

On the main sample B versus A Instant probability changed by 0.423 percentage points on average in absolute terms, peaking at 7.21 percentage points. Read-only and write-only averaged 0.363 and 0.064 percentage points. Mean absolute true-code read and write gates on main folds were 0.663 and 0.397. Disabling writes lowered estimated Instant event loss by 0.000108 with an interval spanning zero. Read-only leaves Curve unchanged. B and write-only have identical Curve. The previous round modified one head. This round changed head count, projection and gate strength together, so training alone cannot explain larger fluctuations. Only Instant was optimized. Curve was secondary. Results do not warrant further backbone unfreezing. The reserved bucket and production model remain untouched.

### Reproduction and checks

Started at ce093612ecf1b232ace6c7c46cd8abb8630e9fc5 with uncommitted changes. [Training source snapshot](../../artifacts/sources/experiment-sources/43b1c5b857350e5094fbd5023e4256d56419ca0e539c663d4674d262b32f7f67/source.zip) · [Training script](#archived-source) (`txt15.py`) · [Scoring](#archived-source) (`score_txt15.py`) · [Tests](#archived-source) (`check_txt07_16.py`) · [Training and user IDs](../../artifacts/text-pilot/txt15/run.json) · [Both heads’ metrics and intervals](../../artifacts/text-pilot/txt15/metrics.json) · [Weights, predictions and logs](../../artifacts/text-pilot/txt15/).

Using the TXT13 prefix cache, run VECLIB_MAXIMUM_THREADS=1 data/text-data/mps-env/bin/python -m scripts.text.txt15 and then -m scripts.text.score_txt15 with the same interpreter. Use single-threaded CPU and backpropagate chunk by chunk within groups. Discard state across user groups after updates. Buckets 0/2/3/4 used 63/63/63/69 steps per fold, seed and arm, totaling 36 fits, 2,322 steps and 982,935 label presentations. The training loop took 973.62 seconds for 2,637,171 cached real reviews (about 2,709 per second, last two layers only, skipping trailing chunks without remaining labels). Post-training replay took 94.77 seconds. The main run took 1,077.02 seconds including preparation and saves, excluding existing prefix generation and independent statistics. The first run failed when invoking an upstream weights-only module before any parameter update. Restarted from scratch with upstream linear computation, preserving failure logs. Zero-change replay across four folds had maximum probability error within 4.77×10⁻⁷. All 24 targeted tests passed. Recomputed B/C/D losses for both heads and aggregations differed by less than 1e-12.

<a id="txt04-teacher"></a>

## TXT04 first-layer initialization

`artifacts/text-pilot/txt04-teacher.pt`, SHA-256 `662b265d49e72c307c85dee6127617a4af9cf8529fceed56b4bfdaed465bb16c`, contains only four CPU float32 tensors. The sibling `.json` records the run command, pinned teacher hashes, split and corpus digests, versions, diagnostic, Git revision, and archived source snapshot. Both files are local and ignored. No strings, sketches, embeddings, decoder weights, or examples are saved.

**Membership.** The builder calls the unchanged TXT03 `load_windows()` and requires its existing train digest `7db0e24f281d0c4d970a02887442ffd273571d4d56ca050c5b30295804b0e87e` from `karl-mps-pair.json`. The loader constructs its usual splits; the teacher discards the test split and uses only the training user and signed bits. It reconstructs each required sketch from the same user's earliest 800 presentations, without reading responses in the reconstruction. All four positions of each training window are warm by the TXT03 family rule. Every required `(user, sketch)` must resolve; two distinct candidate strings for one required sketch are fatal, including ambiguity within a capped user prefix. No reserve or test user is queried for reconstruction or embedded. The resulting 4,104 windows from 136 users give 3,525 distinct texts, each included exactly once per epoch in the artifact fit.

**Predeclared diagnostic.** Sort distinct train sketches by unsigned big-endian bytes. Hold out those with `int.from_bytes(sha256(sketch).digest(), 'big') % 10 == 0`. Fit for 40 epochs on the remainder and evaluate mean cosine on held-out contents against the normalized fit-subset mean teacher. No selection or early stopping. The student scored **0.14572**, below the mean baseline **0.17568** (3,159 fit, 366 held out). This measures generalization to other train-window texts, not to unseen families or review outcomes. Restart from the identical initialization and train on all 3,525 contents for the export. No downstream model-quality evaluation was run.

**Fit.** Use [the earlier pinned local MiniLM worker](#text-semantic) with its unchanged per-text tokenization, mean pooling and unit normalization. The student uses the same centered SiLU hidden layer as inference, plus an auxiliary `Linear(32,384)` and L2 normalization. Minimize `1 - mean(paired cosine) + 0.1 * cross_entropy(student @ teacher.T / 0.1, diagonal_indices)`. Shuffle with a dedicated PyTorch generator, seed 2026; batches of 64 including the remainder, AdamW at 0.003 with default weight decay 0.01. Both teacher and student use CPU, one compute thread each. Review labels, test targets, and the downstream projection are not used.

**Reproduce.** From the repo root with the pinned KARL shard and local teacher assets in place, use the earlier semantic interpreter for ONNX. Use a fresh output path; the runner refuses overwrite. It passes strings and target vectors only through local process pipes.

```sh
uv run --offline --no-project --python 3.12 --with torch==2.9.1 --with numpy==2.2.6 --with scipy==1.15.3 --with pyarrow==26.0.1 python scripts/text_feature_teacher.py --teacher-python /var/folders/f0/dh90nqcx6rsgf1558f91wmz40000gn/T/opencode/semantic-venv/bin/python --output artifacts/text-pilot/txt04-teacher-repeat.pt
shasum -a 256 artifacts/text-pilot/txt04-teacher-repeat.pt
```

**Load.** Construct both arms identically; select `prefix = 'init_'` for the exact matched untrained first layer, or `''` for the distilled first layer. Both layers remain trainable. Apply at every position to the TXT03 signed bits, not the packed bytes. The zero projection makes the initial contribution zero in both arms; centering keeps absent/all-zero input at zero as the layers train.

```python
import torch
from torch import nn
from torch.nn import functional as F

state = torch.load('artifacts/text-pilot/txt04-teacher.pt', map_location='cpu', weights_only=True)
first = nn.Linear(64, 32)
prefix = ''  # 'init_' for control
first.load_state_dict({k: state[prefix + k] for k in ('weight', 'bias')})
projection = nn.Linear(32, latent, bias=False)
nn.init.zeros_(projection.weight)
# Register both layers on the model before moving it to the target device.
text_delta = projection(F.silu(first(bits)) - F.silu(first(torch.zeros_like(bits))))
```
