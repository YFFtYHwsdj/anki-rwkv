# KARL, XES and cross-domain experiments

<a id="archived-source"></a>

**Archived source** · The scripts, commands and batch files on this page refer to `scripts/text/` in the [full snapshot before consolidation](../../artifacts/sources/experiment-sources/9e90cd4efd0125d388fed2a46c811e5a6708832bd1708ef0ea2d08eceef35a03/source.zip). Use a separate copy with the original directory layout. For the exact revision of each run, see its section and [experiment-sources](../../artifacts/sources/experiment-sources/). The [unified specification](SEMANTIC_ARCHITECTURE_SPEC.md) lists current entry points.

This page covers data preparation, tied timestamps, cold-family splits and transfer experiments. Each dataset section defines first encounters, repeats and labels.

## Contents

- [Text review data: local research handoff](#text-data)
- [Additional learning datasets · DQ08](#text-kt-data)
- [KARL-NG01 · Training a character-similarity RWKV from scratch](#karl-ng01)
- [Related cards in KARL: an existence check](#karl-related-cards)
- [KARL-XES01 · Bidirectional transfer](#karl-xes01)
- [XES01 · Related responses and per-card weighting on XES3G5M](#xes01)
- [XES02 · Separate contributions of knowledge concepts and question similarity](#xes02)
- [XES03 · Character overlap versus Qwen with concepts held fixed](#xes03)
- [XES04 · Character overlap versus Qwen without concepts](#xes04)

## Experiment records

These records preserve the original samples, decision criteria, timing and statistical conventions.

<a id="text-data"></a>

## Text review data: local research handoff

### Ready in this workspace

2026-12-07 · [Three additional local learning datasets](datasets.md#text-kt-data) — XES3G5M, Adaptive Geography Practice and Eedi. Separate question-level Parquet exports, binary outcomes, source splits and timestamp audits. No training.

Current access check (2026-12-06; supersedes the pilot-time access notes below): the full public KARL train shard is in `data/text-data/karl-release/data/train-00000-of-00001.parquet` (123,143 rows verified from Parquet metadata). The complete Anki Language Learning research tables are in `data/text-data/anki-language-learning/` (678,382 review, 96,259 card and 66,224 note JSONL lines, before filtering or joins). Both downloads use the pinned revisions below. No learner profiles were requested. One partition (`revlogs/user_id=1/data.parquet`) was downloaded from each Revlogs release: the original at `75299740cff05894ef42d7ad990666691efdd2da` into `data/text-data/anki-revlogs-10k/`, and the separately authorized timestamp variant at `93a7e8242690022d75943f67943901f81c556b0e` into `data/text-data/anki-revlogs-10k-id/`. The timestamp partition contains 22,430 rows and the `review_time` column, verified from Parquet metadata. Neither Revlogs release was downloaded in full. These are acquisition checks, not model results.

Use **`data/text-data/karl-8windows.jsonl`** for a multi-user ingestion pilot. It contains 800 real reviews from 16 users, 758 user-card pairs, all with text, 320 incorrect and 480 correct. SHA-256 `a9cb8df5fd2e5c5f4a48fc07f2b973ee3a47066596c8f43e0a077424cae6ca7e`. For repeated reviews of one learner, **`data/text-data/karl-pilot.jsonl`** has 2,000 reviews of 588 user-card pairs, all with text, 644 incorrect and 1,356 correct. SHA-256 `ca770969f0c62c21d2bc12986c4c6f5ed3269e86b306d0a45a1284669623bfbb`. Both files are Git-ignored, mode 0600 on this machine. Do not combine them without accounting for overlap: both include the first 100 rows. No training or evaluation was run on either file.

```sh
python3 -m scripts.text.text_data karl --local-research --rows 800 --windows 8 --output data/text-data/karl-8windows.jsonl
python3 -m scripts.text.text_data karl --local-research --rows 2000 --output data/text-data/karl-pilot.jsonl
```

Commands refuse to overwrite an existing output. The first selects eight 100-row windows evenly spaced by source row index including the beginning and end of the official `default/train` split; the second selects its first 2,000 rows. The client requests at most 100 rows per page, verifies the revision on every response and rejects truncated cells. No full Parquet shard, account information or raw response was saved. Windows are partial histories, not a representative cohort; even consecutive events for a learner can straddle an omitted stretch. Do not infer that an unseen earlier review never occurred. Use user-disjoint splits for unseen-learner tests. Neither file supports claims about four-button prediction.

**Canonical JSONL:** exactly `user` (source-prefixed string), `card` (user-prefixed string; identifier components percent-escaped), `time` (integer Unix seconds), `rating` (integer 1..4), `text` (string or null). Sort by user then source timestamp before dropping milliseconds; exact ties preserve source order, not an inferred order. A shifted epoch timestamp in Anki Language Learning is not a real calendar date. No profile, demographic, deck label or history-derived feature is emitted. Treat HTML in source text as data, not executable markup. Local research access does not imply permission to redistribute rows, publish checkpoints, reidentify users, or use data commercially. Do not stage samples or raw files.

### KARL

Shu, Balepur, Feng and Boyd-Graber, [*KARL: Knowledge-Aware Retrieval and Representations aid Retention and Learning in Students*](https://aclanthology.org/2024.emnlp-main.784/), EMNLP 2024, DOI `10.18653/v1/2024.emnlp-main.784`. The [paper's repository](https://github.com/Pinafore/fact-repetition#content-aware-data) explicitly links the [authors' ungated release](https://huggingface.co/datasets/nbalepur/KARL). [Release metadata and schema](https://huggingface.co/api/datasets/nbalepur/KARL), revision `198aa632c0e8dca71c579f0647041d27d479a9e7`: 123,143 study records. Appendix A describes the English quizbowl-derived flashcards, correctness records and 543 participants; the paper reports IRB approval. The release metadata lists no dataset license, and the code license is not a data license. The authors expressly released content for public research use; this handoff is a bounded local research pilot, not a clearance for broader reuse or redistribution. Seek separate permission for that.

Mapping: `user_id`, `card_id`, `utc_datetime` (UTC), `card_text` (verbatim released content), Boolean `response` (this study's outcome). **False maps to 1, true to 3.** They are incorrect/correct, not observed Anki buttons. Do not substitute `correct_on_first_try`, `usercard_previous_study_response`, a recall probability, or the day-only `utc_date`. Both real files were independently checked for the five keys, user namespaces, integer seconds, chronological order, text presence, and label counts.

### Anki Language Learning

The [depositor's card](https://huggingface.co/datasets/nekear/anki-language-learning) and [release inventory](https://huggingface.co/api/datasets/nekear/anki-language-learning), revision `849d482dbf4691ec770158d26ae1fcd31616b1a7`, document eight learners' explicit consent to release retained notes, cards and reviews. Profile consent was separate; no profile is needed here. Fields could be excluded before submission. A [University of Galway Master's study and participant information sheet](https://github.com/nekear/vocabulary-acquisition-survey/blob/main/content/overview.md) describes the collection. The dataset card refers to a paper but gives no title, DOI or link; a published primary paper was not verified. The survey app's MIT license is not a license for contributed note content. The dataset has an HF information-sharing gate and no explicit license on the public card. Use only after the account holder accepts the gate and confirms permitted use under the actual conditions. No credentials were available here; no gated files were fetched.

Place authorized release files in `data/text-data/anki-language-learning/`: `reviews.jsonl` (`learner_id`, `card_id`, `timestamp_ms`, `rating`, `review_type`), `cards.jsonl` (`learner_id`, `card_id`, `note_id`), `notes.jsonl` (`learner_id`, `note_id`, `fields`). Only these three tables are read. `--rows` caps source reviews before filtering; card/note files are scanned locally, retaining only matching keys. Drop rating 0 and manual/rescheduled review types 4/5. Keep actual ratings 1 Again, 2 Hard, 3 Good, 4 Easy. Join on both learner and ID at each step. Text joins nonblank, non-null released note fields in source order with newlines, or null for a missing join or empty note. These are raw HTML note snapshots, not historical card fronts: templates were not collected, and edits can postdate a review. Never reconstruct withheld fields. Source times are shifted by an undisclosed whole-week constant per learner: intervals and weekday/time are preserved, but absolute dates and cross-learner calendar comparisons are invalid.

```sh
python3 -m scripts.text.text_data anki-language --local-research --input data/text-data/anki-language-learning --rows 2000 --output data/text-data/anki-language-pilot.jsonl
```

### Anki Revlogs 10k

The [original primary release](https://huggingface.co/datasets/open-spaced-repetition/anki-revlogs-10k), [dataset DOI](https://doi.org/10.57967/hf/3435) and [builder](https://github.com/open-spaced-repetition/anki-revlogs-dataset-builder) document a gated dataset sampled from collections with at least 5,000 revlogs. The DOI identifies the dataset, not a paper; the card does not identify a primary publication. `revlogs/user_id=N/data.parquet` has `card_id`, `day_offset`, `rating`, `state`, `duration`, `elapsed_days`, `elapsed_seconds`; the card and deck tables contain ID relationships, **not text**. Relative days or per-card elapsed seconds cannot be converted to Unix seconds. The adapter deliberately rejects the original schema rather than inventing dates or joining unrelated deck text.

Only the [same collection's timestamp variant](https://huggingface.co/datasets/open-spaced-repetition/anki-revlogs-10k-id) supports canonical time. An authorized local partition with `review_time` provides estimated card-show epoch milliseconds (answer timestamp minus recorded duration). Preserve observed `rating`, use `card_id`, and always emit `text: null`. This is a timing/no-text control only. The HF gate and custom `anki-revlogs-10k` license apply; consult the actual terms and the [repository rights notice](../../WEIGHTS-NOTICE.md). No public redistribution; other uses require Anki permission. Use the [existing gated downloader instructions](../GPU_TRAINING.md#download-the-selected-users) for authorized partitions; no gate was accepted or bypassed here.

```sh
python3 -m scripts.text.text_data anki-10k --local-research --input data/anki-revlogs-10k --user 1 --rows 2000 --output data/text-data/anki-10k-control.jsonl
```

The 10k command requires `pyarrow`; the other two use only Python's standard library. The Anki paths above are expected inputs/outputs, not available pilot files. The Anki adapters were exercised on synthetic rows for learner-scoped joins, missing text, manual rows, bounded reads and rejection of the original relative-time schema; neither gated dataset was tested on participant data in this checkout.

<a id="text-kt-data"></a>

## Additional learning datasets · DQ08

Prepared locally on 2026-12-07. Git ignores all three directories under `data/text-data/`. Each contains original copies in `raw/`, file hashes verified against the downloads in `raw-sha256.json` and full-table statistics in `audit.json`. The download directory was untouched. No training, new embeddings, external data transfers or production Anki integration took place.

### Common reading conventions

The five event tables contain 32,887,066 physical rows in total, before any cross-task deduplication. Keep IDs separate by dataset and task. Fields are user_id, item_id, time_ms and correct, plus a source-specific fold or mode. The binary correct field takes 0 or 1, unlike Anki’s four ratings. Preserve source precision. Encode dates without time zones as wall-clock milliseconds without inferring absolute times across platforms. Use a stable time sort within users. File order must never let tied events see each other’s responses. Predict the entire timestamp group before committing state. No direct conversion to the old trainer’s five-field JSONL was performed.

For each user–item pair, repeat counts events after the first, positive_gap counts only strictly positive gaps between consecutive attempts, and repeat_24h counts gaps of at least 24 hours. Within each user and timestamp, tied_followers counts all rows after the first. Statistics use all users and full histories without model training. Store items separately from events and treat question text strictly as data.

### XES3G5M

The [release repository](https://github.com/ai4ed/XES3G5M) and [authors’ dataset description B.6](https://papers.nips.cc/paper_files/paper/2023/file/67fc628f17c2ad53621fb961c6bafcaf-Supplemental-Datasets_and_Benchmarks.pdf#page=9) specify MIT. The original `xes3g5m/raw/XES3G5M.tar` retains question images, embeddings, concept-level files and windowed data. Only train_valid_sequences_quelevel.csv and test_quelevel.csv under question_level were read. Padding and selection masks were checked and 1,746,626 padding positions removed. Test sliding windows and concept-expanded tables were excluded to avoid double counting.

- `train_valid.parquet` retains folds 0–4 with 14,453 users, 4,446,374 events and 7,618 questions. Of 146,911 positive-gap repeats, 43,969 were at least a day apart. Each user belongs to one fold.
- `test.parquet` retains fold −1 with 3,613 users, 1,102,810 events and 7,052 questions. Of 36,933 positive-gap repeats, 10,636 were at least a day apart. No users overlapped with training. Only structure and aggregates were checked. No tuning used these data.
- `items.parquet` links content and options_json by item_id and excludes answer keys and explanations. The bank has 7,652 nonempty stems and 7,239 distinct exact strings. Events reference 7,651 question IDs. The word image occurs in 2,189 stems, a rough indicator of image dependence.

Prioritize this dataset for testing semantic relationships. Training has 2,284,459 tied followers and test has 569,744. The 7 test timestamps before 2018 remain unchanged. Check masking of simultaneous events, duplicate stems and missing images on training folds first. Sliding windows are dependent, and a question ID alone does not define a unique semantic family.

### Adaptive Geography Practice, 2015-05-21

Papoušek, Pelánek and Stanislav, Adaptive Geography Practice Data Set. The README in `adaptive-geography/raw/2015-05-21.zip` specifies [ODbL](https://opendatacommons.org/licenses/odbl/) for the database and [DbCL](https://opendatacommons.org/licenses/dbcl/) for individual contents. All four extracted files were checked against the user’s extracted directory. The README reports 10,087,306 responses and 1,459 geography items. We use the observed CSV counts of 10,087,306 lines including the header, 10,087,305 data rows and 1,458 places actually queried.

`answers.parquet` contains 91,331 users. item_id is place_asked. A response is correct if place_answered matches it. The 281,706 unanswered rows count as errors. In mode 1 users select a place on a map, and in mode 2 they select its name from the map. By place, 6,150,481 reviews have positive gaps and 508,754 have gaps of at least a day. Separating modes gives 5,427,301 and 500,983 respectively. All places join to id in `place.parquet`. `place_type.parquet` is also available. Derived tables omit IP addresses, countries and specific incorrect choices.

Suitable for studying retention intervals and transfer across question formats. A place name alone cannot reproduce the original prompt. Format, map and choices may affect difficulty. There is no predefined train/test split. Keep the original table and split users separately before experimenting.

### Eedi · NeurIPS 2020 Education Challenge

[Wang et al., release and terms of use](https://www.eedischool.com/projects/neurips-education-challenge). CC BY-NC-ND 4.0 prohibits commercial use and distribution of modified versions. Question images are for model training only and may not be printed or shared. Only local originals and checksums were retained, without image extraction or OCR. All four subdirectories of `eedi-2020/raw/` remain intact. Derived events exclude student profiles, test answers, confidence, correct options and actual selections.

- `train_1_2.parquet` contains 118,971 users, 27,613 questions and 15,867,850 events. The join alone skipped 7 timestamp metadata rows missing AnswerId. Remaining keys were unique and every training response matched a timestamp.
- `train_3_4.parquet` contains 4,918 users, 948 questions and 1,382,727 events. User–question pairs are unique within each training table, so same-question review intervals are unavailable.
- `items_1_2.parquet` and `items_3_4.parquet` store question IDs and subject_ids for their respective tasks. Subject names are in the original metadata/subject_metadata.csv. Keep task namespaces separate and avoid assigning images directly to 1/2 by number.

The subject hierarchy supports cross-question prediction controls. Repeat-review experiments cannot transfer directly. The tables have 6,128,378 and 666,111 tied followers respectively.

### Reproduction

Place the originals as above and run from the repository root. By default only the current user can read or write exports. Existing tables are reused only if their contents match.

```sh
data/text-data/mps-env/bin/python -m scripts.text.prepare_kt_data xes3g5m adaptive-geography eedi-2020
data/text-data/mps-env/bin/python -m scripts.text.check_kt_data
```

Run the [preparation script](#archived-source) (`prepare_kt_data.py`) and [read-back check](#archived-source) (`check_kt_data.py`) locally only. Keep originals, derived tables and row samples out of commits.

<a id="karl-ng01"></a>

## KARL-NG01 · Training a character-similarity RWKV from scratch

[Raw evidence](../../artifacts/text-pilot/karl-ng01/)

Use the [TXT43](covariance.md#txt43) user and family splits, exclude user 38, keep bucket 1 sealed and cap each history at 800 events. Held-out folds 2, 3 and 4 contain 1,204, 998 and 856 cold-family targets respectively, totaling 139 users, 3,058 targets and 654 failures. Train on warm families from the remaining development buckets.

Reuse [TXT32](covariance.md#txt32) random initialization for all parameters and three-head BCE weights of 0.25, 0.5 and 0.25. The input projection now has 42 dimensions. A and N both have six sets of history counts and accuracy rates. Only N includes the mean, standard deviation, maximum and two exponentially weighted means of [XES03](datasets.md#xes03) Jaccard similarity over character bigram and trigram sets. Split three time windows by first encounters and repeats, excluding same-family, simultaneous and future events. First queries have no previous timestamp, so their earlier window includes all history. Relations enter the backbone at each query and response. Inputs exclude manual concepts, absolute text vectors and external encoders.

Six single-threaded CPU FP32 processes used seed 2041 and four users per batch. Truncate gradients every 64 steps and carry state forward. Use Adam at 0.001, gradient clipping at 1 and three fixed epochs, evaluating the last. Training folds 2, 3 and 4 had 22,941, 24,115 and 26,570 raw events per epoch and 8,453, 8,999 and 9,620 supervised targets. Each arm took 123, 123 and 135 updates respectively. Check initial parameter hashes, user order and labels between arms for each fold.

### Results

Each group reports accuracy, LogLoss and AUC in order. N−A loss differences use 100,000 paired user bootstrap samples. The 95% intervals have no multiplicity adjustment and reflect only evaluation-user variation. Instant is primary. The other two heads are exploratory.

#### instant

A 78.6135% 0.519356 0.538920

N 78.6135% 0.516540 0.544744

Loss difference -0.002815 [-0.007558, +0.001228]. Equal-user difference -0.007397. Fold differences -0.003645, -0.005995 and +0.002058.

#### curve

A 78.3846% 0.531865 0.549196

N 78.3846% 0.524661 0.556290

Loss difference -0.007204 [-0.014320, -0.000013]. Equal-user difference -0.008851. Fold differences -0.016583, -0.000243 and -0.002128.

#### query

A 78.3519% 0.531403 0.549234

N 78.4500% 0.522823 0.559021

Loss difference -0.008580 [-0.015789, -0.001297]. Equal-user difference -0.009622. Fold differences -0.017967, -0.001494 and -0.003636.

### Interpretation and cost

Across three folds A processed 220,878 raw inputs and 81,216 supervised targets in 725.339 training process-seconds at 304.52 inputs per process-second. Startup and loading took 2.849, evaluation 32.147 and the total including saves was 760.390 process-seconds.

Across three folds N processed 220,878 raw inputs and 81,216 supervised targets in 730.405 training process-seconds at 302.40 inputs per process-second. Startup and loading took 2.863, evaluation 31.224 and the total including saves was 764.536 process-seconds.

Both Instant arms classified every target as a success, so accuracy reflects prevalence alone. The direction reversed on fold 4. Most raw Curve improvement came from fold 2. Discrimination under this short budget was too weak to establish whether character features transfer or are ineffective. Prioritize full fine-tuning from released weights under the same budget to measure incremental value over a strong baseline.

Preparation took 4.375 seconds and scoring 0.643 seconds. Summed concurrent process times differ from wall time. Run bash scripts/text/run.sh karl_ng01 from the repository root. See [training](#archived-source) (`karl_ng01.py`), [scoring](#archived-source) (`score_karl_ng01.py`) and [results](../../artifacts/text-pilot/karl-ng01/metrics.json).

Processes started at ce093612ecf1b232ace6c7c46cd8abb8630e9fc5 with uncommitted changes.

- [2041_4_A, 2041_3_N, 2041_2_A, prepare, 2041_2_N, 2041_3_A, 2041_4_N](../../artifacts/sources/experiment-sources/c89fcfdd1ebf5b0c760e4780c422e399c9f726e328f88bec6626b411d926c0ae/source.zip)
- [metrics](../../artifacts/sources/experiment-sources/17416f051265fe15ab16c6a4864354d797f176e2de65e1312c09beaabe2f64a2/source.zip)

<a id="karl-related-cards"></a>

## Related cards in KARL: an existence check

Yes. In the eligible portion of the local [authors' release](https://huggingface.co/datasets/nbalepur/KARL/tree/198aa632c0e8dca71c579f0647041d27d479a9e7), three examples have distinct retrieval targets, a specific shared fact, and strictly ordered observations within a learner. These are targeted examples, not an estimate of prevalence or a test of learning transfer. The interpretations below are case-by-case readings of the clues, not independent human annotations or an answer key.

- **Dante, work to author.** A uses Beatrice guiding Dante in Paradise to identify the work. B uses the work's title and its divisions, including Inferno and Paradiso, to identify its author, Dante. The intermediate knowledge is a particular poem, not just Italian literature. A before B: 4 learners, 9 qualifying B events. A then B then another A or B: 3 learners, 11 qualifying later events.
- **Achilles, hero to episode.** A identifies Achilles from the vulnerable heel in the Styx tradition. B names the hero and asks for Paris's skill in wounding that heel: archery. The shared clue is the particular vulnerability, but the targets are a person and a skill. A before B: 2 learners, 3 B events. Later repeat: 1 learner, 3 events.
- **Animal Farm, work to allegorical referent.** A uses the correspondence of Snowball and Napoleon to Trotsky and Stalin to identify the book. B gives the book and its character Napoleon and asks for the historical leader he represents, Stalin. One of A's clues supplies precisely the correspondence tested in B. A before B: 1 learner, 5 B events. Later repeat: 1 learner, 7 events.

### Audit boundary

Run `python3 -B -m scripts.text.audit_karl_related` with PyArrow. For each Parquet row group, read only `user_id` first and apply the established pilot-user exclusion and SHA-256 modulo-five reserve rule. Skip the entire group if any row is ineligible; reading a mixed group's payload and masking it afterwards would not keep the reserve untouched. Of 124 groups, 28 were wholly excluded and 53 were mixed; the 43 read groups contained 43,000 events from 51 learners. These may be partial histories. Only card identity, card text and UTC event time were then read; outcomes were unnecessary.

Public topic words locate the clues; the script requires each side to resolve to exactly one (card identity, case-folded text) pair and the two identities to differ. Keywords or distinct identities alone do not establish relatedness: clues with the same target and merely alternate names or phrasings were not accepted as examples. For each learner and pair, count each B event with any strictly earlier A once. Count each A or B event with any strictly earlier completed A-before-B sequence once. Ties do not imply order; intervening cards are allowed. The two event counts can overlap, and learners need not be distinct across examples. No per-user counts, timelines, released card identifiers or source wording are reported.

### What KARL labels

[Shu et al., EMNLP 2024](https://aclanthology.org/2024.emnlp-main.784/), Sections 4.1 and 6.6: the model retrieves similar cards from a learner's history using BERT similarity without requiring content annotations. Section 7.2 separately describes two online test sets of 20 manually written cards each, each drawn from seven QANTA bonus questions whose three subquestions test shared concepts. That experimental design is explicit grouping, not an annotation for the pairs above. The local public train schema has card and deck fields, but no parent question, note/sibling identifier, knowledge-component label or relation edge. Seeing A before B and revisiting either one demonstrates exposure, not that A improved or impaired recall of B.

<a id="karl-xes01"></a>

## KARL-XES01 · Bidirectional transfer

[Raw evidence](../../artifacts/text-pilot/karl-xes01/)

Both domains share the frozen released backbone. Transfer the trained two-head residual network and source calibration directly. Reuse [XES04](datasets.md#xes04) weights and retrain the KARL readout with the same architecture. The randomly initialized [NG01](datasets.md#karl-ng01) backbone was excluded. Reuse TXT36 behavior caches, NG01 character caches and XES01/03 features. Align by user ID and check cards, labels, intervals, history counts and accuracy. XES in-domain predictions match within 1e−6.

Target folds 2, 3 and 4 each use only the corresponding source model. KARL trains on 8,453, 8,999 and 9,620 warm-family targets and tests on 3,058 cold-family targets from 139 users. XES trains on 54,637, 54,461 and 54,160 targets and evaluates 41,057 from 7,065 users, allowing shared questions across users. Both hold out users while retaining their observed histories. Neither sealed buckets nor official test sets were read. Data volume and review definitions limit comparisons between directions.

A uses behavior alone. N adds the character bigram/trigram Jaccard distribution. raw uses the uncalibrated released backbone, local trains in the target domain and zero trains only at source. adapt substitutes backbone calibration from target training folds. post fits an intercept and slope to final source logits on target training folds after the fact. Both latter variants use target labels. Use 135→32→32→2 SiLU, CPU FP32, seeds 2041–2043, AdamW 0.002, equally weighted two-head BCE, clipping at 1, random batches of 256 and 8 epochs. Pool three folds before averaging seeds. Columns give accuracy, loss, AUC and mean prediction. Differences give first minus second loss with exploratory user-clustered influence-function 95% intervals, unadjusted for multiplicity and excluding training variation.

### KARL → XES · instant

- raw 86.9425% 0.340137 0.758184 82.0204%
- localA 87.7942% 0.316243 0.780880 87.7300%
- localN 87.8527% 0.315090 0.783001 87.8007%
- zeroA 87.5084% 0.333623 0.758593 87.4964%
- zeroN 87.4987% 0.333522 0.758774 87.5242%
- adaptA 87.7382% 0.327663 0.757789 88.9877%
- adaptN 87.7211% 0.327774 0.757957 89.0121%
- postA 87.7487% 0.325803 0.758675 87.4945%
- postN 87.7341% 0.325774 0.758848 87.4971%

- zeroN-raw -0.006615 [-0.008602, -0.004628]
- zeroN-localN +0.018432 [+0.016532, +0.020333]
- zeroN-zeroA -0.000100 [-0.000299, +0.000098]
- adaptN-zeroN -0.005748 [-0.006886, -0.004611]
- localN-localA -0.001153 [-0.001708, -0.000598]
- zeroA-raw -0.006514 [-0.008495, -0.004534]
- adaptN-localN +0.012684 [+0.011006, +0.014362]
- postN-zeroN -0.007748 [-0.008954, -0.006543]
- postN-localN +0.010684 [+0.009216, +0.012152]
- postN-postA -0.000029 [-0.000165, +0.000106]

### KARL → XES · curve

- raw 87.5174% 0.341640 0.749615 83.3550%
- localA 87.7861% 0.315990 0.781431 87.6572%
- localN 87.8145% 0.315140 0.782953 87.6212%
- zeroA 85.5177% 0.353944 0.747875 84.3175%
- zeroN 85.7840% 0.352730 0.748392 84.7035%
- adaptA 87.6489% 0.339987 0.740386 84.4081%
- adaptN 87.6107% 0.338528 0.741489 84.8187%
- postA 87.6643% 0.331887 0.748048 87.4830%
- postN 87.6294% 0.331563 0.748569 87.4897%

- zeroN-raw +0.011090 [+0.009459, +0.012721]
- zeroN-localN +0.037590 [+0.035014, +0.040166]
- zeroN-zeroA -0.001214 [-0.001724, -0.000704]
- adaptN-zeroN -0.014202 [-0.015874, -0.012531]
- localN-localA -0.000850 [-0.001424, -0.000276]
- zeroA-raw +0.012304 [+0.010758, +0.013850]
- adaptN-localN +0.023387 [+0.021347, +0.025428]
- postN-zeroN -0.021167 [-0.023116, -0.019217]
- postN-localN +0.016423 [+0.014500, +0.018345]
- postN-postA -0.000323 [-0.000592, -0.000054]

### XES → KARL · instant

- raw 82.9954% 0.376751 0.850815 75.6665%
- localA 83.3006% 0.370200 0.853972 78.0255%
- localN 83.2788% 0.370241 0.853890 78.2094%
- zeroA 82.9845% 0.401184 0.844690 71.5909%
- zeroN 82.9845% 0.390723 0.845375 73.8579%
- adaptA 82.2869% 0.407932 0.847946 69.3604%
- adaptN 82.8537% 0.396300 0.848145 71.4000%
- postA 83.4641% 0.378567 0.847282 75.9655%
- postN 83.3660% 0.376043 0.848583 77.0875%

- zeroN-raw +0.013972 [+0.009104, +0.018841]
- zeroN-localN +0.020482 [+0.013878, +0.027087]
- zeroN-zeroA -0.010460 [-0.014278, -0.006642]
- adaptN-zeroN +0.005577 [+0.000217, +0.010936]
- localN-localA +0.000041 [-0.000371, +0.000454]
- zeroA-raw +0.024433 [+0.018339, +0.030526]
- adaptN-localN +0.026059 [+0.017504, +0.034614]
- postN-zeroN -0.014681 [-0.019709, -0.009652]
- postN-localN +0.005801 [+0.001824, +0.009779]
- postN-postA -0.002524 [-0.004815, -0.000234]

### XES → KARL · curve

- raw 83.0281% 0.388563 0.843908 74.8829%
- localA 83.3878% 0.373494 0.852377 76.8889%
- localN 83.3115% 0.374480 0.851794 76.8219%
- zeroA 82.0907% 0.412278 0.831799 71.5661%
- zeroN 81.9163% 0.408375 0.829903 72.9327%
- adaptA 81.2950% 0.411070 0.840798 70.1537%
- adaptN 81.3277% 0.406968 0.839736 71.2969%
- postA 82.4831% 0.391438 0.832405 76.4320%
- postN 82.3850% 0.391710 0.832046 77.1850%

- zeroN-raw +0.019812 [+0.011224, +0.028401]
- zeroN-localN +0.033895 [+0.025253, +0.042538]
- zeroN-zeroA -0.003902 [-0.007534, -0.000271]
- adaptN-zeroN -0.001407 [-0.009073, +0.006259]
- localN-localA +0.000986 [+0.000422, +0.001550]
- zeroA-raw +0.023714 [+0.014921, +0.032508]
- adaptN-localN +0.032488 [+0.022135, +0.042841]
- postN-zeroN -0.016665 [-0.022496, -0.010835]
- postN-localN +0.017230 [+0.010311, +0.024149]
- postN-postA +0.000272 [-0.001862, +0.002406]

### Interpretation

On Instant, behavior alone reproduces almost all KARL → XES loss gains. Mean prediction approaches observed success, with little ranking gain. For XES → KARL, N clearly beats same-source A but trails the raw backbone. Final-output calibration narrows both loss gaps while trailing local training. This does not establish that the entire backbone fails to transfer.

### Reproduction

KARL took 272, 288 and 304 updates per model. The 18 fits processed 1,299,456 cached targets in 3.539 process-seconds including local evaluation, or 367161 per process-second. Three parallel folds totaled 10.229 process-seconds with preparation and transfer. Post-hoc calibration took 5.010 seconds and scoring 0.568 seconds. The backbone was reused. See upstream reports for raw review throughput and history sources.

Use data/text-data/mps-env/bin/python -m to run [scripts.text.karl_xes_transfer](#archived-source) for folds 2, 3 and 4, followed by [scripts.text.calibrate_karl_xes](#archived-source) and [scripts.text.score_karl_xes_transfer](#archived-source). See [metrics](../../artifacts/text-pilot/karl-xes01/metrics.json). Independently verify AUC by rank sum and recompute accuracy and loss.

Started at ce093612ecf1b232ace6c7c46cd8abb8630e9fc5 with uncommitted changes.

- [metrics, post](../../artifacts/sources/experiment-sources/8415c3d9a7fac2f695a2c8a1ea8e7065a4bb5b6abfdc52e12161818ee14b1def/source.zip)
- [fold2, fold3, fold4](../../artifacts/sources/experiment-sources/ca29d44e325f289646dcbe95e43a170457b49bd3f4c0dc475c3682965a5c3b32/source.zip)

<a id="xes01"></a>

## XES01 · Related responses and per-card weighting on XES3G5M

[Raw evidence](../../artifacts/text-pilot/xes01/)

### Scope

Revisit the two mechanisms in [TXT38](covariance.md#txt38) and [TXT43](covariance.md#txt43). Only the [DQ08](datasets.md#text-kt-data) train_valid.parquet export and the stems it references were read. Official test data and sliding windows were excluded. XES covers math exercises, where repeats may occur outside forgetting-based schedules. This run retrained XES readouts without zero-shot KARL readout transfer or repeating TXT35 backbone fine-tuning.

Main evaluation holds out all users in each official training fold 2, 3 and 4 in turn, training on the other four. Each user belongs to one fold. Additional evaluation holds out families whose minimum SHA-256 modulo 3 is zero. Training targets exclude these families and validation targets include only them. Histories retain all prior responses, so only target families are disjoint. Every evaluation target has a prior same-question response with a positive gap. KARL imposes different second-half, intervening-event and warm-history constraints. Avoid direct score comparisons.

### Time and identity

Stably sort 4,446,374 rows by user and millisecond. For identical questions at the same time keep the first source row. At each user timestamp, choose one question seen strictly earlier by deterministic hash of user, question and time. Put it first and score only that target, then write all deduplicated responses at that timestamp in fixed order. Timestamps without repeats only update history. The backbone order is synthetic and makes no claim about platform ordering within ties. Only the legacy behavior encoder requires strictly increasing timestamps, so provide within-group ordinals preserving whole seconds for that encoder alone. Compute gaps and relation windows from source times. Flip current and future labels to verify unchanged predictions. Skip users without targets during replay.

Use only content, excluding options, answers, explanations, concepts and supplied embeddings. Encode distinct stems with the local frozen [TXT07](exploration.md#txt07) Qwen3-Embedding-8B GGUF. Take dot products of 4096-dimensional unit vectors without local centering. Reuse KARL NFKC normalization and transitive grouping by identical word sequences or word-trigram Jaccard of at least 0.8. Chinese segmentation and image placeholders can affect near-duplicate matches. Relation statistics exclude same-family, simultaneous and future responses. Models receive no absolute vectors or question IDs. Question ID determines repeats and stem family determines relation exclusions.

### Controls and scoring

Freeze the released two-head RWKV and predict without text. Fit calibration intercepts and slopes on each fold’s training targets. Shared 75-dimensional inputs include behavior history, past prediction errors, elapsed time, calibrated logits for both heads and ordinary counts and accuracy by segment. All arms distinguish first attempts from repeats by actual timestamps. Reuse the TXT31 75→32→32→2 SiLU residual readout, equal two-head BCE weights, CPU FP32, seeds 2041, 2042 and 2043, eight epochs, random mixed batches of 256 targets, AdamW 0.002 and clipping at 1. Match seeds and batches across arms. At the last epoch use threshold 0.5, pool three folds per seed and average metrics.

- A uses behavior only. C adds similarity distributions alone, D adds related responses alone and F adds both. G permutes similarities within the same user and query, stratifying by first/repeat and before/after/at the previous attempt boundary. F−G tests pairing directly. Other contrasts are F−A, D−A, C−A and F−D.
- L, N and V retain first-response channels and use one full-history view for related repeats. L counts each response, N uses only the latest repeat per question and V averages all repeats per question. Compare N−L, V−L and V−N.
- Instant is primary. Use paired normal intervals from user-clustered influence functions and half credit for AUC ties. Bonferroni adjustment per metric across five and three contrasts respectively gives 99% and 98.33% intervals. This large-sample approximation replaces KARL resampling. Training folds overlap. Intervals estimate only evaluation-user sampling variation and exclude retraining error. Report targets without image markers, gaps of at least a day and targets where repeat weighting actually differs as supplementary subgroups. Do not select models on them.

### Reproduction

Use data/text-data/mps-env/bin/python at the repository root. Run [encoding](#archived-source) (`xes_encode.py`) `-m scripts.text.xes_encode`, then [replay](#archived-source) (`xes_replay.py`) `-m scripts.text.xes_replay 0` and corresponding commands for each fold from 0 to 4. Run [batch](#archived-source) `bash scripts/text/run.sh xes01` to invoke [features](#archived-source) (`xes_features.py`), [readout training](#archived-source) (`xes_fit.py`) and [scoring](#archived-source) (`xes_score.py`) in order. Caches, checkpoints and raw statistics reside in the ignored artifacts/text-pilot/xes01/ directory. The production model is unchanged.

### 2026-12-07 development results

Main evaluation includes 7,065 users, 41,057 targets and 5,078 errors. Always predicting success achieves 87.63% accuracy. Each arm reports accuracy, LogLoss and AUC. Main and family holdout results average three seeds.

#### main · instant · 7065 users, 41057 targets, 5078 errors

- A 87.8267% 0.316476 0.780494
- C 87.8202% 0.315136 0.783473
- D 87.7625% 0.316247 0.781261
- F 87.7975% 0.315086 0.783596
- G 87.8121% 0.315121 0.783364
- L 87.7739% 0.316181 0.781325
- N 87.7772% 0.316172 0.781352
- V 87.7747% 0.316173 0.781351
- base 87.7950% 0.325502 0.758105
- P 87.8186% 0.316162 0.781336
- Q 87.7796% 0.316089 0.781570

Adjusted intervals give accuracy difference (proportion), LogLoss difference and AUC difference, first arm minus second.

- FA -0.000292 [-0.001269, +0.000684] -0.001390 [-0.002378, -0.000401] +0.003102 [+0.001031, +0.005172]
- FG -0.000146 [-0.000766, +0.000474] -0.000035 [-0.000453, +0.000383] +0.000231 [-0.000565, +0.001028]
- DA -0.000641 [-0.001357, +0.000074] -0.000229 [-0.000839, +0.000382] +0.000767 [-0.000457, +0.001990]
- CA -0.000065 [-0.001010, +0.000881] -0.001340 [-0.002219, -0.000462] +0.002979 [+0.001088, +0.004869]
- FD +0.000349 [-0.000548, +0.001246] -0.001161 [-0.001995, -0.000328] +0.002335 [+0.000561, +0.004109]
- NL +0.000032 [-0.000099, +0.000164] -0.000009 [-0.000049, +0.000031] +0.000027 [-0.000052, +0.000106]
- VL +0.000008 [-0.000093, +0.000109] -0.000008 [-0.000025, +0.000010] +0.000026 [-0.000010, +0.000061]
- VN -0.000024 [-0.000146, +0.000097] +0.000001 [-0.000032, +0.000035] -0.000001 [-0.000067, +0.000064]

#### main · curve · 7065 users, 41057 targets, 5078 errors

- A 87.7536% 0.317100 0.780254
- C 87.8007% 0.316056 0.782098
- D 87.7357% 0.316804 0.780994
- F 87.7544% 0.316039 0.782597
- G 87.7698% 0.316037 0.782380
- L 87.7422% 0.316790 0.781016
- N 87.7447% 0.316773 0.781038
- V 87.7406% 0.316777 0.781045
- base 87.6367% 0.331649 0.749496
- P 87.8039% 0.317127 0.780258
- Q 87.8039% 0.316866 0.780650

#### cold · instant · 4180 users, 10267 targets, 1113 errors

- A 89.3250% 0.287933 0.788272
- C 89.4159% 0.286522 0.791048
- D 89.3283% 0.286888 0.791007
- F 89.3867% 0.285967 0.792582
- G 89.3770% 0.286247 0.791740
- L 89.3445% 0.286930 0.791146
- N 89.3250% 0.286897 0.791235
- V 89.3413% 0.286904 0.791203
- base 89.2666% 0.292872 0.774269

Adjusted intervals give accuracy difference (proportion), LogLoss difference and AUC difference, first arm minus second.

- FA +0.000617 [-0.000849, +0.002083] -0.001966 [-0.003621, -0.000311] +0.004310 [-0.000207, +0.008827]
- FG +0.000097 [-0.000752, +0.000946] -0.000280 [-0.000904, +0.000345] +0.000842 [-0.000635, +0.002319]
- DA +0.000032 [-0.001074, +0.001139] -0.001046 [-0.002013, -0.000078] +0.002735 [+0.000221, +0.005249]
- CA +0.000909 [-0.000511, +0.002329] -0.001411 [-0.002881, +0.000058] +0.002776 [-0.001169, +0.006721]
- FD +0.000584 [-0.000674, +0.001842] -0.000921 [-0.002311, +0.000470] +0.001575 [-0.002192, +0.005343]
- NL -0.000195 [-0.000415, +0.000025] -0.000032 [-0.000088, +0.000023] +0.000090 [-0.000028, +0.000208]
- VL -0.000032 [-0.000167, +0.000102] -0.000026 [-0.000059, +0.000007] +0.000057 [-0.000003, +0.000117]
- VN +0.000162 [-0.000011, +0.000336] +0.000006 [-0.000040, +0.000052] -0.000033 [-0.000139, +0.000074]

#### cold · curve · 4180 users, 10267 targets, 1113 errors

- A 89.2081% 0.287143 0.788653
- C 89.2828% 0.287012 0.789587
- D 89.1367% 0.285980 0.791672
- F 89.2763% 0.286385 0.791496
- G 89.2828% 0.286633 0.790866
- L 89.1659% 0.285998 0.791883
- N 89.1659% 0.285955 0.791975
- V 89.1594% 0.285967 0.791944
- base 89.1594% 0.297172 0.770019

### Interpretation and post-hoc controls

In main evaluation F improves probability estimates and ranking over A. Accuracy drops about 0.029 percentage points with an interval spanning zero. C alone retains nearly all LogLoss gains. F and G show no clear difference. On held-out families D improves over A, but F and G remain indistinguishable. This cannot establish independent value for correctness on specific similar questions. F−A loss differences are −0.000666 for 31,120 targets without image markers and −0.001791 for 13,724 targets at least a day apart.

A post-hoc control randomly mismatched unique stems and vectors per seed, sharing the mapping across training and validation while retaining true family exclusions and behavior histories. P corresponds to F and Q to C. Run the [permutation batch](#archived-source) to invoke the [permutation script](#archived-source) (`xes_permute.py`). Instant exploratory 95% intervals below have no multiplicity correction.

- FP loss -0.001076 [-0.001735, -0.000417] auc +0.002259 [+0.000890, +0.003629]
- CQ loss -0.000954 [-0.001500, -0.000408] auc +0.001903 [+0.000727, +0.003079]
- PA loss -0.000314 [-0.000704, +0.000076] auc +0.000843 [-0.000020, +0.001705]
- QA loss -0.000387 [-0.000756, -0.000017] auc +0.001076 [+0.000266, +0.001886]

True stems outperform random mappings, which may still preserve stem recurrence or history structure. Format, template, concept and practice schedule may partly explain differences. There is no causal evidence yet. Counting absolute input changes above 1e−5, F versus G changed [40164, 40182, 40179] rows across seeds, L versus N changed 6786 and N versus V changed 3393. Weighting controls preserve first-attempt channels. Only 9,369 targets have multiple related repeats. Latest and average responses differ for only 3,409 targets from 331 users. Adjusted intervals span zero and cannot establish weighting equivalence.

### Compute record

The 7,618 questions have 7,208 unique stems and 6,887 families. Encoding including startup took 1412.96 seconds. Deduplication left 4,400,902 events. Replay covered 11,766 users and 68,105 targets. Five CPU folds ran concurrently with one thread per process, replaying full sequences in length-grouped batches of six users. Processing 3,665,773 raw inputs with behavior features took 7438.38 process-seconds at 492.82 per process-second, or 7452.14 process-seconds including preparation. Subsequent stages reused frozen replay and vector caches with zero backbone updates.

main had 24 fits per fold. Folds 2/3/4 had [54637, 54461, 54160] training targets and [1712, 1704, 1696] updates per model. The 31,345,536 cached target presentations took 30.04 process-seconds including evaluation at 1043398.6 per process-second. The stage totaled 30.69 process-seconds. Summed parallel times differ from wall time.

cold had 24 fits per fold. Folds 2/3/4 had [40786, 40724, 40469] training targets and [1280, 1280, 1272] updates per model. The 23,419,968 cached target presentations took 22.74 process-seconds including evaluation at 1029810.0 per process-second. The stage totaled 23.33 process-seconds. Summed parallel times differ from wall time.

control had 6 fits per fold. Folds 2/3/4 had [54637, 54461, 54160] training targets and [1712, 1704, 1696] updates per model. The 7,836,384 cached target presentations took 9.04 process-seconds including evaluation at 866709.6 per process-second. The stage totaled 9.78 process-seconds. Summed parallel times differ from wall time.

Gram computation, main features, permuted features and main scoring totaled 1.14, 27.61, 14.41 and 1.14 process-seconds respectively. The first failure count overflowed int8. Scoring was repeated with direct counting. Both AUCs were independently recomputed by rank sum and losses, accuracy and failure counts checked.

Each process started at Git revision ce093612ecf1b232ace6c7c46cd8abb8630e9fc5 with uncommitted changes. Local source snapshots follow.

- [encode-run](../../artifacts/sources/experiment-sources/7bec78c21a6cdc51f0e6be59651b0733af5f67240cef2de2bde2b1ac1f49eaf4/source.zip)
- [replay0, replay1, replay2, replay3, replay4](../../artifacts/sources/experiment-sources/c98738c5cf132df19ca7c9345cf3f4384e9abe3840506eeeff687a7823520e68/source.zip)
- [gram](../../artifacts/sources/experiment-sources/b81cf3438fb509a72dfa12a1617d271bb30ee2d1b5bb8a53c895c15848f6f3da/source.zip)
- [features0, features1, features2, features3, features4, main2, main3, main4, cold2, cold3, cold4](../../artifacts/sources/experiment-sources/a151bc234f5c95126f7c865fe6ffc826133188551f74f10790b6a19ccf9453ad/source.zip)
- [metrics](../../artifacts/sources/experiment-sources/bdf2e8e5a6bce1b7796e15607e5e66765592574827a037071fb15c7c81bf3f86/source.zip)
- [perm0, perm1, perm2, perm3, perm4, control2, control3, control4, permutation](../../artifacts/sources/experiment-sources/614223cf38263f28952dc2ce0365ae7584be9d1284fb92d70d8d0a8bc1a491b2/source.zip)

<a id="xes02"></a>

## XES02 · Separate contributions of knowledge concepts and question similarity

[Raw evidence](../../artifacts/text-pilot/xes02/)

Reuse the main [XES01](datasets.md#xes01) frozen RWKV, deduplication, prediction order within ties, true family exclusions and Qwen3-Embedding-8B cache. Use train_valid only. Hold out user folds 2, 3 and 4 in turn, training on the other four. Verify user and label order per fold. There are 7,065 users, 41,057 repeat targets and 5,078 errors. Official test data remain sealed.

Question annotations are consistent across 4,446,374 original training events. The 7,618 questions cover 865 concepts, with 6,601 single-label questions. Use Jaccard for concept sets and cosine for stem vectors. Each similarity channel computes mean, standard deviation, maximum and exponentially weighted means at temperatures 4 and 16 across six histories crossing first/repeat with all/before/after the previous attempt. Only relative statistics enter the model. Shared behavior includes ordinary accuracy and excludes similarity-weighted outcomes.

A uses behavior only, K adds concepts, C adds stems and J adds both. S retains concepts and permutes vectors by question ID within identical concept sets and image flags. Training and validation share a mapping per seed. Of 1,461 strata, 711 contain one question. Permutations changed 6,128, 6,093 and 6,157 question vectors. Evaluation rows with absolute input differences above 1e−5 numbered [40997, 41026, 41024]. Permutation can separate identical texts with different IDs while true family exclusions stay fixed.

All arms use 105→32→32→2 SiLU with zero-filled missing channels. Retrain all controls. Initial weights differ from the 75-dimensional XES01 setup. Use three concurrent single-threaded CPU FP32 processes, one per fold, seeds 2041–2043, equally weighted two-head BCE, AdamW 0.002, clipping at 1, random batches of 256 and 8 epochs. Instant is primary. Pool three folds before averaging seeds. User-clustered influence-function normal intervals use Bonferroni adjustment to 99% across five contrasts per metric and exclude retraining error.

### instant · accuracy, LogLoss, AUC

- A 87.8218% 0.316034 0.781416
- K 87.8543% 0.314576 0.783945
- C 87.8795% 0.314781 0.783497
- J 87.8705% 0.313892 0.785392
- S 87.8697% 0.314438 0.784143

First minus second, in order of accuracy difference (proportion), LogLoss difference and AUC difference.

- KA +0.000325 [-0.000445, +0.001094] -0.001457 [-0.002277, -0.000638] +0.002529 [+0.000684, +0.004373]
- CA +0.000576 [-0.000346, +0.001499] -0.001253 [-0.002136, -0.000370] +0.002081 [+0.000171, +0.003991]
- JK +0.000162 [-0.000610, +0.000935] -0.000684 [-0.001377, +0.000010] +0.001447 [-0.000038, +0.002932]
- JC -0.000089 [-0.000786, +0.000608] -0.000889 [-0.001546, -0.000231] +0.001895 [+0.000434, +0.003357]
- JS +0.000008 [-0.000563, +0.000580] -0.000546 [-0.000965, -0.000126] +0.001249 [+0.000350, +0.002149]

### curve · accuracy, LogLoss, AUC

- A 87.7975% 0.316147 0.781168
- K 87.8502% 0.314829 0.783645
- C 87.8567% 0.315496 0.782312
- J 87.8437% 0.314745 0.784011
- S 87.8316% 0.315252 0.782769

First minus second, in order of accuracy difference (proportion), LogLoss difference and AUC difference.

- KA +0.000528 [-0.000323, +0.001378] -0.001318 [-0.002199, -0.000436] +0.002476 [+0.000583, +0.004370]
- CA +0.000593 [-0.000290, +0.001476] -0.000651 [-0.001551, +0.000249] +0.001143 [-0.000811, +0.003098]
- JK -0.000065 [-0.000848, +0.000718] -0.000084 [-0.000808, +0.000640] +0.000366 [-0.001190, +0.001922]
- JC -0.000130 [-0.000909, +0.000649] -0.000751 [-0.001468, -0.000034] +0.001699 [+0.000153, +0.003245]
- JS +0.000122 [-0.000453, +0.000696] -0.000507 [-0.000933, -0.000080] +0.001242 [+0.000335, +0.002149]

### Interpretation

On Instant, K and C each beat A on loss and ranking. J has the best point estimates. Loss and AUC intervals exclude zero for J−C and J−S but narrowly span zero for J−K. True within-stratum stem relationships carry predictive information. Directly adding stems to concepts falls short of the adjusted threshold. All accuracy intervals span zero. Format, templates and practice order may contribute, precluding inference about memory transfer.

Descriptive check of J−K Instant loss differences. Fold means were -0.000594, -0.001030 and -0.000432. Gains occurred in 9/9 fold–seed combinations. These trials are dependent.

Descriptive check of J−S Instant loss differences. Fold means were -0.000852, -0.000408 and -0.000384. Gains occurred in 9/9 fold–seed combinations. These trials are dependent.

### Reproduction and timing

Folds had 54,637, 54,461 and 54,160 training targets and 1,712, 1,704 and 1,696 updates per model. The 45 fits processed 19,590,960 cached targets in 22.633 process-seconds including evaluation at 865,577 per process-second. Training totaled 24.054 process-seconds. Preparation took 2.338 seconds, features 15.879 process-seconds and scoring 0.357 seconds. Raw reviews were reused. See XES01 for throughput. A scoring matrix dot product triggered floating-point warnings. Rerun under strict warnings after switching to elementwise sum of squares. Recompute all metrics for both heads from saved predictions using rank sums for AUC.

At the repository root run the [experiment script](#archived-source) (`xes02.py`) via data/text-data/mps-env/bin/python -m scripts.text.xes02 with prepare, build 0 through build 4, train 2 through train 4 and score in order. Raw results are in artifacts/text-pilot/xes02/.

Processes started at ce093612ecf1b232ace6c7c46cd8abb8630e9fc5 with uncommitted changes.

- [build0, build1, build2, build3, build4, prepare](../../artifacts/sources/experiment-sources/c2582bf6c52626114c13c6435cd40e5594e0cbc20c66bee1e226de3f626a8526/source.zip)
- [metrics](../../artifacts/sources/experiment-sources/54e096acc117622c55da4ef4239bdebed4c588faa531ac43a83f717ebb48748a/source.zip)
- [train2, train3, train4](../../artifacts/sources/experiment-sources/84166570986eac2f3273503b8328e1e6b62465ac94949745be865e13335bac4c/source.zip)

<a id="xes03"></a>

## XES03 · Character overlap versus Qwen with concepts held fixed

[Raw evidence](../../artifacts/text-pilot/xes03/)

Reuse 865 concepts from [XES02](datasets.md#xes02) and frozen replay, true family exclusions, time windows, Qwen3-Embedding-8B stem cosine and behavior features from [XES01](datasets.md#xes01). Hold out user folds 2, 3 and 4 in turn, training on the other four. Verify 7,065 users, 41,057 targets, 5,078 errors and user and label order per fold. Official test data were untouched.

K combines behavior and concepts. N adds character similarity, Q adds Qwen and J adds both. Apply NFKC, case folding and whitespace removal independently per question, preserving digits, symbols and image markers. Form sets of consecutive character bigrams and trigrams. Keep single characters as themselves and assign empty sets zero similarity. Use set Jaccard without frequency fitting. Batch intersections via sparse matrices and verify 1,000 random pairs by set operations. Each channel uses only five similarity statistics per history window across six windows, excluding absolute vectors and similarity-weighted outcomes.

All arms use 135→32→32→2 SiLU with zero-filled missing channels. Retrain all controls. Avoid direct subtraction across rounds with XES02. Use three concurrent single-threaded CPU FP32 processes, one per fold, seeds 2041–2043, equally weighted two-head BCE, AdamW 0.002, clipping at 1, random batches of 256 and 8 epochs. Instant is primary with threshold 0.5. Pool three folds before averaging seeds. User-clustered influence-function normal intervals use Bonferroni adjustment to 99% across five contrasts per metric and exclude retraining error.

### instant · accuracy, LogLoss, AUC

- K 87.8405% 0.314756 0.783690
- N 87.8518% 0.314075 0.785131
- Q 87.8551% 0.314209 0.784704
- J 87.8681% 0.313718 0.785792

First minus second, in order of accuracy difference (proportion), LogLoss difference and AUC difference.

- NK +0.000114 [-0.000532, +0.000759] -0.000681 [-0.001269, -0.000092] +0.001440 [+0.000214, +0.002667]
- QK +0.000146 [-0.000632, +0.000924] -0.000547 [-0.001222, +0.000129] +0.001013 [-0.000443, +0.002469]
- JN +0.000162 [-0.000488, +0.000813] -0.000357 [-0.000922, +0.000208] +0.000661 [-0.000546, +0.001869]
- JQ +0.000130 [-0.000418, +0.000678] -0.000491 [-0.000952, -0.000031] +0.001089 [+0.000130, +0.002047]
- NQ -0.000032 [-0.000732, +0.000667] -0.000134 [-0.000825, +0.000557] +0.000427 [-0.001004, +0.001858]

### curve · accuracy, LogLoss, AUC

- K 87.8510% 0.314890 0.783530
- N 87.8502% 0.314377 0.784714
- Q 87.8186% 0.315187 0.783181
- J 87.8437% 0.314613 0.784333

First minus second, in order of accuracy difference (proportion), LogLoss difference and AUC difference.

- NK -0.000008 [-0.000642, +0.000626] -0.000513 [-0.001162, +0.000135] +0.001184 [-0.000136, +0.002504]
- QK -0.000325 [-0.001136, +0.000487] +0.000296 [-0.000447, +0.001039] -0.000349 [-0.001906, +0.001208]
- JN -0.000065 [-0.000765, +0.000635] +0.000236 [-0.000398, +0.000870] -0.000380 [-0.001694, +0.000933]
- JQ +0.000252 [-0.000345, +0.000848] -0.000574 [-0.001080, -0.000068] +0.001152 [+0.000120, +0.002184]
- NQ +0.000317 [-0.000461, +0.001094] -0.000810 [-0.001602, -0.000017] +0.001533 [-0.000073, +0.003138]

### Interpretation

On Instant, adjusted loss and AUC intervals exclude zero for N−K and J−Q and span zero for N−Q, J−N and Q−K. Character overlap adds information beyond concepts and Qwen. Neither superiority of N over Q nor equivalence is established. J has the best Instant point estimates and N the best Curve loss and AUC. All Instant accuracy intervals span zero. Concepts are manually annotated. Unlabeled cards remain untested.

Descriptive check of N−K Instant loss differences. Fold means were -0.000527, -0.001385 and -0.000140. Gains occurred in 8/9 fold–seed combinations. These trials are dependent.

Descriptive check of J−Q Instant loss differences. Fold means were -0.000305, -0.000939 and -0.000233. Gains occurred in 8/9 fold–seed combinations. These trials are dependent.

Descriptive check of J−N Instant loss differences. Fold means were -0.000387, +0.000026 and -0.000704. Gains occurred in 7/9 fold–seed combinations. These trials are dependent.

Descriptive check of N−Q Instant loss differences. Fold means were +0.000081, -0.000966 and +0.000471. Gains occurred in 5/9 fold–seed combinations. These trials are dependent.

### Reproduction and timing

Folds had 54,637, 54,461 and 54,160 training targets and 1,712, 1,704 and 1,696 updates per model. The 36 fits processed 15,672,768 cached targets in 21.194 process-seconds including evaluation at 739,505 per process-second. Training totaled 22.496 process-seconds. Preparation took 1.629 seconds, features 5.158 process-seconds and scoring 0.298 seconds. Raw reviews were reused. See XES01 for throughput. Independently recompute all metrics for both heads from saved predictions using rank sums for AUC.

Run bash scripts/text/run.sh xes03 at the repository root. See the [batch file](#archived-source) and [experiment script](#archived-source) (`xes03.py`). Results are in artifacts/text-pilot/xes03/.

Processes started at ce093612ecf1b232ace6c7c46cd8abb8630e9fc5 with uncommitted changes.

- [build0, build1, build2, build3, build4, prepare, train2, train3, train4](../../artifacts/sources/experiment-sources/fe7a393b89e04ec041b2bddefad5a323f60dcb400d73f0b76c9cd1f51474f272/source.zip)
- [metrics](../../artifacts/sources/experiment-sources/c458f43402410a522a5e8f9e0045d87089ad2fd3e76fc106f5e01cedbdde5fb6/source.zip)

<a id="xes04"></a>

## XES04 · Character overlap versus Qwen without concepts

[Raw evidence](../../artifacts/text-pilot/xes04/)

Reuse frozen replay, true family exclusions, time windows, Qwen3-Embedding-8B stem cosine and behavior features from [XES01](datasets.md#xes01) and the character bigram and trigram set Jaccard cache from [XES03](datasets.md#xes03). Hold out user folds 2, 3 and 4 in turn, training on the other four. Verify 7,065 users, 41,057 targets, 5,078 errors and user and label order per fold. Official test data were untouched.

A uses behavior only. N adds character similarity, Q adds Qwen and J adds both. Preserve XES03 channel positions and initialization. Zero all concept slots without reading concept files. Assert disabled channels are zero before training. Each similarity channel uses five distribution statistics per window across six history windows, excluding absolute vectors and similarity-weighted outcomes. Same-family history exclusion still relies on stems. Math templates may differ from Anki cards.

All arms use 135→32→32→2 SiLU with zero-filled missing channels. Retrain all controls. Avoid direct subtraction across rounds with XES02. Use three concurrent single-threaded CPU FP32 processes, one per fold, seeds 2041–2043, equally weighted two-head BCE, AdamW 0.002, clipping at 1, random batches of 256 and 8 epochs. Instant is primary with threshold 0.5. Pool three folds before averaging seeds. User-clustered influence-function normal intervals use Bonferroni adjustment to 99% across five contrasts per metric and exclude retraining error.

### instant · accuracy, LogLoss, AUC

- A 87.7942% 0.316243 0.780880
- N 87.8527% 0.315090 0.783001
- Q 87.8608% 0.315245 0.782433
- J 87.8730% 0.314874 0.783232

First minus second, in order of accuracy difference (proportion), LogLoss difference and AUC difference.

- NA +0.000585 [-0.000114, +0.001283] -0.001153 [-0.001882, -0.000423] +0.002120 [+0.000469, +0.003772]
- QA +0.000666 [-0.000192, +0.001524] -0.000997 [-0.001840, -0.000154] +0.001553 [-0.000274, +0.003380]
- JN +0.000203 [-0.000485, +0.000891] -0.000216 [-0.000802, +0.000370] +0.000231 [-0.001010, +0.001472]
- JQ +0.000122 [-0.000421, +0.000664] -0.000372 [-0.000837, +0.000094] +0.000799 [-0.000211, +0.001809]
- NQ -0.000081 [-0.000842, +0.000680] -0.000155 [-0.000913, +0.000602] +0.000568 [-0.001039, +0.002174]

### curve · accuracy, LogLoss, AUC

- A 87.7861% 0.315990 0.781431
- N 87.8145% 0.315140 0.782953
- Q 87.8251% 0.316169 0.780875
- J 87.8397% 0.315757 0.781759

First minus second, in order of accuracy difference (proportion), LogLoss difference and AUC difference.

- NA +0.000284 [-0.000417, +0.000986] -0.000850 [-0.001605, -0.000095] +0.001522 [-0.000146, +0.003190]
- QA +0.000390 [-0.000478, +0.001257] +0.000179 [-0.000692, +0.001050] -0.000557 [-0.002413, +0.001300]
- JN +0.000252 [-0.000527, +0.001031] +0.000617 [-0.000038, +0.001271] -0.001194 [-0.002555, +0.000167]
- JQ +0.000146 [-0.000408, +0.000700] -0.000412 [-0.000940, +0.000115] +0.000885 [-0.000250, +0.002020]
- NQ -0.000106 [-0.000937, +0.000725] -0.001029 [-0.001850, -0.000208] +0.002079 [+0.000342, +0.003816]

### Interpretation

On Instant, N−A loss and AUC and Q−A loss pass correction. J has the best point estimates on all three metrics, but J−N and N−Q span zero. On Curve, N beats Q on loss and AUC. Its loss gain over A also passes correction. Accuracy contrasts span zero on both heads. Equivalence and production Anki runtime costs remain untested.

Descriptive check of N−A Instant loss differences. Fold means were -0.000588, -0.001769 and -0.001095. Gains occurred in 9/9 fold–seed combinations. These trials are dependent.

Descriptive check of Q−A Instant loss differences. Fold means were -0.001093, -0.001420 and -0.000491. Gains occurred in 8/9 fold–seed combinations. These trials are dependent.

Descriptive check of J−Q Instant loss differences. Fold means were +0.000044, -0.001048 and -0.000111. Gains occurred in 6/9 fold–seed combinations. These trials are dependent.

Descriptive check of J−N Instant loss differences. Fold means were -0.000461, -0.000699 and +0.000493. Gains occurred in 7/9 fold–seed combinations. These trials are dependent.

Descriptive check of N−Q Instant loss differences. Fold means were +0.000505, -0.000349 and -0.000604. Gains occurred in 4/9 fold–seed combinations. These trials are dependent.

### Reproduction and timing

Folds had 54,637, 54,461 and 54,160 training targets and 1,712, 1,704 and 1,696 updates per model. The 36 fits processed 15,672,768 cached targets in 20.679 process-seconds including evaluation at 757,921 per process-second. Training totaled 23.065 process-seconds. Scoring took 0.225 seconds. Raw reviews were reused. See XES01 for throughput. Independently recompute all metrics for both heads from saved predictions using rank sums for AUC.

Run bash scripts/text/run.sh xes04 at the repository root. See the [batch file](#archived-source) and [experiment script](#archived-source) (`xes04.py`). Results are in artifacts/text-pilot/xes04/.

Processes started at ce093612ecf1b232ace6c7c46cd8abb8630e9fc5 with uncommitted changes.

- [metrics, train2, train3, train4](../../artifacts/sources/experiment-sources/e99b5fa060bb2c079435d972f941eb1c8f1d6ec73cc2bebfa917b75c2a11a838/source.zip)
