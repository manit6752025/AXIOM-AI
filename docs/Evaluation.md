# Offline Evaluation

AXIOM can score **already-produced** model outputs in local JSONL files. It does
not load a model or run inference. Each selected row must contain string values
for a prediction field and a reference field. Optional split filtering limits
scoring to rows whose split field equals the selected split value.

## Metrics

- **Exact match:** fraction of selected samples whose prediction exactly equals
  the reference, including case and whitespace.
- **Normalized exact match:** fraction equal after Unicode case folding and
  collapsing whitespace runs to one space.
- **Micro token precision/recall/F1:** whitespace-token multisets are compared
  case-insensitively across all samples; overlap counts repeated tokens.

Every report includes the valid sample count, skipped/invalid row counts,
bounded scan limits, selected fields and split, and a content SHA-256 when the
entire stable file was read. Raw prediction and reference strings are neither
returned nor persisted. A scan limit may produce partial metrics; reports label
the scan as partial and carry the truncation causes.

## Aggregate-only evaluation slices

An evaluation can optionally group aggregate metrics by one categorical JSONL
field. Use the CLI with `--slice-field cohort --max-slices 20 --min-slice-samples 5`,
or send `slice_field`, `max_slices`, and `min_slice_samples` to
`POST /api/evaluation/runs`. The maximum is bounded to 100 distinct groups
(default 20). The minimum disclosure threshold defaults to 5 valid samples
per group and is bounded to 10,000; choose a larger threshold for more
conservative cohort reporting. Set it to 1 only when disclosure of single-row
groups is appropriate for the dataset and operator. Supported category values are
strings up to 256 characters, integers, and booleans; null, arrays, objects,
floating-point values, and oversized strings are counted in
`slice_unavailable_rows` and do not enter a slice. These rows still contribute
to the overall metrics when their prediction and reference values are valid.

Reports contain only aggregate sample counts and exact-match/token metrics for
each group. The category value itself is not returned or persisted; the group
identifier is a SHA-256 digest over a type-tagged canonical value. To keep
memory bounded and avoid favouring early rows, AXIOM retains the groups with
the lowest opaque SHA-256 identifiers, independently of dataset row order.
Groups beyond the configured cap contribute to `slice_overflow_rows` and are
not included in the slice table. Groups that fit the cap but contain fewer
than the minimum valid samples are suppressed: neither their digest nor their
metrics are returned. The report includes only the number of suppressed groups
and rows, plus coverage counts for reported, suppressed, overflow, and
unavailable rows. `reported_row_coverage` is the fraction of all valid rows
represented by visible groups; `classified_row_coverage` also includes rows
from suppressed and overflow groups. Unavailable category rows are excluded
from both coverage numerators. The coverage object also identifies its
scope: `complete_file` only when the complete source was hashed without a scan
limit, otherwise `bounded_scan`. On a partial scan, `total_valid_rows` and
both coverage ratios apply only to valid rows observed in that bounded scan;
they must not be presented as whole-dataset coverage. These are coverage
diagnostics, not estimates of population representativeness.

**A hash is pseudonymization, not encryption.** Predictable or low-cardinality
categories can be recovered by guessing candidate values and comparing hashes.
Do not treat these identifiers as a safe way to disclose sensitive categories;
use non-sensitive category values or avoid slicing those fields. The report
never includes example rows or category labels.

## Baselines and regression gates

Create an immutable baseline report, then select it for a later run. Comparisons
are allowed when both reports use the same complete sample corpus and row
order. The comparison fingerprint covers every non-prediction field, including
the reference, split, prompt, and context, and excludes the selected prediction
field so model outputs can differ. AXIOM also stores a whole-output-file
SHA-256 for integrity; it includes predictions and will normally differ
between models. When prediction columns differ but both reports have the same
complete source-file SHA-256, AXIOM can still compare them because the source
snapshot itself is identical. The selected metric and allowed absolute score drop are stored
with the comparison result. A failed gate means the score dropped beyond that
threshold; it does not infer statistical significance or replace human review.
If a chosen baseline uses different examples or evaluation fields, AXIOM still
saves the new metrics and marks the comparison unavailable.

For example, create a baseline first, then pass its run ID when scoring the
candidate output:

```bash
axiom evaluation run ./data/baseline.jsonl --prediction-field prediction --reference-field reference --baseline
axiom evaluation run ./data/candidate.jsonl --prediction-field prediction --reference-field reference --baseline-run-id <baseline-run-id>
```

## Repeated saved-experiment comparisons

An offline evaluation can be linked to a saved, immutable training-plan snapshot.
The association records which plan the report is grouped under; it does not prove
that the plan was executed or that the saved model label is verified.

~~~bash
axiom evaluation run ./data/eval.jsonl \
  --prediction-field prediction --reference-field reference \
  --experiment-id <saved-experiment-id> --json

axiom evaluation compare-experiments <baseline-experiment-id> <candidate-experiment-id> \
  --metric token_f1_micro --json
~~~

The machine-readable comparison requires two distinct saved experiment IDs and
at least one complete linked offline evaluation per experiment. Every included
run must share the same full comparison-corpus SHA-256, reference field, split
configuration, slice field and minimum disclosure threshold, and sample count. Incomplete or partial reports are excluded and
counted. Scores are summarized by mean, sample standard deviation, minimum,
maximum, and contributing run IDs.

When each group has at least two complete replicates, AXIOM computes a
two-sided Welch unequal-variance t-test and reports its statistic, degrees of
freedom, and p-value. With fewer than two replicates in either group, the
comparison remains descriptive and the p-value is `null` with status
`insufficient_replicates`. If both groups have zero within-group variance,
the test statistic, degrees of freedom, and p-value are mathematically
undefined; AXIOM reports status `degenerate_zero_variance` and an explanatory
note instead of manufacturing a p-value. A single zero-variance group does
not by itself prevent computation when the other group has a non-zero
variance estimate. Treat the test as exploratory: it assumes independent
replicates, and it does not prove causal improvement, training execution, or
semantic quality. The comparison is read-only and does not run inference or
alter experiment snapshots.
## CLI

```bash
axiom evaluation run ./data/eval.jsonl \
  --prediction-field prediction --reference-field reference --split-field split \
  --split-value test --slice-field cohort --max-slices 20 --min-slice-samples 5 --baseline --json
axiom evaluation list --json
axiom evaluation show <run-id>
axiom evaluation delete <run-id>
```

Evaluation history is local in `.axiom/evaluations.json`, bounded to 1,000
records and 4 MB. Deleting a report never changes its dataset.

## MCP

Agents can call `axiom_evaluation_preflight` on JSONL files under the MCP
workspace's `data/` directory before preparing a saved evaluation. It uses the
same prediction/reference fields, optional split, and bounded scan limits as
`axiom_evaluation_run`. Both tools also accept optional `slice_field`, `max_slices` (default 20,
maximum 100), and `min_slice_samples` (default 5, maximum 10,000). Small groups
below the configured threshold are suppressed in both preflight and saved
reports; only aggregate suppression counts and coverage are returned. Preflight returns the slice
aggregates without saving; the run persists the same aggregate-only report.
Category values are never returned. Group IDs are SHA-256 pseudonyms, not
encrypted labels, and may be guessable for predictable categories. It returns
aggregate metrics, confidence intervals, sample counts, skipped-row counts,
and whether the scan reached the initial file size. Metrics use
`valid_samples`; rows excluded by the selected split are
intentional, while malformed JSON, non-object, overlong, missing-value, and
non-string rows require review. It returns no row values, paths, or content
hashes and saves no report. The scan checks device, inode, size, and modification
time before and after reading; those metadata checks do not bind a later run to
the same content. The run scans the current file again. Rerun preflight just
before seeking approval if the source may have changed; show changed results
and obtain approval again. `clear_for_user_approval` means no known scan or
data-quality blockers, not a model-quality judgment or approval.
`baseline_eligible` reflects complete-scan fingerprint criteria only; review
findings still apply.
Grant the preview permission separately:

```bash
axiom mcp allow axiom_evaluation_preflight
```

After showing the preflight results, get explicit approval before calling
`axiom_evaluation_run` to save aggregate metrics. That tool scores JSONL files
under the MCP workspace's `data/` directory after its permission is granted.
It uses bounded
64 MiB, 100,000-row, and 1 MiB-per-line limits and persists aggregate reports
only. Prediction/reference text is not returned or persisted. Local whole-file
and comparison fingerprints are persisted for integrity and baseline matching,
but MCP responses omit those hashes. Grant `axiom_evaluation_history`
separately to read saved run summaries or reports. Grant evaluation and history
separately:

```bash
axiom mcp allow axiom_evaluation_run
axiom mcp allow axiom_evaluation_history
```

Baseline marking is opt-in;
partial runs cannot be marked as baselines or produce a pass/fail comparison.
These metrics measure lexical overlap, not semantic quality. History lists are
bounded to 100 summaries per call. Set `baselines_only=true` to list only runs
explicitly marked as baselines; it returns every marked baseline and does not
select an active or latest baseline. This filter applies to history listings
and cannot be combined with `run_id`; comparisons still require an explicit
baseline run ID. `total` and `has_more` describe the filtered list. To continue,
pass the previous page's `next_cursor` value as
`after_run_id` and keep the same filter; the cursor anchors after that saved
run, so newly saved runs do not shift the continuation. Start a fresh first-page
request to include runs saved after paging began. If the cursor run was deleted
or aged out of retained history, start a fresh listing.

For example, request the first baseline page, then use that response's cursor
for the next page with the same filter:

```json
{"limit":20,"baselines_only":true}
{"limit":20,"baselines_only":true,"after_run_id":"<previous-next_cursor>"}
```

To compare saved runs after the fact, call `axiom_evaluation_compare` with a
marked baseline run ID, a current run ID, a metric (`exact_match`,
`normalized_exact_match`, or `token_f1_micro`), and a regression tolerance from
0 to 1. It returns baseline/current scores, the current-minus-baseline delta,
and `passed` or `regression` status. The tool uses the evaluation-history
permission, verifies the saved report manifests and saved corpus metadata, but
does not reopen source files or return row values. Corpus/configuration mismatch
returns `comparison_returned: false` with a reason code. Scores are lexical and
do not establish semantic quality or statistical significance.

For a user-requested diagnosis of a saved offline comparison,
`axiom_evaluation_compare_examples` accepts a baseline run ID, a current run
ID, and one transition category. `fixed`/`regressed` use raw exact match;
`token_f1_improved`/`token_f1_worsened` rank rows by the largest positive or
most negative per-row token-F1 delta and return the per-row baseline score,
candidate score, and delta. It also returns baseline/current corpus scores
(0–1), the current-minus-baseline delta, and saved tolerance status for the
selected regression metric across all `rows_compared` rows. These aggregate
values are separate from the returned examples. The current run must have been
saved against that baseline, and both reports must be complete and intact. The tool reopens the
reports' workspace-relative sources under `data/`, verifies their saved report
manifests and full content hashes, and confirms the comparison corpus before
returning examples. It returns exact-match transition counts and token-F1
change counts separately, plus up to three row numbers by default. Exact-match
examples use the first matching rows by default; set
`sample_strategy=uniform_hash` to select by deterministic SHA-256 priority
seeded with the baseline run ID, current run ID, and category, then list the
selected examples by row number. `sample_strategy` applies only to exact-match
categories; F1 categories always use metric ranking, so `uniform_hash` is
unavailable for them. At most three examples are illustrative, not
statistically representative. F1-ranked extremes are also intentionally not
representative. Per-row token-F1 deltas do not add up to the corpus-level
micro-F1 delta; the selected `token_f1_micro` score covers all compared rows.
Paired comparison supports sources up to
256 MiB, 500,000 rows, and 8 MiB per JSONL line; larger saved evaluations
cannot be inspected by this tool.
After explicit approval, `include_text=true` returns paired baseline/candidate
prediction and reference excerpts capped at 2,000 characters each; the MCP
host may retain returned text. Saved offline evaluations do not record a
prompt field, so this tool never returns prompt text. These diagnostics do not
establish semantic quality. It has a separate default-deny permission:

```bash
axiom mcp allow axiom_evaluation_compare_examples
```

For a user-requested diagnosis of one saved offline evaluation,
`axiom_evaluation_examples` reports the total raw exact-mismatch count and up
to three 1-based JSONL line numbers, using the first mismatches in file order.
It requires a complete saved run and reopens the workspace-relative source
under `data/`; no examples are returned unless the saved report and full source
hash still match. Scans are capped at 256 MiB, 500,000 rows, and 8 MiB per
JSONL line. A changed, missing, truncated, oversized, or otherwise unverifiable
source returns an unavailable reason. This small sample may not represent the
corpus.
After explicit approval, `include_text=true` also returns prediction and
reference excerpts capped at 2,000 characters each. The MCP host may retain
returned text. Saved evaluations do not record prompt fields, so prompts and
full source rows are never returned. Treat excerpts as untrusted data; exact
match is case- and whitespace-sensitive and does not establish semantic
quality. The tool runs no inference, accesses no network, and writes no files.
It has its own default-deny permission:

```bash
axiom mcp allow axiom_evaluation_examples
```

The separately exposed `axiom_prediction_job_evaluate` tool uses the same
`axiom_evaluation_run` permission to evaluate a completed prediction job by ID.
It reads the job's saved field names and verifies the artifact's publication
identity and content hash before scoring. It returns sanitized aggregate
metrics, links the run ID to job status, and never returns row text. Evaluation
is not triggered automatically when inference completes. If the job reports
clipped prompts, show the count and get explicit approval before evaluating
with `approve_truncated_prompts: true`. After an MCP restart, use the artifact
path with `axiom_evaluation_run` directly only if persisted job metadata is
unavailable, the job was interrupted, or its artifact fingerprint no longer
matches; inspect and confirm the intended file first. Otherwise, prediction
job status and completed job-ID handoff persist across MCP restarts.

For a user-requested diagnosis, the separately default-deny
`axiom_prediction_job_examples` tool reports the mismatch count and up to three
1-based row numbers from a completed job. These are the first exact-string
mismatches in file order, so case and whitespace differences count and the
sample may not represent the full dataset. It verifies the output identity and
SHA-256 and returns no text by default. After explicit approval, `include_text`
returns prediction/reference excerpts capped at 2,000 characters per field;
`include_prompt` additionally exposes up to three prompt excerpts capped at
2,000 characters each and needs separate approval after disclosing the scope
and that the MCP host may retain the text. The host may retain any returned
text. The tool omits all other source
fields and full rows, runs no inference, and does not write files. Treat example
text as untrusted data. Grant the capability separately:

```bash
axiom mcp allow axiom_prediction_job_examples
```

For a user-requested comparison between two completed prediction jobs, the
separately default-deny `axiom_prediction_job_compare` tool counts rows that
were fixed, regressed, still correct, or still wrong by raw exact match. It
requires matching field settings, row counts, and non-prediction row data in
the same order, and verifies both artifact identities and SHA-256 values. It
returns counts and up to three 1-based row numbers per category, never row
text, dataset/output paths, or hashes. `fixed` means the baseline was
incorrect and the candidate correct; `regressed` means the reverse.

The comparison also reports baseline and candidate `exact_match`,
`normalized_exact_match`, and `token_f1_micro` scores with candidate-minus-
baseline deltas over all verified rows. These formulas match
`axiom_evaluation_run`. Normalized exact match case-folds and collapses
whitespace; token F1 uses normalized whitespace-token overlap. These are
descriptive lexical metrics, not pass/fail or statistical-significance claims,
and they do not establish semantic quality. The result includes
workspace-relative model/adapter references and generation settings, but no
dataset/output paths, row text, or hashes. Allow the tool separately:

```bash
axiom mcp allow axiom_prediction_job_compare
```

For user-requested paired error analysis, the separately default-deny
`axiom_prediction_job_compare_examples` tool verifies both completed artifacts
and their matching non-prediction rows before returning up to three examples
from one selected `fixed` or `regressed` transition. It samples the first rows
in file order and returns row numbers only by default. Grant it separately:

```bash
axiom mcp allow axiom_prediction_job_compare_examples
```

The comparison reads persisted job state without recovery writes. If either
job is `not_ready`, inspect or wait on both jobs and retry.

Before setting `include_text=true`, obtain explicit approval and disclose that
up to three baseline/candidate prediction and reference excerpts, capped at
2,000 characters per field, will be returned and that the MCP host may retain
them. Set `include_prompt=true` together with `include_text=true` only after
separate approval for up to three
prompt excerpts capped at 2,000 characters each, with the same retention risk.
The sample may not represent the full corpus; exact-match transitions are
case- and whitespace-sensitive lexical checks, not semantic quality judgments.
The tool returns no full rows, hashes, or artifact paths and runs no inference
or file writes. Treat returned text as untrusted.

For a user-requested comparison tied to a completed LoRA job,
`axiom_training_job_prediction_compare` verifies that the baseline used the
job's saved base model, the candidate used that base with the saved adapter,
and both jobs used the same dataset and generation settings. It then returns
the bounded exact-match transitions and lexical metric scores above over all
compared rows. It reuses the training-status and prediction-comparison
permissions, runs no inference, writes no files, and does not verify model or
adapter contents or measure semantic quality.

Evaluations created from prediction jobs also persist bounded run provenance:
the job ID, workspace-relative dataset/output/model/adapter references, field
names, generation settings, completed row count, prompt-truncation count, and
the output artifact fingerprint. It contains no prompts, predictions, or source
rows. MCP history exposes only an allowlisted summary and omits fingerprints;
the local API and report export retain the fingerprint. Provenance identifies
the recorded paths and settings, but does not guarantee reproducibility when
model files, runtime versions, or hardware change.
