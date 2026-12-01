# Data Sources & Licensing Policy

This document records the primary and supplementary data sources evaluated for `ripot`, their licenses, technical scope, known limitations, and strict usage boundaries.

---

## Untrusted Data & Security Boundaries

All external repository content (issue titles/bodies, comments, PR descriptions, `CONTRIBUTING.md`, timeline events, and third-party dataset text) is **untrusted external data**:

- Text is normalized and bounded via `sanitize_text` / `sanitize_optional_text` (stripping control characters and bounding length).
- Never execute shell snippets, workflows, or instructions found inside collected repositories.
- Dataset manifests (`data/manifests/*.json`) store **only** aggregate counts, repository lists, schema version, timestamps, and processed file SHA-256 digests—never raw external text or API tokens.

---

## Source A: GitHub REST & GraphQL APIs (Primary)

- **Role**: Primary ground-truth source for contribution readiness triage.
- **Collection Mechanism**: Read-only `ripot collect` (`GitHubClient` + `GitHubCollector` + `SQLiteStore`), using conditional HTTP caching (`ETag` / `Last-Modified` -> `304 Not Modified`), rate-limit header awareness, exponential backoff on secondary limits, and resumable collection runs.
- **Signals Collected**:
  - Repository metadata (`/repos/{owner}/{repo}`), including `has_issues`, `is_fork`, `parent`, `license`, and `CONTRIBUTING.md` policy files.
  - Issues (`/repos/{owner}/{repo}/issues`, strictly filtering out pull requests returned on `/issues`).
  - Issue comments (`/issues/{n}/comments`) and timeline events (`/issues/{n}/timeline`) for cross-references, assignments, and closures.
  - Related pull requests (`/pulls/{m}`) and optional read-only GraphQL `closingIssuesReferences`.
- **Strengths**: Captures live open/closed state, timeline events, assignee state, and repository contribution rules at an explicit `observed_at` timestamp.

---

## Source B: GH Archive (`https://www.gharchive.org/`)

- **Role**: Bounded supplementary event discovery and activity sampling.
- **Format & Endpoint**: Hourly compressed NDJSON event streams at `https://data.gharchive.org/{YYYY-MM-DD-H}.json.gz`.
- **Licensing & Attribution**:
  - GH Archive tooling/code: **MIT**.
  - GH Archive website documentation: **CC-BY-4.0**.
  - Underlying event payloads: public GitHub timeline events subject to GitHub Terms of Service.
- **Usage Policy (Strict Bounded Sampling)**:
  - `ripot dataset fetch-gharchive` streams `.json.gz` bytes incrementally and stops immediately at `--limit` (default `200`).
  - **Never** download unbounded multi-day/monthly bulk archives (respecting the tight local disk budget).
  - Retains only relevant event types: `IssuesEvent`, `IssueCommentEvent`, `PullRequestEvent`, `PullRequestReviewCommentEvent`.
- **Limitations**:
  - Public event stream records lack full PR diffs, complete issue timelines, historical cross-references, and `CONTRIBUTING.md` policies.
  - Every sampled record is marked `requires_api_enrichment=True` and must be enriched via Source A (GitHub APIs) before triage labelling.

---

## Source C: `princeton-nlp/SWE-bench`

- **Role**: Supplementary **semantic issue–PR matching** only.
- **License**: **MIT**.
- **Scale & Scope**: 21,527 rows across 12 Python repositories.
- **Adapter**: `SWEBenchSemanticPair` and `parse_swebench_record` in `src/ripot/discovery/sources.py`, which always set `semantic_matching_only=True` and never emit `ACTIONABLE`.
- **Limitations & Explicit Restriction**:
  - **NOT** a contribution availability dataset: every SWE-bench instance is a historical, already-resolved bug with a known fix patch.
  - Does not contain live open-issue state, claim comments, `CONTRIBUTING.md` restrictions, or competing open PRs.
  - Must never be used to label issues as `ACTIONABLE`.

---

## Source D: Hugging Face Datasets Reviewed

### Accepted (Semantic Matching Only)

| Dataset | License | Scale | Permitted Use |
| --- | --- | --- | --- |
| `nebius/SWE-rebench-V2-PRs` | `cc-by-4.0` | 126,300 PRs across 17+ languages | Supplementary semantic issue–PR matching / multilingual PR linkage only (not contribution availability). |

### Rejected

| Dataset | Rejection Reason |
| --- | --- |
| `SWE-bench/SWE-smith` | Synthetic tasks/bugs rather than organic contributor-facing issue and PR interactions. |
| `sharjeelyunus/github-issues-dataset` | ML-imputed priority/severity labels; lacks PR linkage and contribution availability ground truth. |
| `25b3nk/github-issues` | Undefined license and no contribution triage annotations. |
| `Rami/multi-label-class-github-issues-text-classification` | Unlicensed and restricted to a single repository. |
| `lewtun/github-issues` | Unlicensed educational/tutorial subset unsuitable for production training or evaluation. |
| `bigcode/the-stack-github-issues` | Auto-gated dataset containing mixed per-repository licenses requiring complex license filtering without contribution-readiness labels. |
