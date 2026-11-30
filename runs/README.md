# Ranked retrieval runs

The TREC files retain their original experiment names for reproducibility.
Use [REPRODUCE.md](../docs/REPRODUCE.md) and the corresponding
[research report](../docs/README.md) to identify the scoring population and
model rather than choosing a run from its name alone.

| Pattern | Usual role |
| --- | --- |
| `dense_*` | First-stage retrieval outputs |
| `rerank_*` | CE/reranker experiment outputs |
| `sub_*` | Frozen or experimental fused/submission-style rankings |
| `*_val.trec` | Internal validation results for that experiment's saved query IDs |
| `*_dev.trec` | Development outputs with their population documented in the study |

Training runs are excluded by the existing `runs/*_train.trec` rule and may
be required from the local project to repeat training. The public dev/val
runs and their scores are retained. Exact byte duplicates can occur when
two experiment names select the same output; the
[file audit](../docs/FILE_AUDIT_20261201.md) lists those aliases without removing
paths used by old commands.
