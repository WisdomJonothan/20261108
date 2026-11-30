# Result artifacts and provenance

[CLAIMS.md](CLAIMS.md) registers published numerical statements;
[CHECKPOINTS.md](CHECKPOINTS.md) and [MODEL_MANIFEST.json](MODEL_MANIFEST.json)
identify the original frozen model files. Run `python scripts/check_claims.py`
from the repository root to check registered values.

| Group | Contents / entry |
| --- | --- |
| `analysis/query_coverage_*_20261130.json` | Latest matched data/budget development, fresh confirmation, full fusion, cost, locks and domain sensitivity |
| `analysis/query_protection_*_20261130.json` | Three-seed evidence-preservation and fixed-CE integration |
| `analysis/query_fusion_*_20261130.json` | Final-ranking objective controls, radius audit and costs |
| `analysis/repository_*_20261201.json` | File inventory, duplicate groups and local-source synchronization hashes |
| `replacement_v2/` | Original replacement experiments, replay inputs and audit evidence |
| `test_replay/` | Submission replay evidence, including the retained evaluation log |
| Other root / analysis JSONs | Earlier domain scores, bootstrap records, candidate statistics and mechanism checks |

Use the [dated reports](../docs/README.md) to identify each artifact's query
population, candidate pool and model. The maintained competition dev score,
the frozen manuscript result and independent dataset scores have separate
scopes; the [version note](../docs/PAPER_VERSION_NOTE_20261130.md) explains them.

Large prediction banks, raw text packets, official corpora and model weights
also have local copies outside Git. Public summary JSONs contain the source
hashes, fixed configuration, uncertainty and actual costs used by the reports.
Negative results and shared identical cache snapshots remain preserved under
their original paths.
