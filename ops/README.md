# Launchers and historical execution helpers

The original [submission wrapper](../docs/SUBMISSION.md) and
[reproduction guide](../docs/REPRODUCE.md) define their inputs, environment
and output paths. Scripts here preserve the launch commands used in earlier
stages; shell and PowerShell versions reflect those environments.

The 2026-12-01 synchronization adds four older local launchers:

| File | Historical role |
| --- | --- |
| `run_fusion100_research.ps1` | The 2026-11-15 four-arm title/full × CE/fusion comparison |
| `fuse_at_weight.sh` | Earlier fusion-weight diagnosis; subsequent corrections remain in the research log |
| `requeue_fixed_qvar.sh` | Rerun an earlier fixed query-view queue |
| `run_qwen3_rest.ps1` | Start the corresponding Windows/Bash Qwen queue |

They retain their original local paths. They are historical records, not a
queue that should be restarted during maintenance. The latest query study's
three-seed commands and checkpoint validation live in
[REPRODUCE.md](../docs/REPRODUCE.md).

`reteco_server/` separately retains earlier server-side diagnostic/patch
helpers. Keep execution helpers and result evidence associated with their
original study when reviewing cleanup candidates.
