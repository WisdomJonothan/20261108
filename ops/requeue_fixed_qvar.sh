#!/usr/bin/env bash
# Re-run the arms whose dev numbers were produced by run_chunk_rerank_qvar.py
# before it split title/body correctly (fixed 2026-11-13). Fresh TAGs keep the
# old, confounded runs on disk for comparison.
set -u
cd "$(dirname "$0")/.."
run () {  # tag ckpt qmode qcap
  echo "=== $(date +%H:%M:%S) $1 ($2 $3 $4)"
  bash ops/final_eval.sh "$1" "$2" "$3" "$4" 1 1 >> "logs/requeue_$1.log" 2>&1
  echo "=== $(date +%H:%M:%S) $1 done rc=$?"
}
run lx_possum2 results/ce_ft/lx_possum/best title 256
run lx_ep1b    results/ce_ft/lx_possum/epoch1 title 256
run sx_l03b    results/ce_ft/sx_l03/best title 256
run sx_l10b    results/ce_ft/sx_l10/best title 256
run cx_bfb     results/ce_ft/cx_bf/best title 256
echo "=== ALL DONE $(date +%H:%M:%S)"
