#!/usr/bin/env bash
# Run the paper's frozen dense and chunk-rerank pipeline in an isolated transfer root.
set -euo pipefail

domain=${1:?supply multihop_news or musique}
python=${2:?supply the Python interpreter}
dense_model=${3:?supply the frozen mxbai model directory}
tuned=${4:?supply the frozen RETECO checkpoint}
zero=${5:?supply the original zero-shot BGE checkpoint}

if [[ "$domain" != multihop_news && "$domain" != musique ]]; then
  printf 'Unknown transfer corpus %s\n' "$domain" >&2
  exit 2
fi
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=3

test -f "${domain}-bm25.trec"
test -f transfer-plan.json
mkdir -p "cache-${domain}"
"$python" -u scripts/profile_frozen_external_stage.py --stage dense --profile "${domain}-dense.profile.json" -- \
  --index-data "data/track1_tempo/$domain" --split transfer --model "$dense_model" \
  --tag mxbai --pooling mean --query-prefix "Represent this sentence for searching relevant passages: " \
  --topk 100 --work "cache-$domain" --out "${domain}-dense.trec" --meta "${domain}-dense.meta.json"
for arm in tuned zero; do
  if [[ "$arm" == tuned ]]; then checkpoint=$tuned; else checkpoint=$zero; fi
  "$python" -u scripts/profile_frozen_external_stage.py --stage ce --profile "${domain}-${arm}_ce.profile.json" -- \
    --domain "$domain" --split transfer --run "${domain}-dense.trec" --k 100 --model "$checkpoint" \
    --q-mode title --q-cap-words 256 --q-tokens 256 --win 250 --stride 192 --pool max --batch 32 \
    --out "${domain}-${arm}_ce.trec" --meta "${domain}-${arm}_ce.meta.json"
  "$python" scripts/fuse_scores.py --run-a "${domain}-dense.trec" --run-b "${domain}-${arm}_ce.trec" \
    --norm z --wa 1 --wb 1 --out "${domain}-${arm}_fusion.trec" --json "${domain}-${arm}_fusion.meta.json"
done
