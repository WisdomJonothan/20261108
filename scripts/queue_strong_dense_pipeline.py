"""Consume completed index domains with the locked native retrieval/BGE recipe.

No training, metric evaluation or relevance-field access. The independent index
encoder stays unchanged. This worker waits for an explicitly named existing CE
queue before occupying its GPU, then pipelines whole completed domains.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work', type=Path, required=True)
    cli.add_argument('--scripts', type=Path, required=True)
    cli.add_argument('--data-root', type=Path, required=True)
    cli.add_argument('--model', type=Path, required=True)
    cli.add_argument('--baseline', type=Path, required=True)
    cli.add_argument('--ce-cache', type=Path, required=True)
    cli.add_argument('--index-pid', type=int, required=True)
    cli.add_argument('--wait-ce-pid', type=int)
    a = cli.parse_args()
    from conditional_residual_retrieval import load, save
    packet = load(a.work / 'queries.private.json.gz')
    if a.wait_ce_pid:
        print('Waiting for earlier own CE queue', a.wait_ce_pid, flush=True)
        while alive(a.wait_ce_pid):
            time.sleep(20)
    pending = set(packet['source_corpora'])
    while pending:
        progressed = False
        for domain in sorted(pending):
            folder = a.work / domain
            if not (folder / 'documents.fp16.npy').exists() or not (folder / 'document-profile.json').exists():
                continue
            subprocess.run([sys.executable, str(a.scripts / 'retrieve_strong_dense_backbone.py'),
                '--work', str(a.work), '--cache', str(a.work), '--baseline', str(a.baseline),
                '--data-root', str(a.data_root), '--domain', domain], check=True)
            output = folder / 'ce.private.json.gz'
            if not output.exists():
                begun = time.perf_counter()
                subprocess.run([sys.executable, str(a.scripts / 'score_query_fusion_ce.py'),
                    '--inputs', str(folder / 'ce-inputs.private.json.gz'), '--data-root', str(a.data_root),
                    '--model', str(a.model), '--output', str(output), '--cache', str(a.ce_cache),
                    '--checkpoint', str(folder / 'ce-progress.private.json.gz'),
                    '--gpu-fraction', '.1', '--retain-window-scores'], check=True)
                (folder / 'scorer-phase.json').write_text(json.dumps(dict(
                    scorer_process_seconds=time.perf_counter()-begun), indent=2)+'\n')
            scored = load(output)
            retrieval = load(folder / 'retrieval.json.gz')
            assert len(scored['rows']) == len(retrieval['rows'])
            pending.remove(domain)
            progressed = True
            print('Native backbone domain candidate scoring complete', domain, 'remaining', len(pending), flush=True)
            save(a.work / 'pipeline-state.json.gz', dict(remaining=sorted(pending), completed=sorted(set(packet['source_corpora'])-pending),
                 scope='No metrics read; fixed candidate and CE scoring only'))
        if not progressed:
            if not alive(a.index_pid):
                raise RuntimeError('Index process ended before all domains were consumable: '+repr(sorted(pending)))
            time.sleep(20)


if __name__ == '__main__':
    main()
