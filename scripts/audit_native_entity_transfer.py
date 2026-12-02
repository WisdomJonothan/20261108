"""Audit frozen native expansion transitions; does not select or change a policy."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path

from score_query_fusion_ce import digest


def load(path):
    with gzip.open(path, 'rt', encoding='utf8') as f:
        return json.load(f)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    packet = load(args.work / 'predictions.json.gz')
    assert digest(packet['rows']) == packet['sha256']
    source = load(args.work / 'inputs.private.json.gz')
    generated = load(args.work / 'extractions.private.json.gz')
    assert digest(source['rows']) == source['sha256'] == generated['input_sha256']
    assert digest(generated['rows']) == generated['sha256']
    gs = {r['qid']: r for r in generated['rows']}
    groups = defaultdict(lambda: defaultdict(float))
    samples = []
    for row in packet['rows']:
        key = row['domain'] + '::' + row['qid']
        generation = gs[key]
        old, new = map(set, (row['pools']['original'], row['pools']['expanded']))
        original, expanded, restored = (row['ranks'][k] for k in ('original', 'expanded', 'restored'))
        newcomers = new - old
        survivors = old & new
        old_survivors = [d for d in original if d in survivors]
        new_survivors = [d for d in expanded if d in survivors]
        assert [d for d in restored if d in survivors] == old_survivors
        assert [(i,d) for i,d in enumerate(restored) if d in newcomers] == [
            (i,d) for i,d in enumerate(expanded) if d in newcomers]
        values = dict(n=1, invalid_json=int(row['invalid_json']),
                      no_accepted_phrase=int(not row['phrases']),
                      same_tokens=int(row['audit']['same_tokens']),
                      appended_invisible=int(row['audit']['appended_invisible']),
                      newcomers=len(newcomers), newcomers_top10=sum(d in newcomers for d in expanded[:10]),
                      queries_newcomers_top10=int(any(d in newcomers for d in expanded[:10])),
                      survivors_reordered=int(old_survivors != new_survivors),
                      restored_top10_changed=int(restored[:10] != original[:10]),
                      expansion_top10_changed=int(expanded[:10] != original[:10]),
                      restore_vs_expansion_top10_changed=int(restored[:10] != expanded[:10]),
                      prompt_tokens=generation['prompt_tokens'], generated_tokens=generation['generated_tokens'],
                      generation_seconds=generation['seconds'])
        for group in (row['cohort'], row['cohort'] + '/' + row['domain']):
            for k,v in values.items():
                groups[group][k] += v
        if row['invalid_json'] and len(samples) < 8:
            samples.append(dict(qid=key, output=generation['followup']))
    clock = json.loads((args.work / 'rerank-process-clock.json').read_text(encoding='utf-8-sig'))
    finished = datetime.fromtimestamp((args.work / 'predictions.json.gz').stat().st_mtime, timezone.utc)
    clock['finished_utc'] = finished.isoformat()
    clock['phase_seconds'] = (finished - datetime.fromisoformat(clock['started_utc'].replace('Z', '+00:00'))).total_seconds()
    assert clock['phase_seconds'] > 0
    output = dict(source_rankings_sha256=packet['sha256'],
                  purpose='Label-blind audit, no policy fitting and no relevance labels accessed',
                  groups=dict(groups), invalid_json_examples=samples, rerank_clock=clock,
                  generation_peak_allocated_mib=max(r['peak_allocated_mib'] for r in generated['rows']),
                  generation_peak_reserved_mib=max(r['peak_reserved_mib'] for r in generated['rows']))
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding='utf8')
    for key in ('242','191'):
        print(key, dict(groups[key]))
    print('rerank_phase_seconds',clock['phase_seconds'])


if __name__ == '__main__':
    main()
