"""Separate label-free markup inventory from a fixed TRAIN-only ranking control."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re
import json
from time import perf_counter, process_time
from conditional_residual_retrieval import load, save, file_sha
from score_query_fusion_ce import digest


def prepare(root, output):
    begun = perf_counter()
    cpu_begun = process_time()
    source_path = root/'github_repo/results/analysis/adapted_probe_bge_rankings_20261202.json.gz'
    source = load(source_path)
    assert digest(source['rows']) == source['sha256']
    lock = load(root/'experiments/strong-dense-backbone-20261202/queries.private.json.gz')
    needed = defaultdict(set)
    for r in source['rows']:
        needed[r['domain']].update(r['ranks']['original/local'])
    pattern = re.compile(r'\[url(?:=|\])',re.IGNORECASE)
    features, inventory = {}, {}
    for domain in sorted(needed):
        path = root/'data/track1_tempo'/domain/'documents.jsonl'
        corpus_hash = file_sha(path)
        assert corpus_hash == lock['source_corpora'][domain]['corpus_sha256']
        bins = Counter()
        found = {}
        count = 0
        for line in path.open(encoding='utf8'):
            if not line.strip():
                continue
            row = json.loads(line)
            value = len(pattern.findall(row['content']))
            bins['0' if value == 0 else '1' if value == 1 else '2-4' if value < 5 else '5+'] += 1
            count += 1
            if row['id'] in needed[domain]:
                found[row['id']] = value
        assert set(found) == needed[domain]
        features[domain] = found
        inventory[domain] = dict(documents=count,tag_count_bins=dict(bins),corpus_sha256=corpus_hash,
                                 flagged_documents=bins['2-4']+bins['5+'])
        print('Corpus markup inventory',domain,count,'flagged',bins['2-4']+bins['5+'],flush=True)
    rows = [dict(domain=r['domain'],qid=r['qid'],cohort=r['cohort'],docs=r['ranks']['original/local'],
                 opening_url_tag_counts=[features[r['domain']][doc] for doc in r['ranks']['original/local']]) for r in source['rows']]
    assert len(rows) == 433 and sum(v['documents'] for v in inventory.values()) == 1167159
    result = dict(rows=rows,sha256=digest(rows),prediction_sha256=source['sha256'],inventory=inventory,
        threshold=2,pattern=pattern.pattern,no_gold_read=True,scan_wall_seconds=perf_counter()-begun,cpu_process_seconds=process_time()-cpu_begun,
        new_model_inputs=0,prompt_tokens=0,gpu_seconds=0,
        scope='Source-content markup count only; document identifiers used for lookup, never as model features')
    save(output,result)
    print('Full corpus markup preparation frozen',len(rows),flush=True)


def grade(root, prepared, output):
    packet = load(prepared)
    assert packet['no_gold_read'] and digest(packet['rows']) == packet['sha256'] and packet['threshold'] == 2
    from check_head_release import label_bank
    from ir_metrics import ndcg_at_k
    from test_support_anchors import bootstrap
    gold = label_bank(packet['rows'],root/'data/track1_tempo',None,'reteco')
    records = defaultdict(lambda:defaultdict(list))
    details = []
    unique_flagged_positive = set()
    for r in packet['rows']:
        relevant = gold[r['domain'],r['qid']]
        flagged = {doc for doc,n in zip(r['docs'],r['opening_url_tag_counts'],strict=True) if n >= 2}
        baseline = r['docs']
        blind = [d for d in baseline if d not in flagged]+[d for d in baseline if d in flagged]
        bad = flagged-relevant
        oracle = [d for d in baseline if d not in bad]+[d for d in baseline if d in bad]
        assert len(blind) == len(oracle) == len(set(blind)) == 100 and set(blind) == set(baseline)
        values = {name:ndcg_at_k(rank,relevant,10) for name,rank in [('baseline',baseline),('blind',blind),('optimistic',oracle)]}
        values['blind_delta'] = values['blind']-values['baseline']
        values['optimistic_delta'] = values['optimistic']-values['baseline']
        assert values['optimistic']+1e-12 >= values['blind']
        assert values['optimistic']+1e-12 >= values['baseline']
        values.update(flagged_in100=len(flagged),flagged_in10=len(flagged&set(baseline[:10])),
                      flagged_judged_positive=len(flagged&relevant))
        unique_flagged_positive.update((r['domain'],r['qid'],d) for d in flagged&relevant)
        for panel in [r['cohort']]+([r['cohort']+'_no_iota'] if r['domain'] != 'iota' else []):
            for name,value in values.items():
                records[panel][name].append((r['domain'],r['qid'],value))
        details.append(dict(domain=r['domain'],qid=r['qid'],cohort=r['cohort'],metrics=values))
    summaries = {panel:{name:bootstrap(values) for name,values in group.items()} for panel,group in records.items()}
    opportunity = all(summaries[p]['optimistic_delta']['point'] >= .01 for p in ('242','191'))
    delta = [summaries[p]['blind_delta'] for p in ('242','191')]
    advances = opportunity and all(p['point'] > 0 and p['leave_one_domain_range'][0] > 0 for p in delta) and any(p['point'] >= .01 for p in delta) and any(p['ci95'][0] > 0 for p in delta)
    save(output,dict(panels=summaries,opportunity_gate=opportunity,blind_advancement_gate=advances,
        unique_flagged_judged_positive_pairs=len(unique_flagged_positive),preparation_sha256=packet['sha256'],
        scan_wall_seconds=packet.get('scan_wall_seconds',packet.get('cpu_seconds')),
        cpu_process_seconds=packet.get('cpu_process_seconds'),new_model_inputs=0,prompt_tokens=0,gpu_seconds=0,
        scope='Repeated official TRAIN panels; markup is not a semantic spam judgment. Optimistic result is gold-informed diagnostic only.',
        decision='Advance to separately locked validation' if advances else 'Close this exact markup feature; no threshold/penalty search'))
    save(root/'experiments/corpus-markup-control-20261202-query-metrics.private.json.gz',dict(rows=details,sha256=digest(details)))
    for panel in ('242','191'):
        print(panel,'optimistic_delta',summaries[panel]['optimistic_delta']['point'],'blind_delta',summaries[panel]['blind_delta']['point'])
    print('Markup control advancement gate',advances)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('prepare','grade'))
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    cli.add_argument('--prepared',type=Path,default=Path('D:/RETECO/github_repo/results/analysis/corpus_markup_preparation_20261202.json.gz'))
    cli.add_argument('--output',type=Path,required=True)
    a = cli.parse_args()
    prepare(a.root,a.output) if a.stage == 'prepare' else grade(a.root,a.prepared,a.output)
