"""Exact frozen-ranking gain decomposition and privileged newcomer-only headroom."""
import argparse
from collections import defaultdict
import gzip
import json
import math
from pathlib import Path

from check_head_release import label_bank
from score_query_fusion_ce import digest
from test_support_anchors import bootstrap


def load(path):
    with gzip.open(path, 'rt', encoding='utf8') as f:
        return json.load(f)


def diagnose(packet, gold):
    assert digest(packet['rows']) == packet['sha256']
    groups = defaultdict(lambda: defaultdict(list))
    records = []
    for row in packet['rows']:
        d,q,c = row['domain'],row['qid'],row['cohort']
        labels = gold[d,q]
        assert labels
        original, expanded = (row['ranks'][k] for k in ('original','expanded'))
        old,new = (set(row['pools'][k]) for k in ('original','expanded'))
        assert len(original) == len(set(original)) == len(expanded) == len(set(expanded)) == 100
        assert set(original) == old and set(expanded) == new
        newcomers,departed,survivors = new-old,old-new,old&new
        ideal = sum(1/math.log2(i+2) for i in range(min(10,len(labels))))
        def contributions(seq, selected):
            return sum(1/math.log2(i+2) for i,doc in enumerate(seq[:10]) if doc in labels and doc in selected)/ideal
        before = contributions(original,old)
        after = contributions(expanded,new)
        add = contributions(expanded,newcomers)
        lose = -contributions(original,departed)
        displacement = contributions(expanded,survivors)-contributions(original,survivors)
        assert abs(after-before-add-lose-displacement) < 1e-12
        values = dict(original_ndcg=before,expanded_ndcg=after,delta=after-before,
                      newcomer_gain=add,departed_loss=lose,survivor_displacement=displacement,
                      relevant_newcomers=len(newcomers&labels),relevant_departed=len(departed&labels),
                      relevant_survivors=len(survivors&labels),
                      relevant_newcomers_top10=len(newcomers&labels&set(expanded[:10])),
                      relevant_survivors_top10=len(survivors&labels&set(expanded[:10])),
                      has_relevant_newcomer=int(bool(newcomers&labels)),
                      expanded_pool_oracle=sum(1/math.log2(i+2) for i in range(min(10,len(new&labels))))/ideal)
        if newcomers&labels:
            values['newcomer_conversion'] = len(newcomers&labels&set(expanded[:10]))/len(newcomers&labels)
        if survivors&labels:
            values['survivor_conversion'] = len(survivors&labels&set(expanded[:10]))/len(survivors&labels)
        for budget in (1,3):
            eligible = sorted(newcomers&labels)
            k = min(budget,len(eligible),sum(doc not in labels for doc in original[:10]))
            removed = {doc for doc in reversed(original[:10]) if doc not in labels}
            # Preserve the original ordering; drop only the last k nonrelevant slots.
            removed = set([doc for doc in reversed(original[:10]) if doc in removed][:k])
            seq = eligible[:k] + [doc for doc in original[:10] if doc not in removed]
            assert len(seq) == len(set(seq)) == 10
            assert [doc for doc in seq if doc in old] == [doc for doc in original[:10] if doc not in removed]
            upper = contributions(seq,old|new)
            assert upper >= before-1e-12
            values[f'oracle_newcomer{budget}'] = upper
            values[f'oracle_newcomer{budget}_gain'] = upper-before
        for name,value in values.items():
            groups[c][name].append((d,q,value))
        records.append(dict(qid=q,domain=d,cohort=c,values=values))
    metrics={c:{k:bootstrap(v) for k,v in group.items()} for c,group in groups.items()}
    return dict(source_sha256=packet['sha256'],panels=metrics,rows=records,
                interpretation='Exploratory label-based diagnosis; oracle uses relevance labels and is not deployable')


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,required=True)
    cli.add_argument('--input',type=Path,required=True)
    cli.add_argument('--dataset',choices=('reteco','musique'),required=True)
    cli.add_argument('--output',type=Path,required=True)
    args=cli.parse_args()
    packet=load(args.input)
    gold=label_bank(packet['rows'],args.root/'data/track1_tempo' if args.dataset=='reteco' else None,
                    args.root/'data/external_evidence_20261129',args.dataset)
    output=diagnose(packet,gold)
    with gzip.open(args.output,'wt',encoding='utf8') as f:
        json.dump(output,f,ensure_ascii=False)
    for c,m in output['panels'].items():
        print(c,{k:round(m[k]['point'],6) for k in (
            'original_ndcg','expanded_ndcg','newcomer_gain','departed_loss','survivor_displacement',
            'oracle_newcomer1_gain','oracle_newcomer3_gain','newcomer_conversion','survivor_conversion') if k in m})
        print('counts',{k:m[k]['unweighted_sum'] for k in ('relevant_newcomers','relevant_newcomers_top10','relevant_departed','has_relevant_newcomer')})


if __name__=='__main__':
    main()
