"""Prepare and search the isolated 767-question second-retriever order study."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

from conditional_residual_retrieval import DOMAINS, load, save
from score_query_fusion_ce import digest

PUBLIC = Path(__file__).resolve().parents[1] / 'results/analysis'
LOCK = PUBLIC / 'native_second_retriever_order_lock_20261203.json.gz'


def questions(root, work):
    assignment = json.loads((PUBLIC/'native_crossfit_assignment_20261203.json').read_text(encoding='utf8'))
    assert digest(assignment['rows']) == assignment['sha256']
    screen = load(PUBLIC/'native_fixed_budget_nomination_ranks_20261203.json.gz')
    assert digest(screen['rows']) == screen['sha256']
    excluded = {(r['domain'], r['qid']) for r in screen['rows']}
    fam = {(d,q.rsplit('_',1)[0]) for d,q in excluded}
    components = {r['component'] for r in assignment['rows'] if (r['domain'],r['qid']) in excluded}
    inputs = {}
    for fold in range(3):
        packet = load(root/f'experiments/native-crossfit-20261203/fold{fold}/held-inputs.private.json.gz')
        assert packet['input_sha256'] == digest(packet['rows'])
        inputs.update({(r['domain'],r['qid'],fold):r['query'] for r in packet['rows']})
    rows = [dict(r,query=inputs[r['domain'],r['qid'],r['fold']]) for r in assignment['rows']
            if r['component'] not in components and (r['domain'],r['qid'].rsplit('_',1)[0]) not in fam]
    assert len(rows)==767 and Counter(r['fold'] for r in rows)=={0:257,1:244,2:266}
    original = load(root/'experiments/strong-dense-backbone-20261202/queries.private.json.gz')
    packet=dict(rows=rows,sha256=digest(rows),instruction=original['instruction'],query_caps=[2048],
                source_corpora=original['source_corpora'])
    save(work/'queries.private.json.gz', packet)
    save(LOCK,dict(queries=[{k:v for k,v in r.items() if k!='query'} for r in rows],
                   sha256=packet['sha256'],screen_sha256=screen['sha256'],assignment_sha256=assignment['sha256'],
                   domains=dict(Counter(r['domain'] for r in rows)),components=len({r['component'] for r in rows})))


def search(root, work):
    locked=load(work/'queries.private.json.gz')
    assert digest(locked['rows'])==locked['sha256']==load(LOCK)['sha256']
    from search_locked_native_index import search as exact_search
    store=root/'experiments/strong-dense-backbone-20261202/server'
    if not (work/'second-search.json.gz').exists():
        exact_search(work,store,root/'data/track1_tempo')
    found=load(work/'second-search.json.gz')
    assert found['query_sha256']==locked['sha256'] and digest(found['rows'])==found['sha256']
    for d in DOMAINS:
        identity=json.loads((store/d/'document-profile.json').read_text(encoding='utf8'))
        assert found['vector_sha256'][d]==identity['vector_sha256']
    qmap={(r['domain'],r['qid']):r for r in locked['rows']}
    assert set(qmap)=={(r['domain'],r['qid']) for r in found['rows']} and len(qmap)==len(found['rows'])
    previous={}
    for fold in range(3):
        subset=load(root/f'experiments/native-crossfit-20261203/fold{fold}/held-retrieval.json.gz')
        assert digest(subset['rows'])==subset['sha256']
        previous.update({(r['domain'],r['qid']):r for r in subset['rows']})
    predictions=[]
    for new in found['rows']:
        key=new['domain'],new['qid']
        first=previous[key]['docs']
        second=new['second']
        mixed=list(dict.fromkeys(doc for pair in zip(first,second,strict=True) for doc in pair))[:100]
        assert all(len(set(pool))==len(pool)==100 for pool in (first,second,mixed))
        predictions.append(dict(domain=key[0],qid=key[1],fold=qmap[key]['fold'],
                                first=first,second=second,mixed=mixed))
    save(work/'retrieval.json.gz',dict(rows=predictions,sha256=digest(predictions),
                                       search_seconds=found['seconds'],native_search_sha256=found['sha256']))
    queries_by_id={(r['domain'],r['qid']):r['query'] for r in locked['rows']}
    for fold in range(3):
        original=load(root/f'experiments/native-crossfit-20261203/fold{fold}/held-inputs.private.json.gz')
        rows=[dict(dataset=r['domain'],domain=r['domain'],qid=r['qid'],
                   query=queries_by_id[r['domain'],r['qid']],docs=r['mixed']) for r in predictions if r['fold']==fold]
        # Inherited score files use the full frozen fold query inventory identity.
        save(work/f'fold{fold}-inputs.private.json.gz',dict(rows=rows,input_sha256=digest(rows),
             query_sha256=original['query_sha256']))


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('questions','search'))
    parser.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    args=parser.parse_args()
    folder=args.root/'experiments/second-retriever-order-20261203'
    folder.mkdir(exist_ok=True)
    (questions if args.stage=='questions' else search)(args.root,folder)
