"""Inventory saved official-dev rankings without opening relevance judgments or scoring."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import re
import subprocess

import numpy as np

from conditional_residual_retrieval import DOMAINS,save
from score_query_fusion_ce import digest


REPO=Path(__file__).resolve().parents[1]
DOMAIN=re.compile(r'(?<![a-z])('+'|'.join(DOMAINS)+r')(?![a-z])')


def inventory(root,revision):
    git=lambda *a:subprocess.check_output(['git',*a],cwd=REPO)
    tree=git('rev-parse',revision).decode().strip()
    files=git('ls-tree','-r','-z',tree,'--','runs').split(b'\0')
    topics={}
    for d in DOMAINS:
        path=root/'data/track1_tempo'/d/'examples_dev.jsonl'
        with path.open(encoding='utf8') as stream:topics[d]={json.loads(l)['id'] for l in stream if l.strip()}
    assert sum(map(len,topics.values()))==519
    blobs={};groups=defaultdict(dict);counts=Counter();all_orders=defaultdict(set);all_sets=defaultdict(set)
    proc=subprocess.Popen(['git','cat-file','--batch'],cwd=REPO,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    try:
        for entry in files:
            if not entry:continue
            head,name=entry.split(b'\t',1);name=name.decode('utf8')
            if not name.endswith('.trec'):continue
            counts['tracked_trec']+=1
            matches=DOMAIN.findall(name)
            if len(matches)!=1:
                raise ValueError(f'Unrecognized domain in {name}')
            d=matches[0];blob=head.decode().split()[-1]
            cache=(d,blob)
            if cache not in blobs:
                proc.stdin.write((blob+'\n').encode());proc.stdin.flush()
                received,kind,size=proc.stdout.readline().split()
                assert kind==b'blob' and received.decode()==blob
                data=proc.stdout.read(int(size));assert proc.stdout.read(1)==b'\n'
                seen=set();ranks=defaultdict(dict)
                for raw in data.splitlines():
                    if not raw.strip():continue
                    q,_,doc,k,_,_=raw.decode('utf8').split()
                    seen.add(q)
                    if q not in topics[d]:continue
                    pos=int(k)
                    if 1<=pos<=10:
                        assert pos not in ranks[q]
                        ranks[q][pos]=doc
                top={q:tuple(entries[i] for i in range(1,11)) for q,entries in ranks.items() if len(entries)==10}
                assert all(len(set(order))==10 for order in top.values())
                blobs[cache]=(seen,top)
            seen,top=blobs[cache]
            if not seen or not seen<=topics[d]:
                counts['other_or_mixed_query_inventory']+=1
                continue
            counts['dev_inventory_files']+=1
            template=DOMAIN.sub('{domain}',name)
            groups[template][d]=(seen==topics[d] and top.keys()==topics[d],top,blob)
            for q,order in top.items():
                all_orders[d,q].add(order);all_sets[d,q].add(tuple(sorted(order)))
    finally:
        proc.stdin.close();proc.wait()
    assert proc.returncode==0
    entries={};bundles=defaultdict(list);set_bundles=defaultdict(list);complete_by_question=defaultdict(set)
    for template,by_dom in sorted(groups.items()):
        full=set(by_dom)==set(DOMAINS) and all(v[0] for v in by_dom.values())
        item=dict(path_template=template,fully_covered_domains=sorted(d for d,v in by_dom.items() if v[0]),
                  rows_with_complete_top10=sum(len(v[1]) for v in by_dom.values()),all_domains_and_questions=full,
                  input_blobs={d:v[2] for d,v in by_dom.items()})
        if full:
            all_rows=[(d,q,by_dom[d][1][q]) for d in DOMAINS for q in sorted(topics[d])]
            ordered=digest(all_rows);members=digest([(d,q,sorted(rank)) for d,q,rank in all_rows])
            bundles[ordered].append(template);set_bundles[members].append(template)
            item.update(top10_order_sha256=ordered,top10_members_sha256=members)
            for d,q,rank in all_rows:complete_by_question[d,q].add(rank)
        entries[template]=item
    per_query=[dict(domain=d,qid=q,orders=len(all_orders[d,q]),sets=len(all_sets[d,q]),complete_bundle_orders=len(complete_by_question[d,q]))
               for d in DOMAINS for q in sorted(topics[d])]
    def distribution(key):
        values=[r[key] for r in per_query]
        return dict(minimum=min(values),median=float(np.median(values)),maximum=max(values),histogram=dict(sorted(Counter(values).items())))
    packet=dict(tree=tree,counts=dict(counts),dev_path_families=len(groups),complete_families=sum(map(len,bundles.values())),
                distinct_complete_orders=len(bundles),distinct_complete_memberships=len(set_bundles),families=entries,
                identical_order_families=[v for v in bundles.values() if len(v)>1],
                per_query=per_query,distributions={k:distribution(k) for k in ('orders','sets','complete_bundle_orders')},
                scope='Tracked runs/ TREC files; official dev topic IDs and stored rank positions only. No scoring or label access.')
    target=REPO/'results/analysis/official_dev_prediction_inventory_20261203.json.gz'
    save(target,packet)
    print({k:packet[k] for k in ('counts','dev_path_families','complete_families','distinct_complete_orders','distinct_complete_memberships')})
    print({k:[v[t] for t in ('minimum','median','maximum')] for k,v in packet['distributions'].items()})


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'));cli.add_argument('--revision',default='5febbba')
    a=cli.parse_args();inventory(a.root,a.revision)
