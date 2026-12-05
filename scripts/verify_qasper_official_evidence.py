"""Replay all fixed ten-paragraph outputs through QASPER's original text-evidence scorer."""
import argparse
from collections import defaultdict
import importlib.util
import json
from pathlib import Path

from conditional_residual_retrieval import file_sha,load
from prepare_qasper_paragraph_transfer import PUBLIC,WORK,paragraphs_id,read_release
from score_query_fusion_ce import digest
from search_qasper_paragraph_transfer import GLOBAL_RANKS,MARGIN_RANKS,RANKS,SAMPLED_RANKS


def verify(work,boundary=False,all_papers=False):
    path=work/'qasper_evaluator.py'
    assert file_sha(path)=='781aba7cd8e524bef4f0a1b4bf3504e5b02cb1d8d5bf32a8f0a89dfa83e86bfe'
    spec=importlib.util.spec_from_file_location('published_qasper_evaluator',path)
    scorer=importlib.util.module_from_spec(spec);spec.loader.exec_module(scorer)
    release=read_release(work)
    gold=scorer.get_answers_and_evidence(release,text_evidence_only=True)
    literal={};global_literals={}
    for paper,r in release.items():
        for text in [r['abstract']]+[s for sec in r['full_text'] for s in sec['paragraphs']]:
            if text.strip() and 'FLOAT SELECTED' not in text:
                doc=paragraphs_id(text)
                literal.setdefault((paper,doc),text)
                global_literals.setdefault(doc,text)
    report={}
    studies=[('boundary',MARGIN_RANKS)] if boundary else [('switches',RANKS),('competition',SAMPLED_RANKS)]
    if all_papers:
        studies=[('all_papers_boundary',GLOBAL_RANKS)]
    for name,path in studies:
        ranks=load(path)
        assert digest(ranks['rows'])==ranks['sha256']
        models=defaultdict(list)
        for fold in sorted({r['fold'] for r in ranks['rows']}):
            rows=[r for r in ranks['rows'] if r['fold']==fold]
            assert len(rows)==len(gold)==1451
            for c in rows[0]['ranks']:
                submission={r['qid']:dict(answer='',evidence=[literal.get((r['paper'],d),global_literals[d]) if all_papers
                                                            else literal[r['paper'],d] for d in r['ranks'][c]]) for r in rows}
                assert submission.keys()==gold.keys()
                got=scorer.evaluate(gold,submission)['Evidence F1']
                manual=sum(max(scorer.paragraph_f1_score(submission[q]['evidence'],v['evidence']) for v in refs)
                           for q,refs in gold.items())/len(gold)
                assert abs(got-manual)<1e-12
                models[c].append(got)
        report[name]=dict(per_fold=models,mean={k:sum(v)/len(v) for k,v in models.items()},rank_sha256=ranks['sha256'])
    if all_papers:
        destination=PUBLIC/'qasper_all_papers_boundary_evidence_f1_20261205.json'
    else:
        destination=PUBLIC/('qasper_boundary_publisher_evidence_f1_20261205.json' if boundary else 'qasper_publisher_evidence_f1_20261203.json')
    destination.write_text(json.dumps(dict(questions=1451,papers=len(release),results=report,
         metric='QASPER v0.3 text-only Evidence F1, submitting <=10 paragraphs; answer scores omitted',
         evaluator_sha256=file_sha(work/'qasper_evaluator.py')),indent=2)+'\n',encoding='utf8')
    print('QASPER publisher metric',{k:v['mean'] for k,v in report.items()})


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work',type=Path,default=WORK)
    modes=cli.add_mutually_exclusive_group()
    modes.add_argument('--boundary',action='store_true')
    modes.add_argument('--all-papers',action='store_true')
    args=cli.parse_args();verify(args.work,args.boundary,args.all_papers)
