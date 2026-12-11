"""Rehearse the original verified RETECO consensus from frozen shortlist inputs without qrels."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from types import SimpleNamespace

from audit_pinned_pointwise_models import key, read, sha, write


def by_topic(rows):
    result = {key(row): row for row in rows}
    if len(result) != len(rows):
        raise ValueError('Duplicate rehearsal topic')
    return result


def prepare(args):
    from transformers import AutoTokenizer

    from audit_rejected_swap_evidence import read_documents
    from benchmark_pairwise_replacement_v2 import terms
    from predict_maintained_consensus import archived_dev, compute_reference, predict
    from prepare_maintained_evidence import load_bank
    from score_specialist_shortlists import PREFIX, SUFFIX, TEMPORAL_INSTRUCT, evidence

    archive = args.archive
    sample = read(archive/'yuanbao_recovery_sample_20261211.json')
    keys = [(pair['domain'],qid) for pair in sample['pairs'] for qid in pair['qid']]
    if len(keys) != 26 or len(set(keys)) != 26 or len({d for d,_ in keys}) != 13:
        raise ValueError('Use the original paired pointwise sample')
    official = by_topic(archived_dev(archive))
    wide = by_topic(read(args.shortlists/'wide60.json')['queries'])
    narrow = by_topic(read(args.shortlists/'reference30.json')['queries'])
    pending = by_topic(read(args.shortlists/'pending.json')['queries'])
    grades = by_topic(read(args.shortlists/'reasoner14.json')['queries'])
    reference_model = read(archive/'maintained_reference_model_20261203.json')
    references = {v:load_bank([archive/f'rerank_headroom_{v}_scores_20261125.tar.gz'])
                  for v in ('temporal','dispersed')}
    clock = by_topic(read(archive/'official_llm_path_cost_20261203.json')['per_query'])
    pointwise_lock = archive/'maintained_pointwise_checkpoint_lock_20261211.json'
    qwen4b = read(pointwise_lock)['models']['4b']
    for name in ('tokenizer.json','tokenizer_config.json'):
        if sha(args.tokenizer/name) != qwen4b['files'][name]['sha256']:
            raise ValueError(f'Unverified reference-view tokenizer {name}')
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer,local_files_only=True)
    prefix,suffix = (tokenizer.encode(s,add_special_tokens=False) for s in (PREFIX,SUFFIX))
    args.work.mkdir(parents=True,exist_ok=False)
    grouped = defaultdict(list)
    for identity in keys:
        grouped[identity[0]].append(identity)
    packets, baseline, hashes = [], [], {}
    for domain, identities in grouped.items():
        path = args.data_root/domain/'documents.jsonl'
        content = read_documents(path,{doc for k in identities for doc in wide[k]['docs']})
        target = args.work/'data'/domain
        target.mkdir(parents=True)
        with (target/'documents.jsonl').open('x',encoding='utf8',newline='\n') as f:
            for doc,text in sorted(content.items()):
                f.write(json.dumps({'id':doc,'content':text},ensure_ascii=False)+'\n')
        with (target/'examples_dev.jsonl').open('x',encoding='utf8',newline='\n') as f:
            for k in identities:
                f.write(json.dumps({'id':k[1],'query':wide[k]['query']},ensure_ascii=False)+'\n')
        hashes[domain] = {f.name:sha(f) for f in sorted(target.iterdir())}
        for k in identities:
            w,n,original = wide[k],narrow[k],official[k]
            if w['docs'] != original['docs'] or w['docs'][:30] != n['docs'] or w['query'] != n['query']:
                raise ValueError(f'Unexpected fixed shortlist for {k}')
            old = pending[k]
            if old['reference']!=original['reference'] or old['evidence_docs']!=grades[k]['docs']:
                raise ValueError(f'Disagreement between existing archive exports for {k}')
            old_views = {v:bank[k]['scores'] for v,bank in references.items()}
            if compute_reference(n['docs'],old_views,reference_model) != old['reference']:
                raise ValueError(f'The archived reference did not reconstruct for {k}')
            query = n['query']
            vocabulary = terms(query)
            prompt = f'<Instruct>: {TEMPORAL_INSTRUCT}\n<Query>: {query}\n<Document>: '
            inputs = {}
            for view, ledger in (('temporal','reference_single_excerpt'),('dispersed','reference_two_excerpt')):
                bodies = [prompt+evidence(content[d],vocabulary,view) for d in n['docs']]
                tokens = [prefix+b+suffix for b in tokenizer(bodies,add_special_tokens=False)['input_ids']]
                if sum(map(len,tokens)) != clock[k]['tokens_by_stage'][ledger]:
                    raise ValueError(f'The {view} input token count differs from the archive for {k}')
                inputs[view] = tokens
            packets.append({'domain':domain,'qid':k[1],'docs':n['docs'],'inputs':inputs,
                            'archived_scores':{v:[ss[d] for d in n['docs']] for v,ss in old_views.items()}})
            baseline.append({'domain':domain,'qid':k[1],'reference':old['reference'],
                             'evidence_docs':old['evidence_docs'],'final':predict(original)})
    for name, rows in (('reference30.json',[narrow[k] for k in keys]),('wide60.json',[wide[k] for k in keys])):
        write(args.work/name,{'queries':rows})
    write(args.work/'archive-expected.json',{'rows':baseline})
    write(args.work/'reference-model.json',reference_model)
    checkpoint_sha = sha(pointwise_lock)
    packet_path = args.work/'reference-input.private.json.gz'
    write(packet_path,{'variant':'4b','checkpoint_lock_sha256':checkpoint_sha,'rows':packets})
    view_counts = {v:{'prompts':sum(len(r['inputs'][v]) for r in packets),
                      'tokens':sum(sum(map(len,r['inputs'][v])) for r in packets)} for v in packets[0]['inputs']}
    reference_lock = {'variant':'4b','queries':len(packets),'views':view_counts,
                      'packet_sha256':sha(packet_path),'checkpoint_lock_sha256':checkpoint_sha}
    write(args.work/'reference-lock.json',reference_lock)
    write(args.output, {'questions':keys,'reference_input':reference_lock,
                        'wide_input':read(archive/'pointwise_8b_input_lock_20261211.json'),
                        'junior_sha256':read(archive/'yuanbao_recovery_result_20261211.json')['scores_sha256'],
                        'models':{v:read(pointwise_lock)['models'][v]['revision'] for v in ('4b','8b')},
                        'pointwise_lock_sha256':checkpoint_sha,'data_sha256':hashes,
                        'narrow_sha256':sha(args.work/'reference30.json'),'wide_sha256':sha(args.work/'wide60.json'),
                        'archive_expected_sha256':sha(args.work/'archive-expected.json'),
                        'reference_model_sha256':sha(args.work/'reference-model.json')})
    print('Prepared',len(keys),'label-free shortlist handoffs and verified reference tokens',view_counts,flush=True)


def assemble(args):
    from prepare_maintained_evidence import prepare as build_evidence

    spec = read(args.lock)
    work = args.work
    for filename,field in (('reference30.json','narrow_sha256'),('wide60.json','wide_sha256'),
                           ('reference-model.json','reference_model_sha256')):
        if sha(work/filename)!=spec[field]:
            raise ValueError(f'Changed fixed pipeline input {filename}')
    if sha(args.junior)!=spec['junior_sha256']:
        raise ValueError('Use the verified live Yuanbao bank for the same questions')
    for name, variant, input_name, expected_views in (
            ('reference','4b','reference_input',('temporal','dispersed')),
            ('wide','8b','wide_input',('dispersed',))):
        live = read(getattr(args,name))
        if (live['packet_sha256'] != spec[input_name]['packet_sha256'] or
                live['model_revision'] != spec['models'][variant] or live['variant'] != variant):
            raise ValueError(f'Use the exact live {variant} pointwise replay')
        for view in expected_views:
            rows = [{'domain':r['domain'],'qid':r['qid'],'scores':dict(zip(r['docs'],r['scores'][view],strict=True))}
                    for r in live['rows']]
            path = work/f'{name}-{view}.json'
            bank = {'per_query':rows,'source_sha256':sha(getattr(args,name))}
            if path.exists():
                if read(path)!=bank:
                    raise ValueError(f'Existing {name} {view} scores differ from the live input')
            else:
                write(path,bank)
    build_evidence(SimpleNamespace(reference30=work/'reference30.json',wide60=work/'wide60.json',
        reference_model=work/'reference-model.json',temporal=[work/'reference-temporal.json'],
        dispersed=[work/'reference-dispersed.json'],pointwise_8b=[work/'wide-dispersed.json'],yuanbao=[args.junior],
        reasoner_manifest=work/'live-reasoner14.json',pending=work/'live-pending.json'))


def compare(args):
    from lib_reteco import read_trec_run

    spec, work = read(args.lock), args.work
    baseline = work/'archive-expected.json'
    if sha(baseline)!=spec['archive_expected_sha256']:
        raise ValueError('The archived expected rankings differ from the frozen rehearsal lock')
    expected = by_topic(read(baseline)['rows'])
    pending = by_topic(read(work/'live-pending.json')['queries'])
    if expected.keys()!=pending.keys():
        raise ValueError('Final inputs do not cover the locked questions')
    actual = {}
    for domain in sorted({d for d,_ in expected}):
        for qid, values in read_trec_run(args.runs/f'{domain}.trec').items():
            order = [doc for _,_,doc in values]
            if len(order)!=10 or len(set(order))!=10:
                raise ValueError('Each topic needs ten distinct retrieved documents')
            actual[domain,qid] = order
    if expected.keys()!=actual.keys():
        raise ValueError('The final TREC export does not match the sample')
    rows = []
    for k, row in expected.items():
        live, top = pending[k], actual[k]
        rows.append({'domain':k[0],'qid':k[1],'exact_reference':live['reference']==row['reference'],
                     'exact_evidence_order':live['evidence_docs']==row['evidence_docs'],
                     'exact_evidence_set':set(live['evidence_docs'])==set(row['evidence_docs']),
                     'exact_final_order':top==row['final'],'exact_final_set':set(top)==set(row['final']),
                     'final':top,'original_final':row['final']})
    totals = {name:sum(row[name] for row in rows) for name in rows[0] if name.startswith('exact_')}
    costs = {stage: read(path)[name] for stage,path,name in (
        ('reference_4b',args.reference,'view_costs'), ('wide_8b',args.wide,'view_costs'),
        ('yuanbao',args.junior,'inference'), ('evidence_reader',args.grades,'by_domain_cost'))}
    fingerprints = {name:sha(getattr(args,name)) for name in ('reference','wide','junior','grades')}
    write(args.output,{'scope':'live final inference from the frozen shortlist inputs, no relevance judgments',
                       'queries':len(rows),'totals':totals,'rows':rows,'lock_sha256':sha(args.lock),
                       'score_sha256':fingerprints,'costs':costs,'paid_api_cost':0})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    stages = cli.add_subparsers(dest='stage',required=True)
    options = {'prepare': ('archive','shortlists','data-root','tokenizer','work','output'),
               'assemble': ('lock','work','reference','wide','junior'),
               'compare': ('lock','work','runs','reference','wide','junior','grades','output')}
    for stage, names in options.items():
        command = stages.add_parser(stage)
        for name in names:
            command.add_argument(f'--{name}',type=Path,required=True)
    args = cli.parse_args()
    if args.stage=='prepare' and args.output.exists():
        cli.error('Use a fresh lock path')
    {'prepare':prepare,'assemble':assemble,'compare':compare}[args.stage](args)


if __name__ == '__main__':
    main()
