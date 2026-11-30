"""Freeze and assess fixed-candidate query correction with matched controls."""

import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from fuse_scores import norm


SEEDS = (431, 432, 433)
OLD = ('pooled', 'positive_guard', 'kl_guard')
NEW = ('dense_ndcg_guard', 'fusion_ndcg_guard')
MODELS = (*OLD, *NEW)
RULES = ('standard', 'reference_variance', 'rrf60')


def read(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8') as stream:
        return json.load(stream)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def write(path, value):
    opener = gzip.open if str(path).endswith('.gz') else open
    options = {'compresslevel': 1} if str(path).endswith('.gz') else {}
    with opener(path, 'wt', encoding='utf-8', **options) as stream:
        json.dump(value, stream, separators=(',', ':'), allow_nan=False)


def rank_positions(values):
    order = np.argsort(-np.asarray(values), kind='stable')
    result = np.empty(len(order), dtype=np.float64)
    result[order] = np.arange(1, len(order)+1)
    return result


def rank(args):
    from threadpoolctl import threadpool_limits
    threadpool_limits(3)
    prior = args.prior
    original = read(prior/'merged-vectors/summary.json')
    baseline = read(prior/'fusion-baseline-ce.json.gz')
    union = read(prior/'fusion-union-inputs.private.json.gz')
    prior_ranks = read(prior/'fusion-ranks.json.gz')
    if (digest(union['rows']) != union['input_sha256'] or
            digest(baseline['rows']) != baseline['row_sha256'] or
            digest(prior_ranks['rows']) != prior_ranks['rank_sha256']):
        raise ValueError('The locked reference inputs or predictions changed')
    expected = {(r['dataset'], r['qid']):r for r in prior_ranks['rows']}
    ce = {(r['dataset'], r['qid']):r for r in baseline['rows']}
    query_index = {(r['dataset'], r['qid']):i for i,r in enumerate(original['queries'])
                   if r['dataset'] != 'reteco'}
    frozen = np.load(prior/'merged-vectors/vectors-frozen.npy')
    vectors = {}
    profiles = {}
    fits = []
    for seed in SEEDS:
        meta = read(args.experiment/f'seed{seed}/summary.json')
        if (meta['query_sha256'] != original['query_sha256'] or meta['queries'] != original['queries'] or
                meta['fit_sha256'] != original['fit_sha256'] or meta['seed'] != seed or
                not np.array_equal(frozen, np.load(args.experiment/f'seed{seed}/vectors-frozen.npy'))):
            raise ValueError('New training and archived controls have different query/fitting manifests')
        fits.extend(meta['fits'])
        for model in MODELS:
            name = f'{model}_s{seed}'
            if model in OLD:
                vectors[name] = np.load(prior/f'merged-vectors/vectors-{name}.npy')
                profiles[name] = original['query_profiles'][name]
            else:
                vectors[name] = np.load(args.experiment/f'seed{seed}/vectors-{model}_e8.npy')
                profiles[name] = meta['query_profiles'][model+'_e8']
            if vectors[name].shape != frozen.shape or not np.isfinite(vectors[name]).all():
                raise ValueError('Invalid query-vector bank')
    for seed in SEEDS:
        for fold in ('0','1','transfer'):
            group = [f for f in fits if f['seed']==seed and f['fold']==fold]
            if len(group) != 2:
                raise ValueError('Two matched objectives are required in every seed/fold')
            for field in ('initial_adapter_sha256','updates','epochs','input_tokens','padded_tokens','domains'):
                if group[0][field] != group[1][field]:
                    raise ValueError('New objective budgets differ: '+field)
    corpora = {}
    for dataset in ('musique','multihop_news'):
        folder = prior/dataset
        plan = read(folder/'transfer-plan.json')
        path = folder/'data/track1_tempo'/dataset/'documents.jsonl'
        if hashlib.file_digest(path.open('rb'), 'sha256').hexdigest() != plan['corpus_sha256']:
            raise ValueError('The fixed corpus changed')
        with path.open(encoding='utf-8') as stream:
            ids = [json.loads(line)['id'] for line in stream]
        if len(set(ids)) != len(ids):
            raise ValueError('Duplicate corpus document IDs')
        matrix = np.load(folder/'emb'/f'doc_emb_mxbai_{len(ids)}.npy', mmap_mode='r')
        corpora[dataset] = ({d:i for i,d in enumerate(ids)},matrix)
    rows, arithmetic = [], {'reference_comparisons':0,'max_absolute_dot_error':0.,'archived_top10_order_matches':0}
    compute = defaultdict(float)
    for source in union['rows']:
        key = source['dataset'],source['qid']
        original_ce = ce[key]
        docs = source['candidate_sets']['frozen']
        if docs != original_ce['docs']:
            raise ValueError('The frozen candidate population differs')
        book = {d:i for i,d in enumerate(source['docs'])}
        dense = {name:np.array([values[book[d]] for d in docs]) for name,values in source['dense_scores'].items()}
        logits = np.array([d['score'] for d in original_ce['documents']])
        cez = norm(logits,'z')
        qindex = query_index[key]
        lookup,matrix = corpora[key[0]]
        document_vectors = np.array(matrix[[lookup[d] for d in docs]],dtype=np.float64)
        for name in ('frozen', *[f'{m}_s{s}' for m in OLD for s in SEEDS]):
            query = frozen[qindex] if name=='frozen' else vectors[name][qindex]
            error = float(np.max(np.abs(document_vectors@query.astype(np.float64)-dense[name])))
            arithmetic['max_absolute_dot_error'] = max(arithmetic['max_absolute_dot_error'],error)
            arithmetic['reference_comparisons'] += 1
            if error > 2e-6:
                raise ValueError('Document/query vector space does not reproduce reference dot products')
        ranks = {'frozen': [docs[i] for i in sorted(range(100),key=lambda i:-(norm(dense['frozen'],'z')+cez)[i])],
                 'frozen_ce': [docs[i] for i in np.argsort(-logits)]}
        if ranks['frozen'][:10] != expected[key]['rankings']['frozen_fused'][:10]:
            raise ValueError('The frozen fusion order differs from the original locked result')
        for model in MODELS:
            for seed in SEEDS:
                name = f'{model}_s{seed}'
                start = perf_counter()
                score = dense[name] if model in OLD else document_vectors@vectors[name][qindex].astype(np.float64)
                standardized = norm(score,'z')+cez
                reference = (score-score.mean())/dense['frozen'].std()+cez
                rrf = 1/(60+rank_positions(score))+1/(60+rank_positions(logits))
                for rule,values in zip(RULES,(standardized,reference,rrf)):
                    ranks[name+'__'+rule] = [docs[i] for i in sorted(range(100),key=lambda i:-values[i])]
                compute[name] += perf_counter()-start
                if model in OLD:
                    if ranks[name+'__standard'][:10] != expected[key]['rankings'][name+'_score_only'][:10]:
                        raise ValueError('An archived equal-z control does not reproduce its exact original top10')
                    arithmetic['archived_top10_order_matches'] += 1
        rows.append({k:source[k] for k in ('dataset','domain','qid')} |
                    {'candidate_ids':docs,'rankings':ranks,
                     'ce_cost':{'documents':100,'model_inputs':sum(d['model_inputs'] for d in original_ce['documents']),
                                'input_tokens':sum(d['input_tokens'] for d in original_ce['documents']),
                                'forward_batches':(sum(d['model_inputs'] for d in original_ce['documents'])+31)//32}})
    output = {'rows':rows,'rank_sha256':digest(rows),'query_sha256':original['query_sha256'],
              'fit_sha256':original['fit_sha256'],'role':'already assessed block; development only',
              'protocol_commit':'d64a182d2a072a92aa0635d63be6320a32a2561a',
              'training':fits,'query_profiles':profiles,'ce_targets':read(args.experiment/'targets/fusion-targets.json'),
              'reference_ce_cost':baseline['new_cost'],'arithmetic_audit':arithmetic,
              'cpu_scoring_seconds':dict(compute),'models':MODELS,'seeds':SEEDS,'rules':RULES,
              'model_inputs':{'frozen_query':1,'adapted_correction_query':2,'ce_documents':100,'generated_tokens':0}}
    write(args.output,output)
    print('Frozen fixed-candidate correction ranks',len(rows),output['rank_sha256'],flush=True)


def grade(args):
    from check_head_release import label_bank
    from ir_metrics import ndcg_at_k
    from query_seed_statistics import joint_effect
    bank = read(args.ranks)
    if digest(bank['rows']) != bank['rank_sha256']:
        raise ValueError('The correction prediction matrix changed')
    keys = ['frozen', 'frozen_ce', *[m+'__'+r for m in MODELS for r in RULES]]
    comparisons = [(m+'__'+r,'frozen') for m in MODELS for r in RULES]
    primary = 'fusion_ndcg_guard__standard'
    comparisons += [(primary, c) for c in ['dense_ndcg_guard__standard','kl_guard__standard',
                    'kl_guard__reference_variance','kl_guard__rrf60','positive_guard__standard','pooled__standard']]
    panels = {}
    for dataset in ('musique','multihop_news'):
        rows = [r for r in bank['rows'] if r['dataset']==dataset]
        gold = label_bank(rows,None,args.external,dataset)
        scores = defaultdict(lambda:defaultdict(list))
        effects = defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
        recall = defaultdict(list)
        for row in rows:
            domain,qid = row['domain'],row['qid']
            labels = gold[domain,qid]
            values = {k:np.array([ndcg_at_k(row['rankings'][k if k.startswith('frozen') else
                                            k.replace('__',f'_s{seed}__',1)],labels,10)
                                 for seed in SEEDS]) for k in keys}
            for key,v in values.items():scores[key][domain].append(v)
            for a,b in comparisons:effects[a+'_vs_'+b][domain][qid].append(values[a]-values[b])
            recall[domain].append(len(set(row['candidate_ids']) & labels)/len(labels) if labels else 0.)
        panel_scores = {}
        for key,groups in scores.items():
            vector = np.mean([np.mean(v,axis=0) for v in groups.values()],axis=0)
            panel_scores[key] = {'mean':float(vector.mean()),'per_seed':vector.tolist(),
                                 'seed_sd':float(vector.std(ddof=1))}
        panels[dataset] = {'queries':len(rows),'scores':panel_scores,
                           'recall100_all_arms':float(np.mean([np.mean(v) for v in recall.values()])),
                           'effects':{k:joint_effect(v) for k,v in effects.items()}}
    musique,news = panels['musique'],panels['multihop_news']
    references = ['frozen','dense_ndcg_guard__standard','kl_guard__standard','kl_guard__reference_variance','kl_guard__rrf60']
    checks = {primary+'_vs_'+r+'_mean_at_least_0.002':
              musique['effects'][primary+'_vs_'+r]['point']>=.002 for r in references}
    checks.update({primary+'_vs_'+r+'_every_seed_positive':
                   all(v>0 for v in musique['effects'][primary+'_vs_'+r]['per_seed'])
                   for r in ('frozen','kl_guard__standard')})
    checks['news_mean_no_worse_than_minus_0.005'] = news['effects'][primary+'_vs_frozen']['point']>=-.005
    output = {k:v for k,v in bank.items() if k!='rows'} | {'panels':panels,
               'confirmation_gate':{'passed':all(checks.values()),'checks':checks,
                                    'decision':'advance to reserved fresh block' if all(checks.values()) else
                                    'end comparison; no new confirmation labels or official-dev evaluation'}}
    write(args.output,output)
    print(json.dumps({'primary':{d:p['scores'][primary] for d,p in panels.items()},
                      'confirmation_gate':output['confirmation_gate']},indent=2),flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(dest='command',required=True)
    freeze = subs.add_parser('rank')
    freeze.add_argument('--experiment',type=Path,required=True)
    freeze.add_argument('--prior',type=Path,required=True)
    assess = subs.add_parser('grade')
    assess.add_argument('--ranks',type=Path,required=True)
    assess.add_argument('--external',type=Path,required=True)
    for parser in (freeze,assess):parser.add_argument('--output',type=Path,required=True)
    args = cli.parse_args()
    if args.output.exists():cli.error('Use a fresh output')
    (rank if args.command=='rank' else grade)(args)


if __name__=='__main__':
    main()
