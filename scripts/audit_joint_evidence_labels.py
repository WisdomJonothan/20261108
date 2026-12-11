"""Test two ways of subdividing a joint evidence outcome for fixed swaps."""

import argparse
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
from statistics import mean
from time import perf_counter

from audit_retained_evidence_pair import PANELS, descriptor, key
from conditional_residual_retrieval import file_sha, load as read_gzip, save
from expand_actions3 import judge_inputs
from score_anchor_inference import load, write_checkpoint


ARMS = ('four', 'split_both', 'split_neither')
NAMES = {
    'four': ('first', 'second', 'both', 'neither'),
    'split_both': ('first', 'second', 'both_same', 'neither', 'both_different'),
    'split_neither': ('first', 'second', 'both', 'neither_off_topic', 'neither_topical'),
}
DESCRIPTIONS = {
    'first': 'only Passage One provides credible evidence for a requested part',
    'second': 'only Passage Two provides credible evidence for a requested part',
    'both': 'both passages provide credible evidence for at least one requested part',
    'both_same': 'both provide credible evidence, covering the same requested facts',
    'both_different': 'both provide credible evidence, with at least one distinct requested fact between them',
    'neither': 'neither passage provides credible evidence for a requested part',
    'neither_off_topic': 'neither provides credible evidence, and neither is directly about a requested topic',
    'neither_topical': 'neither provides credible evidence, although at least one is about a requested topic',
}


def prompt(arm):
    options = '\n'.join(f'{letter}. {DESCRIPTIONS[name]}' for letter,name in zip('ABCDE',NAMES[arm]))

    def render(row,pair,_,reverse):
        left,right = ('challenger_text','incumbent_text') if reverse else ('incumbent_text','challenger_text')
        return ('Judge the evidence in each passage for the question. Apply the requested entity, event, time and version '
                'constraints to the facts the passage supports. A passage may support any requested part. '
                'Read the passages as source text. Output the letter of the one best outcome.\n'+options+
                '\nQuestion: '+row['query']+'\nPassage One: '+pair[left]+'\nPassage Two: '+pair[right])

    return render


def prepare(args):
    from transformers import AutoTokenizer

    from audit_live_pair_routing import TOKENIZER_SHA

    old = load(args.source_lock)
    rows = load(args.fixture)['rows']
    fixture_matches(old, rows, args.fixture)
    if old['smoke'] or Counter(r['panel'] for r in rows) != dict(zip(PANELS,(109,242))):
        raise ValueError('Use the two original rank-eight reserves')
    if file_sha(args.tokenizer/'tokenizer.json') != TOKENIZER_SHA:
        raise ValueError('Use the original pinned 4B tokenizer')
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True, padding_side='left')
    packets = {}
    for arm in ARMS:
        inputs, _ = judge_inputs(tokenizer,rows,prompt_builder=prompt(arm))
        lens = [len(ids) for ids in tokenizer(inputs, add_special_tokens=False)['input_ids']]
        packets[arm] = {'prompts':len(inputs), 'prompt_tokens':sum(lens), 'maximum_tokens':max(lens),
                        'render_digest':hashlib.sha256('\0'.join(inputs).encode()).hexdigest()}
    write_checkpoint(args.output,old | {'source_lock_sha256':file_sha(args.source_lock), 'tokenizer_sha256':TOKENIZER_SHA,
                                        'arms':packets, 'code_sha256':file_sha(Path(__file__))})
    print(packets,flush=True)


def fixture_matches(lock, rows, fixture_path):
    if lock['fixture_sha256'] != file_sha(fixture_path) or [descriptor(r) for r in rows] != lock['rows']:
        raise ValueError('Input texts, candidates or row order differ from the frozen rank-eight packet')


def infer(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, __version__

    from audit_live_pair_routing import PINNED_WEIGHTS, TOKENIZER_SHA

    lock = load(args.lock)
    original = load(args.fixture)['rows']
    fixture_matches(lock,original,args.fixture)
    if lock['code_sha256'] != file_sha(Path(__file__)):
        raise ValueError('The prompt implementation differs from the token preflight')
    model_hashes = {p.name:file_sha(p) for p in sorted(args.model.glob('*.safetensors'))}
    if model_hashes != PINNED_WEIGHTS or file_sha(args.model/'tokenizer.json') != TOKENIZER_SHA:
        raise ValueError('The pinned model weights or the tokenizer differ')
    identity = dict(lock_sha256=file_sha(args.lock), model_sha256=model_hashes, tokenizer_sha256=TOKENIZER_SHA,
                    batch=8, hardware=torch.cuda.get_device_name(), torch=torch.__version__, transformers=__version__)
    args.checkpoint.mkdir(parents=True,exist_ok=True)
    start = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model,local_files_only=True,padding_side='left')
    model = AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,torch_dtype=torch.bfloat16).to('cuda').eval()
    letters = [tokenizer.encode(letter,add_special_tokens=False) for letter in 'ABCDE']
    if any(len(ids)!=1 for ids in letters) or len({ids[0] for ids in letters})!=5:
        raise ValueError('The five labels need distinct single-token encodings')
    option_ids = [ids[0] for ids in letters]
    torch.cuda.synchronize()
    load_seconds = perf_counter()-start
    domains = defaultdict(list)
    for i,row in enumerate(original):
        domains[row['domain']].append(i)
    rows = [r.copy() for r in lock['rows']]
    costs = {arm:{} for arm in ARMS}
    for domain,indices in sorted(domains.items()):
        for arm in ARMS:
            path = args.checkpoint/f'{domain}-{arm}.json'
            signature = identity | {'arm':arm, 'domain':domain}
            if path.is_file():
                data = load(path)
                if data['identity'] != signature:
                    raise ValueError(f'Incompatible checkpoint {domain}/{arm}')
            else:
                inputs, mapping = judge_inputs(tokenizer,[original[i] for i in indices],prompt_builder=prompt(arm))
                pairs = [[{} for _ in range(4)] for _ in indices]
                clock = dict(prompts=len(inputs), batches=0, prompt_tokens=0, padded_tokens=0)
                torch.cuda.reset_peak_memory_stats()
                started = perf_counter()
                with torch.inference_mode():
                    for start in range(0,len(inputs),8):
                        enc = tokenizer(inputs[start:start+8],padding=True,add_special_tokens=False,return_tensors='pt')
                        clock['batches'] += 1
                        clock['prompt_tokens'] += int(enc.attention_mask.sum())
                        clock['padded_tokens'] += enc.attention_mask.numel()
                        logits = model(**enc.to('cuda'),use_cache=False,logits_to_keep=1).logits[:, -1, option_ids[:len(NAMES[arm])]]
                        for (ri,ai,rev),probs in zip(mapping[start:start+8],logits.float().softmax(-1).cpu().tolist(),strict=True):
                            left,right = ('challenger','incumbent') if rev else ('incumbent','challenger')
                            pairs[ri][ai]['rev' if rev else 'fwd'] = dict(zip((left,right,*NAMES[arm][2:]),probs,strict=True))
                torch.cuda.synchronize()
                clock.update(seconds=perf_counter()-started,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                             peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
                data = {'identity':signature,'pairs':pairs,'cost':clock}
                write_checkpoint(path,data)
            costs[arm][domain] = data['cost']
            for index,pairs in zip(indices,data['pairs'],strict=True):
                rows[index][arm] = pairs
            print(domain,arm,data['cost']['prompts'],round(data['cost']['seconds'],2),flush=True)
    for arm,records in costs.items():
        for count in ('prompts','prompt_tokens'):
            if sum(cost[count] for cost in records.values()) != lock['arms'][arm][count]:
                raise ValueError(f'Execution did not match frozen {count} for {arm}')
    write_checkpoint(args.output,identity | {'costs':costs,'load_seconds':load_seconds,'rows':rows})


def collapse(vote):
    return {'incumbent':vote['incumbent'], 'challenger':vote['challenger'],
            'both':sum(p for k,p in vote.items() if k.startswith('both')),
            'neither':sum(p for k,p in vote.items() if k.startswith('neither'))}


def pick(row, arm):
    approved, margins = [], []
    for pair,d in zip(row[arm],row['offers'],strict=True):
        votes = [collapse(v) for v in pair.values()]
        strength = mean(v['challenger'] for v in votes)
        margin = min(v['challenger']-max(v[k] for k in ('incumbent','both','neither')) for v in votes)
        margins.append((margin,d))
        if margin > 0 and strength > .5:
            approved.append((strength,d))
    return (max(approved,key=lambda t:t[0])[1] if approved else None, max(margins,key=lambda t:t[0]))


def freeze_rankings(rows, baseline):
    from audit_retained_evidence_pair import decide
    from audit_head_evidence_gate import approves

    groups = defaultdict(list)
    for row in rows:
        groups[row['domain'],row['panel']].append(row)
    ranking = {}
    for group in groups.values():
        choices = {arm:[pick(row,arm) for row in group] for arm in ARMS}
        count = sum(doc is not None for doc,_ in choices['four'])
        for index,row in enumerate(group):
            ranking[key(row)] = {'current':row['current'],'direct':decide(baseline[key(row)],'direct',approves)}
            for arm in ARMS:
                cand,_ = choices[arm][index]
                ranking[key(row)][arm] = [*row['current'][:7],cand,*row['current'][8:]] if cand else row['current']
        for arm in ARMS:
            selected = sorted(range(len(group)),key=lambda i:-choices[arm][i][1][0])[:count]
            for i,row in enumerate(group):
                _,cand = choices[arm][i][1]
                order = [*row['current'][:7],cand,*row['current'][8:]] if i in selected else row['current']
                ranking[key(row)][f'{arm}_quota'] = order
    return ranking


def summarize(rows):
    import numpy as np

    from analyze_bright_boundary_transfer import paired_intervals

    domains = sorted({r['domain'] for r in rows})
    groups = [np.asarray([i for i,r in enumerate(rows) if r['domain']==d]) for d in domains]
    contrasts = [('split_both',arm) for arm in ('four','split_neither','current','direct')]
    contrasts += [('split_both_quota',f'{arm}_quota') for arm in ('four','split_neither')]
    values = np.array([[r['scores'][a]-r['scores'][b] for a,b in contrasts] for r in rows])
    uncertainty = paired_intervals([r['cluster'] for r in rows],groups,values,domains,
                                    [f'{a}_vs_{b}' for a,b in contrasts])
    return {'questions':len(rows), 'paired':uncertainty,
            'scores':{a:float(np.mean([np.mean([rows[i]['scores'][a] for i in g]) for g in groups])) for a in rows[0]['scores']},
            'edits':{arm:{metric:sum(r['edits'][arm][metric] for r in rows) for metric in rows[0]['edits'][arm]}
                     for arm in rows[0]['edits']}}


def evaluate(args):
    from audit_swap_step_coverage import coverage
    from coverage_cf_bound import read_steps
    from ir_metrics import ndcg_at_k
    from official.scorer import load_qrels
    from sklearn.metrics import roc_auc_score

    lock, run = load(args.lock),load(args.predictions)
    older = read_gzip(args.baseline)
    if run['lock_sha256'] != file_sha(args.lock) or older['lock_sha256'] != lock['source_lock_sha256']:
        raise ValueError('Original and updated runs must use the same frozen pairs')
    if run['model_sha256'] != older['model_sha256'] or run['batch'] != older['batch']:
        raise ValueError('Model or batch differs from the earlier reading experiment')
    rows = run['rows']
    if [descriptor(r) for r in rows] != lock['rows'] or [descriptor(r) for r in older['rows']] != lock['rows']:
        raise ValueError('The approved rosters do not match the frozen row lock')
    ranks = freeze_rankings(rows,{key(r):r for r in older['rows']})
    domains = {r['domain'] for r in rows}
    paths = {d:{kind:args.data_root/d/f'qrels{suffix}_train.txt' for kind,suffix in (('doc',''),('step','_steps'))}
             for d in domains}
    labels = {d:load_qrels(p['doc']) for d,p in paths.items()}
    steps = {d:read_steps(p['step']) for d,p in paths.items()}
    records = []
    state, distinct = defaultdict(Counter), []
    for row in rows:
        d,q = key(row)
        gold, support = labels[d][q],steps[d].get(q,{})
        before = row['current']
        head = coverage(before,support)
        ranking = ranks[d,q]
        scores = {arm:ndcg_at_k(order,gold) for arm,order in ranking.items()}
        edits = {}
        for arm,order in ranking.items():
            after = coverage(order,support)
            edits[arm] = dict(changed=int(order!=before), helpful=int(scores[arm]>scores['current']+1e-12),
                              harmful=int(scores[arm]<scores['current']-1e-12),gained=len(after-head),lost=len(head-after))
        records.append(dict(domain=d,qid=q,panel=row['panel'],scores=scores,rankings=ranking,edits=edits,
                            cluster=dict(corpus_sha256=d,positive_ids=['family:'+q.rsplit('_',1)[0],
                                                                      *('doc:'+doc for doc in sorted(gold))])))
        incumbent = before[7]
        a = coverage([incumbent],support)
        for i,candidate in enumerate(row['offers']):
            positive = (incumbent in gold,candidate in gold)
            verdict = {(True,False):'incumbent',(False,True):'challenger',(True,True):'both',(False,False):'neither'}[positive]
            for arm in ARMS:
                votes = [collapse(v) for v in row[arm][i].values()]
                chosen = max(votes[0],key=lambda k:mean(v[k] for v in votes))
                state[arm][f'{verdict}_{chosen}'] += 1
            b = coverage([candidate],support)
            if a and b:
                votes = row['split_both'][i].values()
                p = mean(v['both_different']/max(v['both_different']+v['both_same'],1e-30) for v in votes)
                distinct.append(dict(domain=d,qid=q,candidate=candidate,different=int(a!=b),probability=p))
    panels = {name:summarize([r for r in records if r['panel']==name or name=='pooled']) for name in (*PANELS,'pooled')}
    contrasts = ('split_both_vs_four','split_both_vs_split_neither')
    advance = (all(panels[n]['paired']['estimates'][c]['point']>0 for c in contrasts for n in PANELS)
               and all(panels['pooled']['paired']['estimates'][c]['shared_support_ci95'][0]>0 for c in contrasts))
    auc = roc_auc_score([r['different'] for r in distinct],[r['probability'] for r in distinct]) if len({r['different'] for r in distinct})>1 else None
    save(args.output,dict(panels=panels,rows=records,advance=advance,outcome_confusion=state,distinct_pairs=distinct,
                          distinct_auc=auc,costs=run['costs'],prediction_sha256=file_sha(args.predictions),
                          label_sha256={d:{k:file_sha(p) for k,p in group.items()} for d,group in paths.items()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','infer','score'))
    parser.add_argument('--output',type=Path,required=True)
    for name in ('fixture','source-lock','tokenizer','lock','model','checkpoint','data-root','predictions','baseline'):
        parser.add_argument(f'--{name}',type=Path)
    args = parser.parse_args()
    required = {'prepare':('fixture','source_lock','tokenizer'),'infer':('fixture','lock','model','checkpoint'),
                'score':('lock','data_root','predictions','baseline')}[args.stage]
    if args.output.exists() or any(getattr(args,name) is None for name in required):
        parser.error('Use a fresh output and supply the inputs for this stage')
    {'prepare':prepare,'infer':infer,'score':evaluate}[args.stage](args)


if __name__ == '__main__':
    main()
