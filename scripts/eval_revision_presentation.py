"""Compare choice and focal support scoring with matched prompt counts."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np

from eval_evidence_preview_routing import digest, read, write
from eval_revision_evidence import open_checkpoint, prompts, tags


ARMS = ('paired','focal_context','isolated')


def focused(claim, docs, show_alternative):
    inputs, orders = [], []
    labels = ('The focal source supports the exact claim.', 'The focal source does not support the exact claim.')
    for i, text in enumerate(docs):
        base = f'Claim\n{claim}\n\nFocal evidence\n{text}\n\n'
        if show_alternative:
            base += f'Other evidence, for context\n{docs[1-i]}\n\n'
        base += ('Does the focal evidence explicitly support the exact claim under the stated conditions, including time? '
                 'Facts from other evidence are not credited to the focal evidence. Choose only the option number.\n')
        for order in ([0,1],[1,0]):
            inputs.append(base+'\n'.join(f'{j}. {labels[k]}' for j,k in enumerate(order)))
            orders.append(order)
    return inputs, orders


def score(args):
    data = read(args.prepared)
    if digest(data['rows'])!=data['input_sha256'] or len(data['rows'])!=80:
        raise ValueError('The registered 80-case input packet differs')
    infer, device, loaded = open_checkpoint(args.model)
    result = []
    for r in data['rows']:
        docs = r['docs']
        stages = {}
        for arm in ARMS:
            values = []
            for claim in r['claims']:
                score = infer(lambda:prompts(claim,docs) if arm=='paired' else focused(claim,docs,arm=='focal_context'))
                if arm!='paired':
                    a,b = score['margins'][:2], score['margins'][2:]
                    score = {'margins':[v-w for v in a for w in b], 'mean':mean(a)-mean(b),
                             'source_support_margins':[a,b], 'work':score['work']}
                values.append(score)
            stages[arm] = values
        date_tie = all(sum(v for k,v in tags(q).items() if k in tags(docs[0]))==
                       sum(v for k,v in tags(q).items() if k in tags(docs[1])) for q in r['claims'])
        result.append({k:r[k] for k in ('case_id','page')} | {'inference':stages,'both_calendar_ties':date_tie,
                       'source_sha256':[digest(d) for d in docs],'claim_sha256':[digest(q) for q in r['claims']]})
        if len(result)%16==0:
            print('Source-presentation cases scored',len(result),'/',len(data['rows']),flush=True)
    return {'input_sha256':data['input_sha256'],'predictions_sha256':digest(result), 'rows':result,
            'model':args.model.name,'hardware':device,'load_seconds':loaded}


def summary(rows):
    n = len(rows)
    if not n:
        return {'n':0}
    measures, per, stable = {}, {}, {}
    for arm in ARMS:
        all_margins = np.asarray([[[(1-2*i)*m for m in r['inference'][arm][j]['margins']]
                                  for j,i in enumerate(r['correct'])] for r in rows])
        vals = all_margins.mean(axis=2)
        passed = vals>1.e-12
        per[arm] = passed.all(axis=1).astype(int)
        stable[arm] = (all_margins>1.e-12).all(axis=2).mean(axis=1)
        measures[arm] = {'both':float(per[arm].mean()),'both_count':int(per[arm].sum()),
                         'accuracy':float((passed+.5*(np.abs(vals)<=1.e-12)).mean()),
                         'order_stable_correct':float((all_margins>1.e-12).all(axis=2).mean()),
                         'forced_assignment':float((vals.sum(axis=1)>1.e-12).mean()),
                         'agreement_on_nonzero_choice':float(((all_margins>0).all(axis=2)|(all_margins<0).all(axis=2)).mean())}
        if arm != 'paired':
            measures[arm]['correct_with_shared_label_mapping'] = float((all_margins[:,:,[0,3]]>1.e-12).all(axis=2).mean())
    sample = np.random.default_rng(20261130).integers(n,size=(5000,n))
    effects = {}
    for arm in ARMS[:2]:
        d = per['isolated']-per[arm]
        effects[arm] = {'point':float(d.mean()),'ci95':np.quantile(d[sample].mean(axis=1),[.025,.975]).tolist()}
    d = stable['isolated']-stable['paired']
    stable_effect = {'point':float(d.mean()),'ci95':np.quantile(d[sample].mean(axis=1),[.025,.975]).tolist()}
    return {'n':n,'measures':measures,'isolated_minus':effects,'stability_isolated_minus_paired':stable_effect}


def evaluate(args):
    s,t = read(args.scores),read(args.truth)
    if (digest(s['rows'])!=s['predictions_sha256'] or digest(t['rows'])!=t['labels_sha256'] or
            s['input_sha256']!=t['input_sha256']):
        raise ValueError('The presentation statements or grades changed')
    bank = {x['case_id']:x for x in t['rows']}
    if len(s['rows'])!=80 or bank.keys()!={r['case_id'] for r in s['rows']}:
        raise ValueError('Expected the exact registered 80 cases')
    rows = [r | bank[r['case_id']] for r in s['rows']]
    whole = summary(rows)
    subgroups = {'same_dates':summary([r for r in rows if r['same_dates']]),
                 'both_calendar_ties':summary([r for r in rows if r['both_calendar_ties']])}
    effects = whole['isolated_minus']
    passed = effects['paired']['point']>=.05 and all(v['ci95'][0]>0 for v in effects.values())
    work = {}
    for arm in ARMS:
        ts = [x['work'] for r in rows for x in r['inference'][arm]]
        avg = {k:mean(x[k] for x in ts) for k in ('inputs','forwards','tokens','seconds')}
        work[arm] = avg | {'peak_mib':max(x['peak_mib'] for x in ts),
                           'queries_per_second':1/avg['seconds'],'gpu_hours_1000':avg['seconds']/3.6}
    print('Fresh presentation comparison',whole,'gate',passed,flush=True)
    return s | {'rows':rows,'summary':whole,'subgroups':subgroups,'cost_per_claim':work,
                'passes':passed,'labels_sha256':t['labels_sha256']}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    stages = p.add_subparsers(dest='stage',required=True)
    a,b = (stages.add_parser(k) for k in ('score','evaluate'))
    for s,names in ((a,('prepared','model')),(b,('scores','truth'))):
        for k in (*names,'output'):
            s.add_argument('--'+k,type=Path,required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error('Use a fresh output path')
    write(args.output,(score if args.stage=='score' else evaluate)(args))


if __name__=='__main__':
    main()
