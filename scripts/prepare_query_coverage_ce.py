"""Split fixed fresh CE inputs and merge independent canonical scorer shards."""

import argparse
from pathlib import Path

from replay_query_fusion_objectives import read, write, digest


def split(args):
    args.output.mkdir(parents=True,exist_ok=False);packet=read(args.inputs)
    if digest(packet['rows'])!=packet['input_sha256']:raise ValueError('Fresh CE inputs changed')
    for shard in range(2):
        rows=packet['rows'][shard::2]
        write(args.output/f'ce-shard-{shard}.private.json.gz',
              {'rows':rows,'input_sha256':digest(rows),'query_sha256':packet['query_sha256']})
    for arm,label in [('frozen','frozen-timing'),('large_e8_s431','primary-timing')]:
        rows=[]
        for source in packet['rows']:
            docs=source['candidate_sets'][arm]
            if len(docs)!=len(set(docs)) or len(docs)!=100:raise ValueError('Timing arm needs exactly 100 documents')
            rows.append({k:source[k] for k in ('dataset','domain','qid','query')}|{'docs':docs})
        write(args.output/f'{label}.private.json.gz',
              {'rows':rows,'input_sha256':digest(rows),'query_sha256':packet['query_sha256']})
    print('Prepared two shared CE shards and two predetermined timing arms',flush=True)


def merge(args):
    packet=read(args.inputs);shards=[read(p) for p in args.scores]
    if digest(packet['rows'])!=packet['input_sha256']:raise ValueError('Fresh full input changed')
    first=shards[0];lookup={}
    for shard in shards:
        if (shard['query_sha256']!=packet['query_sha256'] or
                shard['model_sha256']!=first['model_sha256'] or shard['recipe']!=first['recipe'] or
                digest(shard['rows'])!=shard['row_sha256'] or shard['inherited_cache'] is not None):
            raise ValueError('Fresh scorer shards changed model, recipe, content or inherited another query cache')
        for row in shard['rows']:
            key=row['dataset'],row['domain'],row['qid']
            if key in lookup:raise ValueError('Repeated query in fresh CE shards')
            lookup[key]=row
    rows=[]
    for original in packet['rows']:
        row=lookup.pop((original['dataset'],original['domain'],original['qid']))
        if row['docs']!=original['docs'] or row['query_sha256']!=digest(original['query']):
            raise ValueError('Fresh CE documents/query text differ')
        rows.append(row)
    if lookup:raise ValueError('Unexpected fresh CE query')
    cost={name:sum(shard['new_cost'][name] for shard in shards) for name in
          ('model_inputs','forward_batches','input_tokens','padded_tokens','generated_tokens',
           'scoring_seconds','loading_seconds','preparation_seconds','total_seconds')}
    cost.update({name:max(shard['new_cost'][name] for shard in shards) for name in ('peak_allocated_mib','peak_reserved_mib')})
    cost['gpu']=first['new_cost']['gpu'];cost['workers']=len(shards)
    write(args.output,{'rows':rows,'row_sha256':digest(rows),'query_sha256':packet['query_sha256'],
                       'input_sha256':packet['input_sha256'],'model_sha256':first['model_sha256'],'recipe':first['recipe'],
                       'new_cost':cost,'inherited_cache':None,'shard_profiles':[s['new_cost'] for s in shards]})
    print('Merged fresh canonical CE scores',len(rows),digest(rows),flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__);commands=cli.add_subparsers(dest='command',required=True)
    a=commands.add_parser('split');b=commands.add_parser('merge');b.add_argument('--scores',type=Path,nargs=2,required=True)
    for p in (a,b):p.add_argument('--inputs',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=cli.parse_args()
    if args.output.exists():cli.error('Use a fresh output')
    (split if args.command=='split' else merge)(args)


if __name__=='__main__':main()
