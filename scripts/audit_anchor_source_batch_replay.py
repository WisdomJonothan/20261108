"""Restore dense ranks and inspect which shared-reference prompts match the archive."""

import argparse
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import fuse_scores
from conditional_residual_retrieval import load as read_gzip
from lib_reteco import read_trec_run, write_trec_run
from score_anchor_inference import file_sha, load, prepare, prompt_source_sha, rank, write_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('upstream','dense-shape','archive-runs','work'):
        parser.add_argument(f'--{name}',type=Path,required=True)
    parser.add_argument('--fixtures',type=Path,nargs='+',required=True)
    parser.add_argument('--anchor-live',type=Path,help='compare aligned upstream output with the verified raw 8B replay')
    args = parser.parse_args()
    previous = load(args.upstream)
    matched = load(args.dense_shape)['streams']['mxbai']
    if matched.keys() != previous['domains'].keys():
        raise ValueError('Both audits must include the same full domain set')
    args.work.mkdir(parents=True)
    output = {}
    inputs = {'shape_sha256':file_sha(args.dense_shape),'upstream_sha256':file_sha(args.upstream)}
    live = {}
    if args.anchor_live:
        live = {(r['domain'],r['qid']):r for r in read_gzip(args.anchor_live)['rows']}
        inputs['anchor_live_sha256'] = file_sha(args.anchor_live)
    for domain,old in previous['domains'].items():
        replay = matched[domain]
        archived_id,new_id = old['archived_topic_id'],old['new_topic_id']
        if archived_id != replay['qid'] or min(replay['variants']['same_shape'][k] for k in ('positions','scores')) != 1000:
            raise ValueError(f'The aligned dense batch must reproduce all ranks and scores for {domain}')
        archive = args.archive_runs/f'dense_mxbai_{domain}_dev.trec'
        if file_sha(archive) != replay['archive_sha256']:
            raise ValueError(f'Dense archive changed for {domain}')
        original = read_trec_run(archive)[archived_id]
        expected_title = old['comparisons']['title_ce']['new_sha256']
        fixture = next((path for path in args.fixtures if (path/domain/'title_ce.trec').is_file()
                        and file_sha(path/domain/'title_ce.trec') == expected_title),None)
        if fixture is None:
            raise FileNotFoundError(f'No recent title run matches the archived audit for {domain}')
        directory = fixture/domain
        target = args.work/domain
        target.mkdir()
        dense, fused = target/'dense.trec', target/'fusion.trec'
        write_trec_run(dense,{new_id:[(doc,score) for _,score,doc in original]},tag='mxbai')
        cli = ['fuse_scores.py','--run-a',str(dense),'--run-b',str(directory/'title_ce.trec'),
               '--norm','z','--wa','1','--wb','1','--out',str(fused),'--json',str(target/'fuse.json')]
        started = perf_counter()
        with patch.object(sys,'argv',cli):
            fuse_scores.main()
        prepared,_ = prepare(SimpleNamespace(domains=[domain],data_root=fixture,topics_pattern=str(directory/'examples_test.jsonl'),
                                              dense_pattern=str(dense),base_pattern=str(fused)))
        row, = prepared
        digest = prompt_source_sha(row)
        output[domain] = {'archived_id':archived_id,'new_id':new_id,'new_prompt_digest':digest,
                          'same_anchor':row['anchor']==old['anchor'],
                          'matches_archived_prompt_order':digest==old['archive_anchor_prompt_sha256'],
                          'singleton_matches_archived_prompt_order':old['new_anchor_prompt_sha256']==old['archive_anchor_prompt_sha256'],
                          'cpu_seconds':perf_counter()-started,'new_run_sha256':file_sha(fused)}
        if args.anchor_live:
            if not output[domain]['matches_archived_prompt_order']:
                raise ValueError(f'Follow-up scores require identical prompt sources for {domain}')
            anchor = live[domain,archived_id]
            fresh_order = rank(row,anchor['scores'])
            output[domain]['live_anchor_orders_match'] = {n:fresh_order[:n]==anchor['ranks'][:n] for n in (10,30,60,100)}
        print(domain,output[domain]['matches_archived_prompt_order'],flush=True)
        write_checkpoint(args.work/'summary.json',{'qrels_read':False,'domains':output,**inputs})


if __name__ == '__main__':
    main()
