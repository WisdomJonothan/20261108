"""Verify the exact 100-document inference pass against the locked diagnostic run."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from check_head_release import label_bank
from confirm_reference_scale import load, write
from ir_metrics import ndcg_at_k
from lib_reteco import load_corpus
from replay_reference_sample import ranking
from score_query_fusion_ce import digest


def verify(root, study, output):
    base = root / 'experiments/query-data-coverage-20261130/confirmation/musique'
    ids, _ = load_corpus(base / 'data/track1_tempo/musique')
    id_to_index = {doc: i for i, doc in enumerate(ids)}
    docs = np.load(base / 'emb/doc_emb_mxbai_21100.npy', mmap_mode='r')
    dense = np.load(study / 'encoder/vectors-adapted.npy') @ docs.T
    frozen = np.load(study / 'encoder/vectors-frozen.npy') @ docs.T
    locked = load(study / 'predictions.json')
    packet = load(study / 'timing.private.json.gz')
    timed = load(study / 'timing-ce.json.gz')
    assert digest(packet['rows']) == timed['input_sha256'] == packet['input_sha256']
    assert digest(locked['predictions']) == locked['prediction_sha256']
    assert len(packet['rows']) == len(locked['predictions']) == len(timed['rows']) == len(dense)
    gold = label_bank(packet['rows'], None, root / 'data/external_evidence_20261129', 'musique')
    rows = []
    changes = Counter()
    for i, (query, cached, pred) in enumerate(zip(packet['rows'], timed['rows'], locked['predictions'])):
        assert query['qid'] == cached['qid'] == pred['qid']
        pool = query['docs']
        assert len(set(pool)) == 100 and pool == cached['docs'] and cached['new_documents'] == 100
        ref = np.argsort(-frozen[i], kind='stable')[:100]
        ref_ids = {ids[j] for j in ref}
        in_ref = [doc for doc in pool[:90] if doc in ref_ids]
        sample = pool[90:]
        assert set(sample).issubset(ref_ids)
        ce = {doc: entry['score'] for doc, entry in zip(pool, cached['documents'])}
        d = {doc: float(dense[i, id_to_index[doc]]) for doc in pool}
        observed = np.array([ce[doc] for doc in in_ref + sample])
        weights = [1.] * len(in_ref) + [(100-len(in_ref))/len(sample)] * len(sample)
        center = np.average(observed, weights=weights)
        scale = np.sqrt(np.average((observed-center)**2, weights=weights))
        top = ranking(pool, d, ce, np.std(dense[i, ref].astype(float)), scale)[:10]
        expected = pred['rankings']['sampled_reference']
        labels = gold[pred['domain'], pred['qid']]
        score = ndcg_at_k(top, labels, 10)
        locked_score = ndcg_at_k(expected, labels, 10)
        for control in ('ordinary', 'joint'):
            gain = locked_score - ndcg_at_k(pred['rankings'][control], labels, 10)
            sign = 'win' if gain > 1e-12 else 'loss' if gain < -1e-12 else 'tie'
            changes[control + '_' + sign] += 1
        rows.append(dict(qid=query['qid'], same_order=top == expected, same_set=set(top) == set(expected),
                         locked=locked_score, deployed=score))
    write(output, dict(questions=len(rows), equal_order=sum(r['same_order'] for r in rows),
                       equal_set=sum(r['same_set'] for r in rows),
                       deployed_mean=float(np.mean([r['deployed'] for r in rows])),
                       locked_mean=float(np.mean([r['locked'] for r in rows])),
                       locked_win_loss_tie=changes, rows=rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('root', 'study', 'output'):
        parser.add_argument('--'+flag, required=True, type=Path)
    args = parser.parse_args()
    verify(args.root, args.study, args.output)
