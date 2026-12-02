"""Prepare a label-free, same-candidate/window native specialist pilot."""
import collections
import gzip
import hashlib
import json
from pathlib import Path

from run_chunk_rerank import windows_of
from score_query_fusion_ce import digest, load, atomic_packet
from train_ce import clean_query, compose_query, split_raw_query


def main():
    from transformers import AutoTokenizer
    root = Path('D:/RETECO')
    work = root/'experiments/full-window-teacher-20261202'
    work.mkdir(exist_ok=True)
    source = root/'experiments/adapted-probe-bge-20261202'
    retrieval, inputs = load(source/'retrieval.json.gz'), load(source/'ce-inputs.private.json.gz')
    bykey = {(r['domain'], r['qid']): r for r in inputs['rows']}
    buckets = collections.defaultdict(list)
    for r in retrieval['rows']:
        buckets[r['cohort'], r['domain']].append(r)
    selected = []
    for key, values in sorted(buckets.items()):
        selected.append(min(values, key=lambda r: digest(['full-window-teacher-20261202', r['domain'], r['qid']])))
    tokenizer = AutoTokenizer.from_pretrained(root/'results/ce_ft/v2m3_pool8_e2/best', local_files_only=True)
    rows = []
    public = []
    for domain in sorted({r['domain'] for r in selected}):
        subset = [r for r in selected if r['domain'] == domain]
        requested = {d for r in subset for d in r['pools']['original']}
        texts = {}
        with (root/f'data/track1_tempo/{domain}/documents.jsonl').open(encoding='utf8') as stream:
            for line in stream:
                doc = json.loads(line)
                if doc['id'] in requested:
                    texts[doc['id']] = doc['content']
        for r in subset:
            original = bykey[domain, r['qid']]
            title, body = split_raw_query(original['query'])
            title = compose_query(clean_query(title), clean_query(body), 'title', 256)
            title = tokenizer.decode(tokenizer(title, add_special_tokens=False, truncation=True, max_length=256)['input_ids'])
            # Use the canonical HTML cleaning function for the full question.
            full = clean_query(original['query'])
            documents = [dict(id=d, windows=windows_of(tokenizer, texts[d], 250, 192)) for d in r['pools']['original']]
            index = dict(zip(r['docs'], r['dense'], strict=True))
            row = dict(cohort=r['cohort'], domain=domain, qid=r['qid'], title=title, full=full,
                       documents=documents, dense=[index[d['id']] for d in documents])
            rows.append(row)
            public.append(dict(cohort=r['cohort'], domain=domain, qid=r['qid'], docs=[d['id'] for d in documents],
                               windows=sum(len(d['windows']) for d in documents), text_sha256=digest(row)))
    packet = dict(rows=rows, sha256=digest(rows))
    atomic_packet(work/'inputs.private.json.gz', packet)
    public_packet = dict(rows=public, input_sha256=packet['sha256'], n=len(rows),
                         windows=sum(r['windows'] for r in public), source='Archived adapted-query original top100; no new relevance selection')
    (Path(__file__).resolve().parents[1]/'results/analysis/full_window_teacher_reservation_20261202.json').write_text(
        json.dumps(public_packet, indent=2)+'\n', encoding='utf8')
    print('Prepared', len(rows), 'questions', public_packet['windows'], 'windows', flush=True)


if __name__ == '__main__':
    main()
