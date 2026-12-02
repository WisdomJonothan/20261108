"""Prepare inspectable TRAIN-only temporal pairs; assign no new relation labels."""
import collections
import gzip
import hashlib
import json
from pathlib import Path

from audit_train_temporal_guidance import norm
from score_query_fusion_ce import digest
from lib_reteco import load_qrels


def main():
    root = Path('D:/RETECO')
    work = root/'experiments/grounded-time-pairs-20261202'
    work.mkdir(exist_ok=True)
    target = work/'pairs.private.jsonl.gz'
    if target.exists():
        raise ValueError('Preserve the existing prepared pairs')
    manifest, selected = [], []
    counts = collections.Counter()
    with gzip.open(target, 'wt', encoding='utf8') as output:
        for domain in sorted((root/'data/track1_tempo').iterdir()):
            guidance = domain/'guidance_train.jsonl'
            if not guidance.exists():
                continue
            questions = {r['id']: r['query'] for r in
                         (json.loads(line) for line in (domain/'examples_train.jsonl').open(encoding='utf8') if line.strip())}
            records = [json.loads(line) for line in guidance.open(encoding='utf8') if line.strip()]
            qrels = load_qrels(domain, 'train')
            required = {a['doc_id'] for r in records for a in r.get('gold_passage_annotations', [])}
            docs = {}
            with (domain/'documents.jsonl').open(encoding='utf8') as stream:
                for line in stream:
                    d = json.loads(line)
                    if d['id'] in required:
                        docs[d['id']] = norm(d['content'])
            examples = []
            for r in records:
                g = r['query_guidance']
                for a in r.get('gold_passage_annotations', []):
                    assert qrels.get(r['id'], {}).get(a['doc_id']) == 1, 'Annotation is not an official positive'
                    text = docs[a['doc_id']]
                    spans = []
                    for kind in ('time_mentions', 'passage_temporal_signals', 'passage_temporal_events'):
                        for value in a.get(kind) or []:
                            literal = norm(value)
                            start = text.find(literal) if literal else -1
                            if start >= 0:
                                spans.append(dict(kind=kind, annotation=value, start=start, end=start+len(literal)))
                    pair = dict(domain=domain.name, qid=r['id'], docid=a['doc_id'], query=questions[r['id']],
                                query_anchors=g.get('key_time_anchors', []), query_events=g.get('query_temporal_events', []),
                                query_summary=g.get('query_summary'), annotation=a, normalized_document=text, grounded_spans=spans,
                                official_relevance=1, temporal_relation_label=None,
                                role='Training positive with source-grounded annotation; no automatic temporal entailment or contradiction label')
                    output.write(json.dumps(pair, ensure_ascii=False)+'\n')
                    item=dict(domain=domain.name,qid=r['id'],docid=a['doc_id'],pair_sha256=digest(pair),
                              grounded_spans=len(spans),confidence=a.get('confidence',0))
                    manifest.append(item)
                    counts['pairs'] += 1
                    counts['pairs_with_grounded_time'] += any(s['kind']=='time_mentions' for s in spans)
                    counts['pairs_with_grounded_event'] += any(s['kind']=='passage_temporal_events' for s in spans)
                    if spans and (a.get('confidence') or 0)>=.8:
                        examples.append((digest(['time-correspondence-review', domain.name, r['id'], a['doc_id']]), pair))
            # A deterministic review sheet, never selected by current retrieval score.
            selected.extend(pair for _, pair in sorted(examples, key=lambda x:x[0])[:3])
            print(domain.name, len(docs), 'documents prepared', flush=True)
    review = work/'review.private.json'
    review.write_text(json.dumps(dict(instruction='Inspect event identities, reference time, and the relation supported by the document. Leave relation unresolved when evidence is ambiguous. Do not label by date overlap alone.',
                                     pairs=selected), ensure_ascii=False, indent=2), encoding='utf8')
    with target.open('rb') as stream:
        fingerprint=hashlib.file_digest(stream,'sha256').hexdigest()
    identities=collections.defaultdict(list)
    for item in manifest:
        identities[item['domain'],item['qid'],item['docid']].append(item['pair_sha256'])
    counts['unique_query_document_pairs']=len(identities)
    counts['extra_annotations_for_existing_pairs']=sum(len(v)-1 for v in identities.values())
    counts['duplicate_pairs_with_different_annotations']=sum(len(set(v))>1 for v in identities.values())
    public=dict(scope='Official TRAIN only; no new temporal relation labels; corpus text and questions kept private.',
                rows=manifest,counts=dict(counts),private_packet_sha256=fingerprint,
                qrels_check='All annotations verified positive in official train qrels; collapse repeated annotation rows before fitting.',
                review_pairs=[dict(domain=p['domain'],qid=p['qid'],docid=p['docid']) for p in selected])
    destination=Path(__file__).resolve().parents[1]/'results/analysis/grounded_time_pairs_manifest_20261202.json.gz'
    with gzip.open(destination,'wt',encoding='utf8') as stream:
        json.dump(public,stream)
    print(dict(counts), 'review pairs', len(selected), flush=True)


if __name__=='__main__':
    main()
