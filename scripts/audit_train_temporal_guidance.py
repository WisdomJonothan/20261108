"""Audit train-only annotation coverage and literal grounding, without new labels."""
import argparse
import collections
import hashlib
import html
import json
import re
from pathlib import Path
from time import perf_counter


def norm(value):
    return re.sub(r'\s+', ' ', html.unescape(re.sub(r'<[^>]+>', ' ', str(value)))).strip().casefold()


def audit(root, output):
    started = perf_counter()
    total = collections.Counter()
    domains, hashes = {}, {}
    for path in sorted((root/'data/track1_tempo').glob('*/guidance_train.jsonl')):
        local = collections.Counter()
        records = [json.loads(line) for line in path.open(encoding='utf8') if line.strip()]
        hashes[path.parent.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        requested = {a['doc_id'] for r in records for a in r.get('gold_passage_annotations', [])}
        texts = {}
        with (path.parent/'documents.jsonl').open(encoding='utf8') as stream:
            for line in stream:
                doc = json.loads(line)
                if doc['id'] in requested:
                    # Match lib_reteco.load_corpus: the official text field is content.
                    texts[doc['id']] = norm(doc['content'])
        for r in records:
            g = r.get('query_guidance', {})
            local['queries'] += 1
            for key in ['query_summary', 'key_time_anchors', 'query_temporal_events', 'query_temporal_signals', 'temporal_intent']:
                local['nonempty_'+key] += bool(g.get(key))
            for a in r.get('gold_passage_annotations', []):
                local['gold_annotations'] += 1
                text = texts.get(a['doc_id'])
                local['missing_document'] += text is None
                for key in ['time_mentions', 'passage_temporal_events', 'passage_temporal_signals']:
                    values = a.get(key) or []
                    local['nonempty_doc_'+key] += bool(values)
                    for value in values:
                        literal = norm(value)
                        local[key+'_items'] += 1
                        local[key+'_literal_match'] += bool(literal and text is not None and literal in text)
                scope = a.get('time_scope_guess') or {}
                local['nonempty_scope'] += bool(scope.get('start_iso') or scope.get('end_iso'))
                local['both_scope_endpoints'] += bool(scope.get('start_iso') and scope.get('end_iso'))
                local['positive_confidence'] += (a.get('confidence') or 0) > 0
        domains[path.parent.name] = dict(local)
        total.update(local)
        print(path.parent.name, local['queries'], local['missing_document'], flush=True)
    packet = dict(scope='Official TRAIN annotation audit only; literal matching is source grounding, not semantic or temporal correctness.',
                  total=dict(total), domains=domains, guidance_sha256=hashes, seconds=perf_counter()-started)
    output.write_text(json.dumps(packet, ensure_ascii=False, indent=2)+'\n', encoding='utf8')
    print(dict(total), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root', type=Path, default=Path('D:/RETECO'))
    cli.add_argument('--output', type=Path, required=True)
    a = cli.parse_args()
    audit(a.root, a.output)
