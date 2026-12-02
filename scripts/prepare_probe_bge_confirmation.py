"""Lock already reserved independent queries and official-only model provenance."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path

from conditional_residual_retrieval import file_sha,load,save
from score_query_fusion_ce import digest


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,required=True)
    cli.add_argument('--work',type=Path,required=True)
    cli.add_argument('--manifest',type=Path,required=True)
    a=cli.parse_args()
    reserved=a.root/'experiments/window-opportunity-reserved-20261202'
    plan=json.loads((reserved/'reservation.json').read_text(encoding='utf8'))
    packet=load(reserved/'reserve.private.json.gz')
    assert digest(packet['rows'])==packet['query_sha256']==plan['query_sha256']
    assert len(packet['rows'])==234
    checkpoint=a.root/'experiments/query-data-coverage-20261130/seed431/large-transfer-e8.pt'
    modelmeta=checkpoint.with_suffix('.json')
    checkpoint_meta=json.loads(modelmeta.read_text(encoding='utf8'))
    assert checkpoint_meta['fold']=='transfer' and checkpoint_meta['data_case']=='large'
    source=a.root/'data/external_evidence_20261129'
    for ds,name in [('musique','musique-dev.jsonl'),('multihop_news','news-queries.json')]:
        assert file_sha(source/name)==plan['datasets'][ds]['source_sha256']
        study=a.root/'experiments/query-data-coverage-20261130/confirmation'/ds
        assert file_sha(study/'data/track1_tempo'/ds/'documents.jsonl')==plan['datasets'][ds]['fixed_corpus_sha256']
        rows=[r for r in packet['rows'] if r['dataset']==ds]
        assert digest(rows)==plan['datasets'][ds]['reservation_sha256']
    a.work.mkdir(parents=True,exist_ok=True)
    if (a.work/'lock.json').exists():
        raise ValueError('Preserve the already locked confirmation')
    save(a.work/'queries.private.json.gz',packet)
    lock=dict(locked_utc=datetime.now(timezone.utc).isoformat(),query_sha256=packet['query_sha256'],
              reservation_sha256=file_sha(reserved/'reservation.json'),
              model_checkpoint_sha256=file_sha(checkpoint),model_metadata_sha256=file_sha(modelmeta),
              model_metadata=checkpoint_meta,canonical_ce_sha256=file_sha(a.root/'results/ce_ft/v2m3_pool8_e2/best/model.safetensors'),
              primary_policy='two_probe with within-pool 1:1 canonical BGE fusion; no fitted confirmation parameters',
              datasets=plan['datasets'],reserved_queries=[{k:r[k] for k in ('dataset','domain','qid')} for r in packet['rows']],
              status='Opening the pre-reserved queries for fixed inference; no support labels scored')
    (a.work/'lock.json').write_text(json.dumps(lock,ensure_ascii=False,indent=2),encoding='utf8')
    a.manifest.write_text(json.dumps(lock,ensure_ascii=False,indent=2),encoding='utf8')
    print('Locked confirmation',len(packet['rows']),lock['model_checkpoint_sha256'],flush=True)


if __name__=='__main__':
    main()
