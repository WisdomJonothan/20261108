"""Lock existing native TRAIN questions and complete corpus identities for a new frozen backbone."""
from pathlib import Path
import json
from conditional_residual_retrieval import load,save,file_sha
from score_query_fusion_ce import digest


def main():
    root=Path('D:/RETECO')
    work=root/'experiments/strong-dense-backbone-20261202'
    work.mkdir(exist_ok=True)
    source=root/'experiments/adapted-probe-bge-20261202'
    inputs=load(source/'ce-inputs.private.json.gz')
    baseline=load(source/'retrieval.json.gz')
    assert digest(baseline['rows'])==baseline['sha256']
    bank={(r['domain'],r['qid']):r for r in inputs['rows']}
    rows=[dict(dataset=r['domain'],domain=r['domain'],qid=r['qid'],cohort=r['cohort'],
               query=bank[r['domain'],r['qid']]['query']) for r in baseline['rows']]
    old=load(root/'experiments/dense-prefix-screen-20261202/prepared.private.json.gz')
    identities=old['source_identities']
    packet=dict(rows=rows,sha256=digest(rows),baseline_sha256=baseline['sha256'],
                 query_sha256=inputs['query_sha256'],source_corpora=identities,
                 instruction='Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:',
                 query_caps=[2048,512],primary_query_cap=2048,document_cap=512,character_cap=51200,
                 pooling='last token, left padding, float32 L2 normalization',storage_dtype='float16')
    destination=work/'queries.private.json.gz'
    if destination.exists():
        assert load(destination)==packet
    else:
        save(destination,packet)
    public={k:v for k,v in packet.items() if k!='rows'}
    public['queries']=[{k:v for k,v in r.items() if k!='query'} for r in rows]
    public['model_repo']='AQ-MedAI/Diver-Retriever-1.7B'
    public['model_revision']='6b3242ce3928c447b66525b4f2240b6df375321b'
    public['scope']='Existing native TRAIN panels only; no labels read by this query preparation, no new fitting'
    save(root/'github_repo/results/analysis/strong_dense_backbone_query_lock_20261202.json.gz',public)
    print('Native backbone questions locked',len(rows),'domains',len(identities),flush=True)


if __name__=='__main__':
    main()
