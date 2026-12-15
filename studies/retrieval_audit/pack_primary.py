"""Create the anonymous primary replay from build.py output."""
import json,gzip
X=json.load(gzip.open('rows.json.gz'))
out=[]
for x in X:
 ranks={k:x['ranks'][k] for k in ('swap','dual','dense','stage')}
 rel=x['rel'];assert set(rel.values())<={1,2}
 docs=sorted({d for group in ranks.values() for rank in group for d in rank})
 ix={d:i for i,d in enumerate(docs)}
 counts=[min(10,sum(g==val and d not in ix for d,g in rel.items())) for val in (1,2)]
 orders={k:[[ix[d] for d in rank] for rank in group] for k,group in ranks.items()}
 out.append([x['ds'],counts,[rel.get(d) for d in docs],orders])
with open('primary_numeric.json','x') as f:
 json.dump(out,f,separators=(',',':'))

