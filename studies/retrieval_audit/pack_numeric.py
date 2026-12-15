"""Produce a numeric replay without query strings, document text or source IDs."""
import json
from mask import prepare
for ds,name in [('trec','trec-covid'),('touche','webis-touche2020')]:
 data=prepare(ds,name)
 out=[]
 for q,rel,ranks in data:
  docs=sorted({d for group in ranks.values() for rank in group for d in rank})
  ix={d:i for i,d in enumerate(docs)}
  counts=[min(10,sum(g==val and d not in ix for d,g in rel.items())) for val in (1,2)]
  orders={k:[[ix[d] for d in rank] for rank in group] for k,group in ranks.items()}
  out.append([counts,[rel.get(d) for d in docs],orders])
 with open(ds+'_numeric.json','x') as f:
  json.dump(out,f,separators=(',',':'))

