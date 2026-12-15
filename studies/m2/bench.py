import json,math,time,gzip,re,hashlib,heapq,statistics,sys
from collections import Counter,defaultdict
from pathlib import Path
def tokens(s): return re.findall('[a-z0-9]+',s.lower())
def read(f):
 with f.open(encoding='utf8') as h:
  return {str(r['_id']):r['text'] for r in map(json.loads,h)}
for ds,sha in [('scifact','38af29a5c431558d08ce0a8b293bb58d324310fdacd6b5a50cf4b850b9c2eba2'),('nfcorpus','cd3cd39d8f1d1d9ae8f9d2fe50b297027a62c630ad05a71560099eeada9b7ce8')]:
 root=Path(sys.argv[1])/('m2_'+ds)/ds
 if len(sys.argv)>2:root=Path(sys.argv[2])/('_official_'+ds+'_work')/ds
 file=Path(sys.argv[1])/'m2_scores'/('m2_scores_'+ds+'.json.gz')
 assert hashlib.sha256(file.read_bytes()).hexdigest()==sha
 rows=json.load(gzip.open(file))['rows']
 docs=read(root/'corpus.jsonl'); qs=read(root/'queries.jsonl')
 tf={d:Counter(tokens(s)) for d,s in docs.items()}
 lengths={d:sum(t.values()) for d,t in tf.items()}
 avg=statistics.mean(lengths.values())
 post=defaultdict(list)
 for d,t in tf.items():
  for w in t:post[w].append(d)
 for d,t in tf.items():
  for w,f in t.items():
   df=len(post[w]); t[w]=math.log(1+(len(docs)-df+.5)/(df+.5))*f*1.9/(f+.9*(.6+.4*lengths[d]/avg))
 def full(words,pool):
  scores=defaultdict(float)
  for w in words:
   for d in post.get(w,[]):scores[d]+=tf[d][w]
  top=heapq.nsmallest(100,scores,key=lambda d:(-scores[d],d))
  return scores
 def local(words,pool):
  scores={d:sum(tf[d].get(w,0.) for w in words) for d in pool}
  top=sorted(pool,key=lambda d:(-scores[d],d))
  return scores
 times=[[],[]]
 for i,row in enumerate(rows):
  words=sorted(set(tokens(qs[str(row['qid'])])))
  pool=row['mxbai_pool_docs']
  assert len(set(pool))==100
  for rep in range(4):
   both={}
   for j in [(i+rep)%2,1-(i+rep)%2]:
    t=time.perf_counter()
    both[j]=(full,local)[j](words,pool)
    elapsed=(time.perf_counter()-t)*1000
    if rep:times[j].append(elapsed)
   assert all(abs(both[0].get(d,0)-both[1][d])<1e-9 for d in pool)
 print(ds,len(rows),'full/local mean ms',*[round(statistics.mean(a),5) for a in times],'median',*[round(statistics.median(a),5) for a in times],flush=True)
