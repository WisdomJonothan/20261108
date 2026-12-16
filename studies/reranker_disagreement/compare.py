import sys
import numpy as np,json,collections
discount=np.r_[1/np.log2(np.arange(2,12)),np.zeros(5)]
def z(x):return (x-x.mean())/(x.std() or 1.)
def top(x):return np.argsort(-x,kind='stable')
rows=json.load(open(sys.argv[1]))
out=[];D=[];counts=collections.Counter()
for ds,d,e,b,q,g,rel,ref in rows:
 D.append(ds)
 d,e,b,q,g=map(np.array,(d,e,b,q,g))
 weights=g/(discount[:len(rel)]@rel)
 prior=z(d)+e
 B=z(b);Q=z(q);u=prior+B;v=prior+Q
 def credit(s):return discount[np.argsort(top(s))]*weights
 l=credit(u);r=credit(v)
 assert np.allclose([l.sum(),r.sum()],ref,rtol=0,atol=1e-10)
 diff=l-r
 win=l.sum()-r.sum()>1e-10
 counts['win' if win else 'loss' if l.sum()-r.sum()< -1e-10 else 'tie']+=1
 counts['same_set']+=int(set(top(u)[:10])==set(top(v)[:10]))
 shared=(l>0)&(r>0)
 vals=dict(qwen=r.sum(),bge=l.sum(),oracle=max(l.sum(),r.sum()),shared_win=diff[shared].sum()*win,entry_win=diff[~shared].sum()*win,prior=credit(prior).sum(),blend=credit(prior+(B+Q)/2).sum(),sum_both=credit(prior+B+Q).sum(),rrf=credit(1/(61+np.argsort(top(u)))+1/(61+np.argsort(top(v)))).sum())
 for name,first,second in [('bq',u,q),('qb',v,b)]:
  for k in [3,5,8,10]:
   order=top(first);ix=order[:k]
   new=order.copy()
   new[:k]=ix[top((first[ix]+prior[ix]+z(second[ix]))/2)]
   vals[name+str(k)]=discount@weights[new]
 ix=top(prior)[:10]
 for name,first,second in [('bge',b,q),('qwen',q,b)]:
  h=prior[ix]+z(first[ix]);order=top(h)
  vals[name+'10only']=discount[:10]@weights[ix[order]]
  j=order[:5];new=order.copy()
  new[:5]=j[top(h[j]+prior[ix[j]]+z(second[ix[j]]))]
  vals[name+'10plus5']=discount[:10]@weights[ix[new]]
 vals["double_b"]=credit(prior+2*B).sum();vals["double_q"]=credit(prior+2*Q).sum()
 out.append(list(vals.values()))
keys=list(vals);D=np.array(D);A=np.array(out);assert len(A)in [800,1271]
assert np.allclose(A[:,2]-A[:,0],A[:,3]+A[:,4],atol=1e-10)
rng=np.random.default_rng(1217);means={};boot=0
for ds in np.unique(D):
 a=A[D==ds];means[ds]=a.mean(0).tolist()
 boot+=np.vstack([a[rng.integers(len(a),size=(200,len(a)))].mean(1) for _ in range(50)])/len(np.unique(D))
m=np.mean(list(means.values()),0)
ci=np.quantile(boot-boot[:,0:1],[.025,.975],axis=0)
print(counts)
for i,k in enumerate(keys):
 if i>=17:print(k,round(m[i],6),np.round(ci[:,i],6) if i not in [3,4] else '',np.round([v[i]-v[0] for v in means.values()],5) if i>4 else '')
comparisons={}
for l,r in [('sum_both','bge'),('sum_both','double_b'),('sum_both','double_q'),('sum_both','blend'),('bge10plus5','bge10only'),('qwen10plus5','qwen10only')]:
 i,j=keys.index(l),keys.index(r);v=[m[i]-m[j],*np.quantile(boot[:,i]-boot[:,j],[.025,.975])]
 comparisons[l+'-'+r]=v
 print(l,r,np.round(v,6))
json.dump(dict(comparisons=comparisons,counts=counts,keys=keys,macro=m.tolist(),by_ds=means,ci_vs_qwen={k:ci[:,i].tolist() for i,k in enumerate(keys) if i not in [3,4]}),open(sys.argv[2],'x'),indent=2)
