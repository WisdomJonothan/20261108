"use strict";
// Run with node scripts/phase4_fusion.cjs. No dependencies or network access.
function train(raw, historical) {
  const sets = ["fiqa","nfcorpus","scifact"], models = ["bge","qwen"];
  const K = 15, lambda = 0.02, steps = 150, rate = 0.2, draws = 10000;
  const features = ["z_dense","z_ce","e5","bm25","new","new*z_dense","new*z_ce","new*e5"];
  const prior = [1,1,1,0,0,0,0,0];
  const sum = xs => xs.reduce((v,t) => v+t,0);
  const mean = xs => sum(xs)/xs.length;
  const ranked = (ids,f) => ids.slice().sort((i,j) => f(j)-f(i));
  const dcg = ys => sum(ys.slice(0,10).map((g,i) => g/Math.log2(i+2)));
  const support = x => x>100 ? 0 : 20/(19+x);
  const rrf = x => x>100 ? 0 : 1/(60+x);
  const ids = Array.from({length:100},(_,i)=>i);
  function zscore(v, pool) {
    const mu = mean(pool.map(i => v[i]));
    const sd = Math.sqrt(mean(pool.map(i => (v[i]-mu)**2))) || 1;
    return i => (v[i]-mu)/sd;
  }
  const audit = {values:0, max_abs_error:0, no_bm25_outsider:0};
  const refs = {dual:"policy_two_way_rrf_k15", triple:"policy_three_way_rrf_k15",
    stage:"policy_two_stage_k15", swap:"local_rule_bm25_top", full:"policy_full_mxbai100"};
  function build(t,ds) {
    for(const a of [t.d,t.e,t.b,t.bge,t.qwen,t.g]) {
      if(a.length!==100 || !a.every(Number.isFinite)) throw Error("bad aligned array "+ds+t.q);
    }
    const F = i => rrf(i+1)+rrf(t.e[i]);
    const dual = ranked(ids,F).slice(0,K);
    const triple25 = ranked(ids,i=>F(i)+rrf(t.b[i])).slice(0,25);
    const dense = zscore(t.d,triple25);
    const stage = ranked(triple25,i=>dense(i)+support(t.e[i])+support(t.b[i])).slice(0,K);
    const out = ids.filter(i=>!dual.includes(i));
    const drop = ranked(ids.filter(i=>dual.includes(i)),i=>-F(i))[0];
    // Original local_rule_bm25_top uses dense order to break ties (including missing ranks).
    const add = ranked(out,i=>-t.b[i])[0];
    const keep = dual.filter(i=>i!==drop), swap = keep.concat(add);
    audit.no_bm25_outsider += Number(t.b[add]>100);
    const idcg = dcg(Object.values(t.r).sort((a,b)=>b-a));
    if(!(idcg>0) || new Set(t.doc).size!==100) throw Error("bad qrels or docs "+t.q);
    const evaluate = (pool,score) => dcg(ranked(pool,score).map(i=>t.g[i]))/idcg;
    const metrics = {}, rows = {};
    for(const rr of models) {
      const score = (l,ref=l) => {
        const d = zscore(t.d,ref), ce = zscore(t[rr],ref);
        return evaluate(l,i=>d(i)+ce(i)+support(t.e[i]));
      };
      const d = zscore(t.d,swap), ce = zscore(t[rr],swap);
      const x = swap.map(i=>{
        const flag=Number(i===add), e=support(t.e[i]);
        return [d(i),ce(i),e,support(t.b[i]),flag,flag*d(i),flag*ce(i),flag*e];
      });
      const y = swap.map(i=>t.g[i]);
      rows[rr]={x,y,idcg};
      metrics[rr]={dual:score(dual), triple:score(triple25.slice(0,K)), stage:score(stage),
        swap:score(swap), full:score(ids), dense_swap:score(keep.concat(out[0])),
        // Diagnostic only, the union contains 16 CE scores.
        swap_ref_dual:score(swap,dual)};
    }
    for(const [k,path] of Object.entries(refs)) {
      const ref = historical[path][ds][t.q];
      const err = Math.abs(mean(models.map(r=>metrics[r][k]))-ref);
      if(!Number.isFinite(err) || err>1e-10) throw Error("historical mismatch "+[ds,t.q,k,err]);
      audit.values++;
      audit.max_abs_error=Math.max(audit.max_abs_error,err);
    }
    return {metrics,rows,q:t.q};
  }
  const data={};
  for(const ds of sets) {
    if(new Set(raw[ds].map(t=>t.q)).size!==({fiqa:648,nfcorpus:323,scifact:300})[ds] ||
       raw[ds].length!==new Set(raw[ds].map(t=>t.q)).size) throw Error("qid coverage "+ds);
    data[ds]=raw[ds].slice().sort((a,b)=>a.q<b.q?-1:a.q>b.q?1:0).map(t=>build(t,ds));
  }
  function fit(domains,rr,width) {
    const w=prior.slice(0,width), training=[], counts={};
    for(const ds of domains) {
      const groups=[];
      for(const t of data[ds]) {
        const {x,y}=t.rows[rr], pairs=[];
        for(let i=0;i<K;i++) for(let j=0;j<K;j++) if(y[i]>y[j])
          pairs.push(x[i].slice(0,width).map((v,h)=>v-x[j][h]));
        if(pairs.length) groups.push(pairs);
      }
      counts[ds]={queries:groups.length,pairs:sum(groups.map(g=>g.length))};
      if(!groups.length) throw Error("no training pairs");
      for(const g of groups) for(const dx of g)
        training.push([dx,1/(domains.length*groups.length*g.length)]);
    }
    for(let s=0;s<steps;s++) {
      const grad=w.map((v,h)=>lambda*(v-prior[h]));
      for(const [x,f] of training) {
        let m=0;
        for(let j=0;j<width;j++) m+=w[j]*x[j];
        const mult=f/(1+Math.exp(m));
        for(let j=0;j<width;j++) grad[j]-=mult*x[j];
      }
      for(let j=0;j<width;j++) w[j]-=rate*grad[j];
    }
    if(!w.every(Number.isFinite)) throw Error("nonfinite parameters");
    return {w,counts};
  }
  const fits={};
  for(const ds of sets) for(const rr of models) for(const [key,width] of [["linear",4],["interaction",8]]) {
    const model=fit(sets.filter(x=>x!==ds),rr,width);
    fits[[ds,rr,key].join("/")]=model;
    for(const t of data[ds]) {
      const {x,y,idcg}=t.rows[rr];
      const scores=x.map(row=>sum(model.w.map((v,j)=>v*row[j])));
      t.metrics[rr][key]=dcg(ranked(scores.map((_,i)=>i),i=>scores[i]).map(i=>y[i]))/idcg;
    }
  }
  const keys=Object.keys(data.fiqa[0].metrics.bge), metrics={}, byDomain={}, comparisons={};
  const value=(t,k)=>mean(models.map(r=>t.metrics[r][k]));
  for(const ds of sets) {
    byDomain[ds]={queries:data[ds].length};
    for(const k of keys) byDomain[ds][k]=Object.fromEntries(models.map(r=>[r,mean(data[ds].map(t=>t.metrics[r][k]))]));
  }
  for(const k of keys) metrics[k]=mean(sets.map(ds=>mean(data[ds].map(t=>value(t,k)))));
  for(const [a,b] of [["swap","dual"],["swap","stage"],["swap","full"],["swap","dense_swap"],
    ["swap","swap_ref_dual"],["linear","swap"],["interaction","swap"],["interaction","linear"]]) {
    const boot=new Float64Array(draws), by_dataset={};
    let seed=20261215, wins=0,losses=0,ties=0;
    for(const ds of sets) {
      const x=data[ds].map(t=>value(t,a)-value(t,b)), n=x.length;
      by_dataset[ds]=mean(x);
      for(const v of x) v>1e-9?wins++:v< -1e-9?losses++:ties++;
      for(let b=0;b<draws;b++) {
        let s=0;
        for(let j=0;j<n;j++) {
          seed=(Math.imul(1664525,seed)+1013904223)>>>0;
          s+=x[Math.floor(seed*n/4294967296)];
        }
        boot[b]+=s/n/sets.length;
      }
    }
    boot.sort();
    comparisons[a+"-"+b]={delta:metrics[a]-metrics[b],by_dataset,
      ci95:[boot[250],boot[9750]],wins,losses,ties};
  }
  return {source:"b4654c12587ef2b5a8efbaeb48a50dd60b0d3b7a",
    protocol:{K,lambda,steps,rate,features,prior,draws,seed:20261215,
      training:"pairwise logistic; domains equal, queries with pairs equal, pairs equal within query; one domain held out; no early stopping",
      evaluation:"exploratory on reused datasets; linear gain nDCG@10; average CE per query, then dataset macro; paired bootstrap within datasets, unadjusted percentile intervals",
      swap_ref_dual:"normalization diagnostic requires union of 16 CE scores; excluded from K=15 claims"},
    audit,metrics,byDomain,comparisons,fits};
}

function prepare(read) {
  const raw={};
  for(const ds of ["fiqa","nfcorpus","scifact"]) {
    const keys=[ds+(ds==="fiqa"?"_untouched":"_official_depth")+"_20261213",
      "qwen_"+ds+"_20261213", "e5_raw/e5_"+ds+"_20261214", "bm25_"+ds+"_v2_20261213"];
    const [a,b,e,h]=keys.map(k=>{
      const m=new Map();
      for(const row of read(k).rows) {
        const q=String(row.qid), ids=row.docs.map(String);
        if(m.has(q) || ids.length!==100 || new Set(ids).size!==100) throw Error("duplicate or short input "+k+q);
        m.set(q,{ids,s:row.bge,d:row.dense,r:row.rel});
      }
      return m;
    });
    if([b,e,h].some(m=>m.size!==a.size)) throw Error("query count mismatch "+ds);
    raw[ds]=Array.from(a,([q,t])=>{
      if(!b.has(q)||!e.has(q)||!h.has(q)||t.ids.some((d,i)=>b.get(q).ids[i]!==d))
        throw Error("query or candidate mismatch "+ds+q);
      function ranks(u) {
        const pos=new Map(u.ids.map((d,i)=>[d,i+1]));
        return t.ids.map(d=>pos.get(d)??1000);
      }
      // The FiQA mxbai labels are incomplete. Normalize by full BM25-cache qrels.
      const r=h.get(q).r;
      return {q,doc:t.ids,d:t.d,bge:t.s,qwen:b.get(q).s,e:ranks(e.get(q)),b:ranks(h.get(q)),
        g:t.ids.map(d=>r[d]??0),r};
    });
  }
  return train(raw,read("utility_aware_methods_20261215").per_query);
}

if (typeof require!=="undefined" && require.main===module) {
  const fs=require("node:fs"), path=require("node:path"), zlib=require("node:zlib");
  const read=key=>{
    const file=path.join(__dirname,"..","results","analysis",key+".json.gz");
    const json=zlib.gunzipSync(fs.readFileSync(file)).toString("utf8");
    // Some auxiliary fields in the Python exports contain non-JSON NaN.
    return JSON.parse(json.replace(/("(?:[^"\\]|\\.)*")|\bNaN\b/g,(m,s)=>s||"null"));
  };
  console.log(JSON.stringify(prepare(read),null,2));
}
