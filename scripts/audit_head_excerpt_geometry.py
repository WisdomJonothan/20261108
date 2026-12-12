"""Locate source-grounded evidence in the exact excerpt geometry of the head readers."""

import argparse
from collections import Counter, defaultdict
import json
from math import log2
from pathlib import Path
import re
from statistics import mean
from time import perf_counter

from audit_judged_excerpt_visibility import EVENT,TIME,SECTION_BREAK,document_annotations,visible
from audit_train_temporal_guidance import norm
from benchmark_pairwise_replacement_v2 import strip_html,terms
from build_maintained_shortlists import read_text
from check_head_release import fingerprint
from conditional_residual_retrieval import file_sha,load,save
from eval_full_head_evidence_budget import evaluation_labels
from eval_head_pair_consistency import ARCHIVES,FOLDERS,evidence,fixture_id,keys
from score_head_conflict_checks import documents
from score_query_fusion_ce import digest


MONTH = (r"January|February|March|April|May|June|July|August|September|October|November|December"
         r"|Jan\.?|Feb\.?|Mar\.?|Apr\.?|Jun\.?|Jul\.?|Aug\.?|Sep\.?|Sept\.?|Oct\.?|Nov\.?|Dec\.?")
TIME_PATTERN = re.compile(rf"\b(?:(?:17|18|19|20)\d{{2}}(?:-\d{{2}}-\d{{2}})?|"
                          rf"(?:{MONTH})[ ,]+\d{{1,2}}(?:[ ,]+\d{{4}})?|"
                          r"\d+\s+(?:business\s+)?(?:hours?|days?|weeks?|months?|years?)|"
                          r"(?:next|previous|last|first)\s+(?:business\s+)?(?:day|week|month|year))\b",re.I)
WORD = re.compile(r"\S+")
STATES=("same_excerpt","split_across_excerpts","reachable_by_alternate","outside_allowed_grid","ungrounded")
WINDOW_STRIDE=80


def source_rows(args):
    lock,fixture=load(args.head_lock),load(args.fixture)
    if (file_sha(args.fixture)!=lock["fixture_sha256"] or digest(lock["rows"])!=lock["rows_sha256"]
        or [fixture_id(r) for r in fixture["rows"]]!=lock["rows"]):
        raise ValueError("The private head reader input no longer matches the inference lock")
    groups=defaultdict(list)
    for row in fixture["rows"]:
        groups[row["panel"],row["domain"]].append(row)
    corpus={}
    for p,(_,name) in ARCHIVES.items():
        path=args.archive/name
        if file_sha(path)!=lock["manifests"][p]["lock_sha256"]:
            raise ValueError("Unexpected original corpus lock")
        reader=load(path)
        for panel,domain in groups:
            if panel!=p:
                continue
            work=args.reader_work/FOLDERS[p]/"corpus"/domain/"documents.jsonl"
            expect=(reader["sources"][domain]["corpus_subset_sha256"] if p.startswith("reteco")
                    else reader["subset_sha256"][domain])
            if file_sha(work)!=expect:
                raise ValueError("The corpus subset differs from the original reader input")
            wanted={d for r in groups[p,domain] for d in r["base"][:3]}
            corpus[p,domain]=read_text(work,wanted)
    return lock,fixture["rows"],corpus


def grid(body,width):
    words=strip_html(body).split()
    last=max(0,len(words)-width)
    starts=sorted(set(range(0,last+1,WINDOW_STRIDE)) | {last})
    return [" ".join(words[i:i+width]) for i in starts]


def parts(excerpt):
    return [s.strip() for s in excerpt.split(SECTION_BREAK)]


def temporal_link(text,query_terms,missing):
    words=list(WORD.finditer(text))
    score=0
    for timer in TIME_PATTERN.finditer(text):
        mid=sum(w.start()<timer.start() for w in words)
        if words:
            local=text[words[max(0,mid-12)].start():words[min(len(words)-1,mid+12)].end()]
            hits=terms(local)&query_terms
            score=max(score,len(hits)+len(hits&missing))
    return score


def local_selector(body,shown,query):
    regions=parts(shown)
    if len(regions) not in (1,2):
        raise ValueError("Expected the original one or two displayed excerpts")
    original=regions[-1]
    width=len(original.split())
    if width==0:
        return shown
    retained=regions[0] if len(regions)==2 else ""
    vocab=terms(query)
    missing=vocab-terms(retained)

    def score(text):
        return (temporal_link(text,vocab,missing),len(terms(text)&missing),len(terms(text)&vocab))

    best=max([original]+[w for w in grid(body,width) if w!=retained],key=score)
    if score(best)[0]<=score(original)[0]:
        return shown
    return retained+"\n"+SECTION_BREAK+"\n"+best if retained else best


def freeze(args):
    start=perf_counter()
    lock,rows,corpus=source_rows(args)
    out=[]
    actual=[]
    for r in rows:
        replacements=[local_selector(corpus[r["panel"],r["domain"]][d],shown,r["query"])
                      for d,shown in zip(r["base"][:3],documents(r),strict=True)]
        if any([len(s.split()) for s in parts(new)] != [len(s.split()) for s in parts(old)]
               for old,new in zip(documents(r),replacements,strict=True)):
            raise ValueError("The evaluated policy needs an exact per-excerpt word budget")
        current=fixture_id(r)
        out.append(current | {"hashes":[digest(e) for e in replacements],
                              "changed":[a!=b for a,b in zip(documents(r),replacements,strict=True)]})
        docs=r["base"]
        actions=[dict(incumbent=docs[i],challenger=docs[j],
                      inc_text=replacements[i],ch_text=replacements[j]) for i,j in ((0,1),(0,2),(1,2))]
        actual.append(r | {"actions":actions})
    save(args.alternative,dict(rows=actual))
    save(args.output,dict(rows=out,rows_sha256=digest(out),alternative_fixture_sha256=file_sha(args.alternative),
                          original_fixture_sha256=file_sha(args.fixture),head_lock_sha256=file_sha(args.head_lock),
                          manifests=lock["manifests"],freeze_seconds=perf_counter()-start))
    print("Frozen label-blind second-window chooser",len(out),"questions",
          sum(sum(r["changed"]) for r in out),"changed documents",flush=True)


def literal(pattern,text):
    return bool(re.search(r"(?<!\w)"+re.escape(pattern)+r"(?!\w)",text))


def near(first,second,excerpt):
    normalized=norm(excerpt)
    a=[m.span() for v in first for m in re.finditer(r"(?<!\w)"+re.escape(v)+r"(?!\w)",normalized)]
    b=[m.span() for v in second for m in re.finditer(r"(?<!\w)"+re.escape(v)+r"(?!\w)",normalized)]
    pairs=[len(normalized[min(x[1],y[1]):max(x[0],y[0])].split()) for x in a for y in b]
    return min(pairs) if pairs else None


def reachable_view(text,shown,spans):
    segments=parts(shown)
    original=segments[-1]
    if not original or not spans[EVENT] or not spans[TIME]:
        return False
    return any(visible(x,spans)["same_excerpt"] for x in grid(text,len(original.split())))


def positive_gain(slot,n):
    return (1-1/log2(slot+2))/(sum(1/log2(i+2) for i in range(min(n,10))) or 1.)


def native_summary(rows):
    stats=Counter()
    by=defaultdict(list)
    for r in rows:
        by[r["domain"]].append(r)
        for d in r["documents"]:
            if d["gold"]:
                stats["positive_pairs"]+=1
                stats["both_grounded"]+=int(d["both_grounded"])
                for change in ("original","alternative"):
                    stats[change+"_same_excerpt"]+=d[change]["same_excerpt"]
                    stats[change+"_event"]+=d[change]["any_event"]
                    stats[change+"_time"]+=d[change]["any_time"]
                    stats[change+"_local_24"]+=bool(d[change+"_gap"] is not None and d[change+"_gap"]<=24)
            if d["helpful"]:
                stats["helpful_pairs"]+=1
                stats[d["state"]]+=1
                stats["helpful_direct_pass"]+=d["direct_margin"]>0
                stats[d["state"]+"_direct_pass"]+=d["direct_margin"]>0
                stats["helpful_direct_selected"]+=d["allowed"]
                stats[d["state"]+"_direct_selected"]+=d["allowed"]
                stats["helpful_alternative_same_excerpt"]+=d["alternative"]["same_excerpt"]
                stats["helpful_same_excerpt_gained"]+=d["alternative"]["same_excerpt"] and not d["original"]["same_excerpt"]
                stats["helpful_same_excerpt_lost"]+=d["original"]["same_excerpt"] and not d["alternative"]["same_excerpt"]
    oracle={}
    for state in (*STATES,"all"):
        values=[]
        for group in by.values():
            gains=[max((d["helpful_gain"] for d in r["documents"] if d["helpful"]
                        and (state=="all" or d["state"]==state)),default=0.) for r in group]
            allowed=sum(r["quota"] for r in group)
            values.append(sum(sorted(gains,reverse=True)[:allowed])/len(group))
        oracle[state]=mean(values)
    return dict(questions=len(rows),counts=dict(stats),oracle=oracle)


def external_spans(args,rows):
    news=args.external/"news-queries.json"
    musique=args.external/"musique-dev.jsonl"
    queries=json.loads(news.read_text(encoding="utf-8"))
    ext=defaultdict(set)
    wanted={r["qid"] for r in rows if r["panel"]=="musique"}
    with musique.open(encoding="utf-8") as stream:
        for line in stream:
            r=json.loads(line)
            if r["id"] in wanted:
                for s in r["paragraphs"]:
                    if s["is_supporting"]:
                        doc="wiki-"+fingerprint([s["title"],s["paragraph_text"]])[:24]
                        ext["musique",r["id"],doc].add(norm(s["paragraph_text"]))
    for r in rows:
        if r["panel"]=="multihop_news":
            for e in queries[int(r["qid"])]["evidence_list"]:
                doc="news-"+fingerprint(e["url"])[:24]
                if e.get("fact"):
                    ext["multihop_news",r["qid"],doc].add(norm(e["fact"]))
    return ext


def audit(args):
    start=perf_counter()
    lock,original,corpus=source_rows(args)
    frozen,alternate=load(args.frozen),load(args.alternative)
    prior=load(args.prior)
    if (digest(frozen["rows"])!=frozen["rows_sha256"] or file_sha(args.alternative)!=frozen["alternative_fixture_sha256"]
        or file_sha(args.fixture)!=frozen["original_fixture_sha256"] or file_sha(args.head_lock)!=frozen["head_lock_sha256"]
        or digest(prior["rows"])!=prior["rows_sha256"] or prior["identity"]["lock_sha256"]!=file_sha(args.head_lock)):
        raise ValueError("Mismatched screening, inference or excerpt lineage")
    seen={keys(r):r for r in prior["rows"]}
    linked={keys(r) for r in prior["rows"] if r["slots"]["linked"]}
    needed={(r["domain"],r["qid"],d) for r in original if r["panel"].startswith("reteco") for d in r["base"][:3]}
    known=document_annotations(args.grounded_private,load(args.grounded_manifest),needed)
    external=external_spans(args,original)
    empty={EVENT:set(),TIME:set()}
    panels=defaultdict(list)
    labels={}
    for p in ARCHIVES:
        rows=[r for r in original if r["panel"]==p]
        meta=lock["manifests"][p]
        labels[p]=evaluation_labels(dict(panel=p,rows=rows,rows_sha256=digest(rows),**meta),
                                   argparse.Namespace(data_root=args.data_root if p.startswith("reteco")
                                                      else args.external,archive=args.archive))
    for r,s,f in zip(original,alternate["rows"],frozen["rows"],strict=True):
        q=keys(r)
        if q!=keys(s) or fixture_id(r)!=fixture_id(s) or fixture_id(r)!=fixture_id(seen[q]):
            raise ValueError("A displayed excerpt came from another roster")
        old,new=documents(r),documents(s)
        if [digest(s) for s in new]!=f["hashes"]:
            raise ValueError("Alternate excerpt changed after freezing")
        panel,domain,qid=q
        gold=labels[panel][domain,qid]
        _,_,scores,_=evidence(seen[q]["probabilities"])
        docs=[]
        for i,(d,first,second) in enumerate(zip(r["base"][:3],old,new,strict=True)):
            body=corpus[panel,domain][d]
            helpful=bool(i and d in gold and r["base"][0] not in gold)
            record=dict(docid=d,slot=i,gold=d in gold,helpful=helpful,changed=first!=second,
                        allowed=bool(i and seen[q]["slots"]["direct"]==i),
                        direct_margin=scores[i-1] if i else None,
                        helpful_gain=positive_gain(i,len(gold)) if helpful else 0.)
            if panel.startswith("reteco"):
                spans=known.get((domain,qid,d),empty)
                shown=visible(first,spans)
                new_view=visible(second,spans)
                both=bool(shown["event_strings_available"] and shown["time_strings_available"])
                possible=reachable_view(body,first,spans)
                state=("ungrounded" if not both else "same_excerpt" if shown["same_excerpt"]
                       else "split_across_excerpts" if shown["any_event"] and shown["any_time"]
                       else "reachable_by_alternate" if possible else "outside_allowed_grid")
                gaps={f"{k}_gap":min((m for s in parts(t) if (m:=near(spans[EVENT],spans[TIME],s)) is not None),
                                     default=None) for k,t in (("original",first),("alternative",second))}
                record.update(state=state,both_grounded=both,original=shown,alternative=new_view,
                              alternate_can_colocate=possible,**gaps)
            else:
                facts={k for k in external[panel,qid,d] if k}
                grounded={f for f in facts if literal(f,norm(body))}
                anchors={norm(match.group(0)) for f in facts for match in TIME_PATTERN.finditer(f)}
                available={a for a in anchors if literal(a,norm(body))}
                def hits(t, strings):
                    return any(literal(b,section) for section in map(norm,parts(t)) for b in strings)
                record.update(fact_grounded=bool(grounded),date_grounded=bool(available),
                              original_fact=hits(first,grounded),alternative_fact=hits(second,grounded),
                              original_date=hits(first,available),alternative_date=hits(second,available))
            docs.append(record)
        panels[panel].append(dict(domain=domain,qid=qid,quota=q in linked,documents=docs))
    summary={}
    for p,output in panels.items():
        if p.startswith("reteco"):
            summary[p]=native_summary(output)
        else:
            positive=[d for r in output for d in r["documents"] if d["gold"]]
            summary[p]=dict(questions=len(output),positives=len(positive),
                            counts={k:sum(d[k] for d in positive) for k in (
                                "fact_grounded","date_grounded","original_fact","alternative_fact",
                                "original_date","alternative_date")})
    save(args.output,dict(panels=summary,rows=dict(panels),source_sha256=file_sha(args.prior),
                          frozen_sha256=file_sha(args.frozen),grounded_sha256=file_sha(args.grounded_manifest),
                          cpu_seconds=perf_counter()-start,model_calls=0,prompt_tokens=0,gpu_seconds=0,paid_api_calls=0))
    print(summary,flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="mode",required=True)
    for mode,run,flags in (
        ("freeze",freeze,("alternative",)),
        ("audit",audit,("alternative","frozen","prior","grounded-private","grounded-manifest","external","data-root")),
    ):
        p=sub.add_parser(mode)
        for flag in ("archive","reader-work","head-lock","fixture",*flags,"output"):
            p.add_argument("--"+flag,type=Path,required=True)
        p.set_defaults(run=run)
    args=cli.parse_args()
    if args.output.exists() or (args.mode=="freeze" and args.alternative.exists()):
        cli.error("Use fresh output paths")
    args.run(args)


if __name__=="__main__":
    main()
