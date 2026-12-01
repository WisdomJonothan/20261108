"""Render the native retrieval-backbone comparison from its scored and profiled artifacts."""
import argparse
from collections import Counter
from pathlib import Path

from confirm_reference_scale import load


def report(analysis, output):
    primary=load(analysis/"qwen_embedding_native_20261201.json.gz")
    control=load(analysis/"qwen_time_word_native_20261202.json.gz")
    audit=load(analysis/"qwen_embedding_lengths_20261202.json.gz")
    assert primary["sha256"]==control["primary_sha256"]
    lines=["# 同一百篇候选上，更换向量检索模型有多大作用","",
           "保留原种子 431 检索器的每题前百，在 242 题（13 域）和 191 题（8 域）两个官方训练面板上比较五种排序。原适配检索器编码带 HTML 的原始问题，Qwen 编码去除 HTML 并归一化空白的问题，主表是底座与输入处理的联合比较。两个面板使用不同题源，各面板按领域等权。参赛系统完整流水线的官方 dev 成绩另行记录。"
           " [主实验协议](QWEN_EMBEDDING_COMPARATOR_PROTOCOL_20261201.md) · [删词对照协议](QWEN_TIME_WORD_CONTROL_20261202.md)","",
           "| 每题排序 | 242 nDCG@10 | 191 nDCG@10 | 242 Recall@10 | 191 Recall@10 |","| --- | ---: | ---: | ---: | ---: |"]
    def delta(x):
        l,h=x["ci95"]
        return f"{x['point']:+.5f} [{l:+.5f}, {h:+.5f}]"
    for arm,title in (("adapted","原适配检索器"),("generic","Qwen 通用指令"),("task","Qwen 任务指令"),
                      ("generic_fusion","原检索器 + Qwen 通用指令"),("task_fusion","原检索器 + Qwen 任务指令")):
        values=[primary["panels"][n][arm+"/"+m]["point"] for m in ("ndcg","recall") for n in ("242","191")]
        lines.append("| "+title+" | "+" | ".join(f"{x:.5f}" for x in values)+" |")
    lines.extend(["","融合在每题相同候选上分别标准化两路余弦分数，再等权相加。下表给出配对差值，以及在每域内重采样题源所得的 95% 区间。","","| nDCG@10 差值 | 242 题 | 191 题 |","| --- | ---: | ---: |"])
    for tag,title in (("adapted","任务指令融合减原检索器"),("generic_fusion","任务指令融合减通用指令融合")):
        lines.append("| "+title+" | "+" | ".join(delta(primary["panels"][n]["task_fusion_minus_"+tag+"/ndcg"]) for n in ("242","191"))+" |")
    for arm,title in (("fusion","在融合中给通用条件加上 time"),("cosine","在单模型排序中给通用条件加上 time")):
        lines.append("| "+title+" | "+" | ".join(delta(control["panels"][n][arm+"/ndcg"]) for n in ("242","191"))+" |")
    for n in ("242","191"):
        c=control["changes"][n]
        lines.append(f"\n在 {n} 题上，加回 time 后，融合前十有 {c['fusion/ordering']} 题改变了顺序或成员，其中 {c['fusion/membership']} 题改变了成员。对应 Recall@10 配对变化为 {delta(control['panels'][n]['fusion/recall'])}。")
        uncapped=control["panels"][n]["fusion/complete_query_ndcg"]
        lines.append(f"两种指令都能容纳完整题面的 {uncapped['n']} 题覆盖 {uncapped['domains']} 域，在这些题上融合 nDCG@10 差值为 {delta(uncapped)}。")
    loo=primary["panels"]["242"]["task_fusion_minus_adapted/ndcg"]["leave_one_domain_range"]
    decision="达到" if primary["eligible"] else "未达到"
    lines.extend(["",f"逐一去掉 242 题面板中的一个领域，任务指令融合较原排序的 nDCG@10 差值区间为 [{loo[0]:+.5f}, {loo[1]:+.5f}]。结果{decision}预设的全库扩展门槛。","","## 推理与建库开销",""])
    def sum_parts(parts):
        s=Counter()
        for part in parts:
            for k,v in part.items():
                if k.startswith("peak_"):
                    s[k]=max(s[k],v)
                else:
                    s[k]+=v
        return s
    profiles=list(primary["profiles"].values())
    doc=sum_parts(m["documents"] for m in profiles)
    lines.append(f"{primary['gpu']} 为两个指令共用的 {doc['inputs']:,} 篇候选建立向量，处理 {doc['tokens']:,} 个有效 token、{doc['padded_tokens']:,} 个含填充 token，共 {doc['batches']:,} 次批前向，计 {doc['seconds']:.1f} 秒（{doc['seconds']/3600:.3f} 设备小时）。峰值张量显存为 {doc['peak_allocated_mib']:.0f} MiB，分配器保留峰值 {doc['peak_reserved_mib']:.0f} MiB。此处测量覆盖两个面板的候选文档。")
    lines.extend(["","下表按文档向量已缓存时的在线成本统计，每题编码一个查询，API 调用和生成 token 均为零。批吞吐是本机运行的摊销值。","",
                  "| 查询指令 | 批前向总数 / 每题 | 有效 / 含填充 token 每题 | 编码 / 扫描融合 秒每题 | 合计题/秒 | 编码 GPU 小时/千题 | 峰值张量 / 保留 MiB |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for arm,title,src in (("generic","通用",primary),("task","任务",primary),("without_time","删词",control)):
        ps=list(src["profiles"].values())
        q=sum_parts(v["queries"][arm] for v in ps)
        scan=sum(v["common_scan_seconds"]+v["fusion_scan_seconds"][arm] for v in ps)
        count=q["inputs"]
        if arm!="without_time":
            assert q["tokens"]==sum(v["queries"][arm]["encoded_tokens"] for v in audit["profiles"].values())
        lines.append(f"| {title} | {q['batches']} / {q['batches']/count:.3f} | {q['tokens']/count:.1f} / {q['padded_tokens']/count:.1f} | {q['seconds']/count:.4f} / {scan/count:.4f} | {count/(q['seconds']+scan):.2f} | {q['seconds']/count/3.6:.5f} | {q['peak_allocated_mib']:.0f} / {q['peak_reserved_mib']:.0f} |")
    stats=audit["profiles"]
    truncated={k:sum(v["documents"][k]["truncated"] for v in stats.values()) for k in ("qwen","mxbai")}
    joint=sum_parts(v["joint_truncation"] for v in stats.values())
    assert doc["tokens"]==sum(v["documents"]["qwen"]["encoded_tokens"] for v in stats.values())
    lines.extend(["",f"原始候选获取与既有索引另计。扫描耗时包含加载当前百篇的已缓存向量、重建原分数与等权融合。按每 GPU 小时 P 元折算，表中每千题的 GPU 小时数乘以 P 即为在线查询编码费用。模型装载用时 {primary['setup_seconds']:.1f} 秒。","",
                  f"同为 512 token 上限，Qwen 对 {truncated['qwen']:,} 篇文档发生截断，mxbai 为 {truncated['mxbai']:,} 篇，两者共同截断 {joint['mxbai=1,qwen=1']:,} 篇。两套分词器逐篇的截断状态有 {joint['mxbai=1,qwen=0']+joint['mxbai=0,qwen=1']:,} 篇不同。",
                  "", "[主结果](../results/analysis/qwen_embedding_native_20261201.json.gz) · [删词配对结果](../results/analysis/qwen_time_word_native_20261202.json.gz) · [逐域分词核对](../results/analysis/qwen_embedding_lengths_20261202.json.gz)",""])
    surface_path=analysis/"qwen_query_surface_20261202.json.gz"
    if surface_path.exists():
        s=load(surface_path)
        assert s["primary_sha256"]==primary["sha256"]
        lines.extend(["## 输入对齐的交叉复核","",
                      "在主表完成后，两个底座分别以同一份原始 HTML 和同一份清洗题面重跑，沿用相同文档向量、候选池和融合公式。两个排域适配器均在原生批次上重新编码。原始候选池来自保留 HTML 的适配器。这项比较检验固定池内的排序。 [复核协议](QWEN_QUERY_SURFACE_PROTOCOL_20261202.md) · [完整配对结果](../results/analysis/qwen_query_surface_20261202.json.gz)","",
                      "| 输入和方法 | 242 nDCG@10 | 191 nDCG@10 | 242 Recall@10 | 191 Recall@10 |",
                      "| --- | ---: | ---: | ---: | ---: |"])
        for surface,st in (("raw","原始"),("clean","清洗")):
            for arm,name in (("adapted","适配检索器"),("generic","Qwen 通用"),("task","Qwen 任务"),
                             ("generic_fusion","通用融合"),("task_fusion","任务融合")):
                vals=[s["panels"][n][surface+"/"+arm+"/"+m]["point"] for m in ("ndcg","recall") for n in ("242","191")]
                lines.append("| "+st+" "+name+" | "+" | ".join(f"{v:.5f}" for v in vals)+" |")
        for surface,st in (("raw","原始"),("clean","清洗")):
            vals=[delta(s["panels"][n][surface+"/task_fusion_minus_adapted/ndcg"]) for n in ("242","191")]
            lines.append("\n"+st+"输入上，任务融合相对同输入适配器的 nDCG@10 差值依次为 "+"、".join(vals)+"。")
        audit=s["adapter_audit"]
        folds=list(audit["profiles"].values())
        exact=sum(x["bitwise_queries"] for x in folds)
        n=sum(x["n"] for x in folds)
        agreeing=s["replayed_top10_matches"]["adapted"]
        lines.append(f"\n种子 431 的原始向量在 RTX 3090 上生成，本次在 RTX 4060 Laptop 上按原来的批次回放。两次均使用 bfloat16。原始适配向量回放有 {exact}/{n} 条逐位一致，最小向量余弦 {min(x['min_cosine'] for x in folds):.8f}，最大坐标绝对差 {max(x['max_component_error'] for x in folds):.7f}。回放与存档适配器有 {agreeing}/433 条前十顺序完全一致。交叉表对原始和清洗问题均采用本次重算的适配向量。")
        lines.extend(["","| 额外复核编码 | 题文输入 / 批数 | 有效 / 填充后 token | 秒 / 每千题 GPU 小时 | 峰值张量 / 保留 MiB |",
                      "| --- | ---: | ---: | ---: | ---: |"])
        for surf,st in (("raw","原始"),("clean","清洗")):
            a=sum_parts(x[surf] for x in folds)
            lines.append(f"| {st}适配器 | {a['model_inputs']} / {a['forward_batches']} | {a['input_tokens']:,} / {a['padded_tokens']:,} | {a['seconds']:.2f} / {a['seconds']/a['model_inputs']/3.6:.5f} | {a['peak_allocated_mib']:.0f} / {a['peak_reserved_mib']:.0f} |")
            for arm,name in (("generic","通用"),("task","任务")):
                q=sum_parts(x["queries"][arm] for x in s[surf+"_profiles"].values())
                lines.append(f"| {st} Qwen {name} | {q['inputs']} / {q['batches']} | {q['tokens']:,} / {q['padded_tokens']:,} | {q['seconds']:.2f} / {q['seconds']/q['inputs']/3.6:.5f} | {q['peak_allocated_mib']:.0f} / {q['peak_reserved_mib']:.0f} |")
        lines.append("\n原生批次共含 883 道训练题，表中 433 道为目标面板。查询在线部署时每个编码器各接收一道问题，文档编码复用同一份已建索引。\n")
    lines.extend(["## 复算与核对","","公开存档含逐题排名和数据指纹。训练数据的官方 qrels 用于计算上述分数。"
                  " [主排名](../results/analysis/qwen_embedding_predictions_20261202.json.gz) · [删词排名](../results/analysis/qwen_time_word_predictions_20261202.json.gz) · [输入对齐后的原始排名](../results/analysis/qwen_matched_raw_predictions_20261202.json.gz) · [输入对齐后的清洗排名](../results/analysis/qwen_matched_clean_predictions_20261202.json.gz) · [存档适配器上的原始排名](../results/analysis/qwen_matched_archived_raw_predictions_20261202.json.gz)","",
                  "从公开数值重建本页可运行以下命令。","","```text",
                  "python scripts/report_qwen_embedding_comparator.py --analysis results/analysis --output docs/QWEN_EMBEDDING_RESULTS_20261202.md","```",""])
    output.write_text("\n".join(lines), encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    a=parser.parse_args()
    report(a.analysis,a.output)
