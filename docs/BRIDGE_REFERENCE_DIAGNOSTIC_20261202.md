# Does resolving the intermediate reference recover the final evidence?

The independently assessed MuSiQue panels showed substantially lower retrieval of final-step paragraphs than bridge paragraphs. This explanatory intervention uses the 192 and 123 already assessed two/three-hop questions and the fixed 21,100-paragraph index. It measures a capability under privileged conditions; the operational competition system receives only the original question.

Compare the unchanged question, the annotated terminal-step question with all step references replaced by “the referenced entity”, and the exact same terminal question with those slots filled by the annotated predecessor answers. Use only explicit numbered references to earlier steps. A placebo fills slots with answers from another question in the same panel and hop stratum, matched first for slot count and then for total answer length, with deterministic hash ties. Require distinct normalized predecessor values and the same slot count. Also append the same true or placebo values to the original question to distinguish structured reference resolution from adding a few words. The two append arms have identical separators. Use the same full-transfer seed-431 query adapter in all arms. Do not add target answers to prompts. Flag any accidental occurrence of the full normalized gold final answer or alias in any constructed query; report the comparison with and without such rows. Report incompletely resolvable graphs and unmatched placebo rows explicitly.

Freeze all full-index top-100 rankings before evaluating final-paragraph hits. Primary diagnostic is final-step Recall@10 of resolved versus neutral wording, with resolved versus placebo and resolved versus the unmodified question as controls. Compare true versus placebo in both structured and appended conditions and report their difference of differences. Report final recall at 100 and complete-chain coverage as secondary outcomes. Bootstrap whole questions within hop count and show each panel separately. These are label-assisted diagnostic queries; their values do not count as external system scores or RETECO submissions. Only a positive effect against both neutral and placebo on both panels merits building a query-only predictor of intermediate references.

## 实测：补出中间指代，能找回多少末步证据

同一个 RETECO 查询适配器、同一份 21,100 段文档索引，只改送入检索器的文字。下面两组 MuSiQue 题均已用于此前的候选实验，本次属于机制复核。在「原问」以外的分支中，研究者使用了人工标注的步骤模板或前序答案。表中的分数衡量**末步支持段落出现在前十的比例**；每题有一个末步段落，各跳数等权。

| 查询文字 | 192 题 | 123 题 |
| --- | ---: | ---: |
| 原问 | 0.4948 | 0.5192 |
| 末步问题，把指代换成「所指的实体」 | 0.4062 | 0.3583 |
| 同一末步问题，填入同跳数另一题的前序答案 | 0.3281 | 0.3114 |
| 同一末步问题，填入本题真实前序答案 | **0.9010** | **0.9511** |
| 原问附上另一题的前序答案 | 0.4323 | 0.4893 |
| 原问附上本题真实前序答案 | 0.8698 | 0.8626 |

相对中性占位词，真值填充的配对增量为 +0.4948 [0.4219, 0.5677] 和 +0.5928 [0.4971, 0.6814]。相对同长度优先匹配的错配词，增量为 +0.5729 [0.5000, 0.6458] 和 +0.6397 [0.5524, 0.7225]。在任一提示文本中碰巧出现最终答案或其别名的题分别有 7 和 9 道。去掉它们之后，填真值组的末步召回仍为 0.8975 和 0.9474。全部 315 题都能从标注依赖关系构建对照。

只检索末步的代价也可以直接测量。两组原问的前十完整证据链覆盖率为 0.2969、0.2917；使用消歧后的末步问句，分别降至 0.2135、0.2109。保留原问并附上同样的真值则达到 **0.6042、0.5927**。这组干预把后续方法的目标具体化了：从初检证据概括所指实体，同时保留原问题寻找其他步骤的能力。[冻结的文档 ID](../results/analysis/bridge_reference_predictions_20261202.json.gz) · [全部指标、答案排除及区间](../results/analysis/bridge_reference_diagnostic_20261202.json.gz)

每种干预每题 1 次检索编码，无生成、无 API 调用。五种干预合计编码 1,575 个查询输入、39,958 个有效 token（含前缀）、59,402 个填充后 token，99 个前向批。RTX 4060 Laptop 的适配器前向用时 8.14 秒，显存峰值张量 679 MiB、保留 710 MiB；CPU 全库搜索与汇总 16.30 秒。每个查询变体约 0.0155 秒、64.4 个/秒，单变体每千题约 0.00144 GPU 小时及 0.00287 CPU 设备小时；同时跑五种干预需乘五。原问复用归档排名，模型启动 31.62 秒，剖析脚本附带的冻结模型对照另耗 12.31 秒。下一项实验用可运行的模型从原问与首轮文档生成续问，再实测完整证据链；本文表内的真值收益仅用于机制诊断。
