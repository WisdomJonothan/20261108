# 两种重排器的分歧与复核成本

用 b4654c1 的 scripts 和本地原始缓存，在空目录运行以下命令。原始分数与查询不入库。

```
python signals.py REPO
python restricted.py REPO PROBE_ROOT
python compare.py signals.json primary.json
python compare.py restricted.json external.json
```

主组 FiQA、NFCorpus、SciFact 使用 mxbai 前100。受限组为 Quora、NQ、DBpedia、Climate 各200题，初始池限于 BM25 前100。两组分开计算。固定 BM25 单换 15 篇。每题重放基础模型的 nDCG@10 与仓库排序函数一致。参考 JSON 的 keys 对应每个分数向量。域内逐题配对重抽一万次，域间等权。comparisons 各行为差值、95% 百分位下限和上限。探索性，未校正多重比较。

win 为 BGE 严格胜过 Qwen。只在这些题分解正向收益，其余题记零。shared_win 是共同进入前十的已标相关文档折扣变化，entry_win 是新入榜与掉榜的净贡献，二者之和等于知道标签选模型相对 Qwen 的增益。

prior 是标准化初检分加 E5 项。blend 与 sum_both 分别加两个标准化重排分的均值与总和。double_b 和 double_q 只加某个模型分的两倍。rrf 融合两个最终排名。bqK 先 BGE 评 15 篇，再 Qwen 只评前 K 篇，在该段内部用 prior 加两模型标准分均值重排。qbK 顺序相反。10only 用 prior 截取十篇再打分，10plus5 追加第二模型复核前五。篇次未换算成真实时延。模型的打分次数不同，均为缓存模拟。

主组共同正例名次变化贡献 0.014296，净进出贡献 0.003957。两组的 10+5 均未超过各自最强的基础单模型 15。受限组 NQ 两模型差距突出，需独立核对其文本及打分协议后才能归因。