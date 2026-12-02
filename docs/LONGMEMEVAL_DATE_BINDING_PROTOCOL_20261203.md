# Does binding a timestamp to its own passage help a frozen retrieval system?

LongMemEval-S is an independently authored ICLR 2025 benchmark of timestamped conversation histories. Each question has its own searchable sessions and session-level evidence labels. We use the publishers' cleaned small release at revision `98d7416c24c778c2fee6e6f3006e7a073259d48f`. Its 277,383,467-byte source has SHA-256 `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`. Score every question whose published type is `temporal-reasoning`. Follow the source reporting rules for abstention and user evidence at grading. Session retrieval on this collection has its own table. [Research paper](https://openreview.net/forum?id=wIonk5yTDq) · [Publisher data](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/tree/98d7416c24c778c2fee6e6f3006e7a073259d48f) · [Original retrieval implementation](https://github.com/xiaowu0162/LongMemEval/tree/9e0b455f4ef0e2ab8f2e582289761153549043fc/src/retrieval)

Build each session from its user turns, in source order, as in the official session-level retriever. Model inputs contain the question and its published asking date. Session IDs, answer fields and evidence flags stay out of model inputs. Rank the entire personal history with the project's frozen mxbai encoder, document length 512, masked mean pooling and the native dense query prefix. Retain up to 100 sessions per question and keep their dense scores fixed. Use a hash of question ID and session index for ties. Record the maximum number of sessions and candidate completeness. Keep all histories and outputs outside competition training.

Run the paper's RETECO-tuned BGE on identical 250-token windows, stride 192, with maximum logit per session. Test three presentations of the same windows. The first contains the original text alone. The second prepends the actual session timestamp to every window. The third uses precisely the same template with a timestamp belonging to a different session from that question. Assign timestamps by sorting candidate positions by a fixed SHA-256 salt and rotating the list one place. The distribution of assigned dates across sessions is identical; repeated timestamps can yield some unchanged assignments, which will be counted. Append the asking date to every query in every arm. Freeze both CE-only and equal-weight within-question z-score fusion rankings. Use a fourth descriptive recency-only ranking to locate the role of chronology.

The primary comparison is actual-date fusion minus reassigned-date fusion on the publisher's session Recall-all@5. Report the underlying four counts for both finding all supporting sessions, either one doing so, and neither. Prespecified secondary comparisons are actual date minus omitted date, session nDCG@10 under both the publisher's discount and the conventional RETECO discount, Recall-any@5, document recall@5, and CE-only results. Use paired resampling across eligible questions and a sensitivity analysis clustering questions with shared judged-positive session text. Track whether every relevant session made the first-stage pool. Keep the corpus, checkpoint, windows, normalization and original question fixed across arms. Freeze all question rankings before opening labels. The official paper already studies temporal query expansion; this test changes the association of dates to evidence while preserving the multiset of available candidate timestamps. Positive evidence would concern the value of that association on session retrieval.

Report both model calls and token counts, original and padded lengths, average query latency, GPU memory, throughput, indexing cost and GPU-hours per thousand. Repeated access to a date is part of the intervention. A document with many windows will expose its date more often. No parameter is chosen from the LongMemEval results or RETECO dev.

## 独立实验结果

**给每段会话配上它自己的日期，融合系统在 127 道可评分时间题里，有 116 道在前五找全证据。** 同样的日期分配给其他会话后是 113 道，省略会话日期是 112 道。真实日期与错配日期两种设置都成功的有 113 道，都失败的有 11 道；3 道只在日期正确时成功，反方向为 0。预先指定的差值是 **+2.36 个百分点**，按题配对重采样的 95% 区间为 [0.00, +5.51]，按共享证据会话聚类为 [0.00, +5.43]。三个发生变化的判断对应双侧精确符号检验 *p* = 0.25。可复核的发现落在这三道题和这一组日期错配上。 [评分前发布的全部排序](https://github.com/WisdomJonothan/20261108/commit/fe6ebe1d61af038146e197a9737fb384fbd335e3) · [逐题结果、配对区间和成本](../results/analysis/longmemeval_date_results_20261203.json.gz)

| 排序输入 | 前五找全证据 | 发布方 nDCG@10 | 常规 nDCG@10 |
| --- | ---: | ---: | ---: |
| 仅按会话日期从近到远 | .08661 | .18732 | .18092 |
| 原项目 dense | .84252 | .85197 | .85050 |
| 微调 CE，省略日期 | .88976 | .89842 | .87420 |
| 微调 CE，真实日期 | .86614 | .88627 | .88028 |
| 微调 CE，错配日期 | .86614 | .88174 | .87561 |
| dense + CE，省略日期 | .88189 | .91419 | .89963 |
| dense + CE，真实日期 | **.91339** | **.92789** | **.89982** |
| dense + CE，错配日期 | .88976 | .92216 | .89688 |

把输入日期和排序方式分开后，可以看到两种评价关心的差异。单看 CE，用真实日期和错配日期时，前五找全率都为 .86614。加入同一组 dense 分数后，真实日期组排第一。真实日期相对省略日期的常规 nDCG@10 仅增加 .00019，而前五找全率增加 .03150。论文可以据此明确区分“把所需证据全部收进前五”和“把相关文档整体往前排”。发布方实现给前两位相同的折扣，所以表中保留两套 nDCG 定义以便复核。 [发布方评分函数](https://github.com/xiaowu0162/LongMemEval/blob/9e0b455f4ef0e2ab8f2e582289761153549043fc/src/retrieval/eval_utils.py)

133 题全部经过推理，按发布方规则在评估时排除 6 道弃答题，127 题所需会话都在候选里。6,312 个会话位置对应 5,803 篇不同的用户文本，每题最多 61 个候选；错配后仍保留原时间戳的位置有 2 个。两题各有一对重复的非证据会话 ID，评分沿用原始候选位置。发布方代码按用户侧证据修正会话 ID，20 题的可评证据集合与直接读取顶层答案 ID 字段有差异。主表逐题调用固定版本的官方函数。 [本项目评分器](../scripts/grade_longmemeval_date_binding.py)

**实测成本。** RTX 3090 上，真实日期融合每题做 1 次 dense 查询编码、平均 6.08 次 CE 批前向，处理 89.50 个题文窗口。每题 dense 和 CE 分别使用 46.70 和 21,563 个非填充模型输入 token；LLM prompt、生成 token 和付费 API 请求均为零。模型驻留时，每题从查询编码到排序约 0.574 秒，第 95 百分位 0.740 秒，吞吐量 1.743 题/秒，每千题约 0.1594 GPU 小时。在每小时单价 *p* 下，对应 0.1594 × *p*。CE 峰值分配/保留显存为 1,218/1,504 MiB。首次为 5,803 篇不同会话建库另耗 51.47 秒、726 个批次和 1,461,448 个真实输入 token。全部三组实验的推理进程共 272.96 秒。该表报告 LongMemEval 的会话检索结果，RETECO 参赛 dev 分数见单独的官方表。 [全部排名与硬件计数](../results/analysis/longmemeval_date_rankings_20261203.json.gz)

### 三道改变结果的题，究竟找回了什么

将 133 道外部原问与全部 1,211 道 RETECO 训练题做标准化全文及项目既定的长题词片段匹配，命中数为零。将 5,803 篇不同会话文本与原生正例或微调拟合候选里 19,776 个文档 ID 对应的文本比较，标准化全文命中数也为零。该检查针对可识别的训练素材复用。 [文本重合核对](../results/analysis/longmemeval_date_native_overlap_20261203.json.gz)

逐条审阅了主比较中所有产生不同判断的问题。括号为同一份会话在“错配日期 → 真实日期”下的名次。

- **按时间排列三场体育活动**（`gpt4_e061b84f`）。另外两场始终在前二。有日期的 5 公里跑步会话从第 7 位升至第 3 位，三场赛事的记录首次都在前五。只用 dense 时这篇排第 19。
- **一周前参加了亲属的什么活动**（`gpt4_4929293b`）。6 月 22 日提问，6 月 15 日会话提及担任表亲婚礼的伴娘（7 → 5）。该会话足以解释发布方用户证据指标的变化。按顶层答案列表要求的全部会话评分，两种设置都未找全。
- **五天前参加了什么社交媒体活动**（`gpt4_68e94288`）。3 月 20 日提问，3 月 15 日包含正确平板支撑挑战名称的会话在两种设置下都排第 1。发布方的用户证据标记落在另一篇 3 月 10 日谈素食食谱的会话上（6 → 4）。这道题的指标涨分来自食谱会话进入前五，模型原本就找到了能回答问题的那篇。

事后用数据文件顶层答案会话列表重算全部 127 题，真实/错配/省略日期的找全数变为 111/108/106。真实相对错配仍然净增 3 题，但贡献增量的题目发生了变化。两套统计都按原始排序计算。这次逐例核验支持体育活动题上的多证据找回，也解释了为什么三道指标变化需要分别解读。 [全部有分歧的题、对应会话与名次](../results/analysis/longmemeval_target_sensitivity_20261203.json.gz) · [复核脚本](../scripts/audit_longmemeval_session_targets.py)
