# Independent temporal transfer on ChronoQA

ChronoQA provides Chinese news questions, their reference dates, and the URLs of supporting news articles. The independent release and its language add a direct test of a specific temporal operation. A question containing “去年” can refer to several different calendar years across the collection. Its actual reference date resolves which year the writer meant. [Dataset paper](https://www.nature.com/articles/s41597-025-06098-y) · [Publisher data archive](https://doi.org/10.5281/zenodo.17163857)

Select every distinct original question/reference-date pair containing exactly one of 前年、去年、今年、明年、后年, with a valid date. Freeze in release order before accessing support URLs or answers. Only original question and reference date enter inference. Construct four query texts: original; replace the deictic year with its resolved calendar year; the same replacement shifted by one year forward/backward using a fixed question hash; append the correct calendar year to the intact original question. Keep Chinese wording and preserve suffixes such as 年初. The wrong-year arm measures sensitivity against the **original** judgments. It supplies no hypothetical relevance labels.

Search all URL-distinct news articles from the released original corpus. Use title and news text for model input; exclude generated summaries, triples, answers, IDs, dates from filenames and judgment fields. Collapse identical URLs deterministically, choosing the longest nonempty body with release order breaking ties. Store absolute URLs as private document identifiers, publish hashed IDs. For source URLs that identify the same article after normalizing the hostname case, protocol and tracking fragment, apply the same normalization to both rankings and judgments. Report link coverage over the entire reserved cohort, and both answers with and without reachable published evidence; give every query with published URLs an evaluation denominator including absent articles.

Run the project's fixed mxbai encoder and native fine-tuned BGE on the original Chinese text. Encode all articles once. The primary controlled comparison keeps the original query's dense top 100 and scores all four wordings with BGE, each combined 1:1 after querywise standardization with the same dense scores. Report article-level nDCG@10 and whether all cited articles enter the first ten, separately for multi-article and single-article items. Also report full-corpus dense-only retrieval for all four forms. The controlled comparison asks whether binding the year to the correct clause outperforms both the intact wording and appending an isolated correct year. Inspect the wrong-year control for direction, with paired query and shared-source sensitivity. An observed external improvement remains a cross-language transfer result. This study uses calendar metadata provided by ChronoQA. Substitution on RETECO would require an actual anchor supplied in the query.

Track real calls, nonpadding and padded tokens, per-stage clocks, memory, throughput, corpus-build costs and per-thousand estimates. No external examples feed training. No official competition dev labels participate. Publish all fixed comparisons. Raw article and question text remain in the private work area.


The publisher's 294,696 nonempty article records yield 292,673 distinct normalized URLs. The raw archive MD5 matches the Zenodo record. The 230 frozen questions contain 115 instances of 去年, 102 of 今年, ten of 前年, and three of 明年. Resolved calendar years range from 2022 to 2025. The project checkpoint encoded the complete corpus. [Query and reference-date lock](../results/analysis/chronoqa_year_query_lock_20261203.json) · [Grading and URL coverage rules](../scripts/grade_chronoqa_years.py)

## 结果

230 道题都有发布方证据链接，且所有链接都能在索引中匹配。228 道只有一篇证据，2 道需要两篇。结果因此主要反映时间改写对单篇新闻检索的影响。发布全部四套预测之后才评分。独立 trec_eval 实现复核了 3,680 个题目级 nDCG 和召回指标，最大误差为零。 [冻结预测](../results/analysis/chronoqa_year_rankings_20261203.json.gz) · [逐题评分](../results/analysis/chronoqa_year_results_20261203.json.gz) · [独立核对](../results/analysis/chronoqa_year_verification_20261203.json)

| 题面输入 | 全库 dense nDCG@10 | Dense Recall@100 | 固定前百融合 nDCG@10 | 固定前百找全数 |
|---|---:|---:|---:|---:|
| 原题 | .06520 | .23043 | .17474 | 52/230 |
| 原位置替换为真实年份 | .05566 | .17826 | .17499 | 52/230 |
| 原位置替换为偏移一年 | .03914 | .20000 | .17403 | 53/230 |
| 在原题末尾加真实年份 | .05562 | .17826 | .17364 | 52/230 |

**解析出的真年份对 dense 有方向性影响，但原题的召回更高。** 全库 dense 上，真年份相对错年份增加 .01652 nDCG，配对 95% 区间 [.00084, .03403]，同时校正区间 [−.00787, .04092]。这组对照新增 9 篇进入前十的标注文章、移出 3 篇。与原题相比，真年份前百召回降 5.22 个百分点。固定前百时，真年份相对原题的融合 nDCG 仅增加 .00025 [−.00635, .00791]；相对末尾添加正确年份增加 .00135 [−.00359, .00649]。真年份在 178 题上改变了融合前十的成员，但只有一篇标注文章进入、一篇移出。改写具有明显的排序扰动，落到已标注证据上的净收益很小。选择完整语料进行测试也揭示了固定池结果遗漏的召回变化。 [名次与正例流向](../results/analysis/chronoqa_year_verification_20261203.json)

**实际成本。** RTX 3090 一次性编码 292,673 篇，18,293 次前向、1.373 亿有效 token、3,671 秒，保留显存峰值 938 MiB。四种题面共 920 次查询编码，平均 33.91 token、14.07 毫秒/次，另计全库 CPU 搜索平均 24.87 毫秒/次。每个题面重排约 624.49 个题文窗口和 19.97 个 BGE 批次。解析年份这一分支的 BGE 输入平均约 159,546 token，语料驻留后的平均请求耗时 3.477 秒，吞吐 0.288 题/秒，折合约 0.966 个设备小时/千题，包含主机侧窗口准备。BGE 保留显存峰值 1,858 MiB。四个研究对照合计约 79.9 个 BGE 批次/题，消费 1.472 亿输入 token。以上流程的生成 token 和付费 API 调用均为零。以 GPU 每小时价格 p 计，按常驻请求时长估算，单个年份分支 BGE 加查询编码约 0.97p/千题，语料编码单独计费。 [模型与各阶段时钟](../results/analysis/chronoqa_year_rankings_20261203.json.gz)
