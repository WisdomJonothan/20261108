# 仓库文件核查与整理记录：2026-12-01

统计基准为整理前提交 `8e15b3c67f408ce029efb8466a81197b197944fc`。本轮保留既有实验文件，补齐本地历史材料并新增导航。

## 文件规模

该提交共 **3,370 个文件**，Git 中未压缩内容共 **976,004,913 字节**。Windows 工作副本因换行格式不同约为 977 MB。这里不把 Git 压缩体积、工作副本体积和本地模型/语料体积相加。

| 目录 | 文件数 | 提交内容字节数 |
| --- | ---: | ---: |
| `.gitignore` | 1 | 244 |
| `README.md` | 1 | 85,526 |
| `configs` | 2 | 6,071 |
| `docs` | 123 | 1,273,940 |
| `ops` | 41 | 77,017 |
| `paper` | 9 | 582,342 |
| `plots` | 2 | 179,917 |
| `requirements.txt` | 1 | 412 |
| `results` | 1845 | 433,993,972 |
| `reteco_server` | 113 | 267,795 |
| `retic` | 1 | 0 |
| `runs` | 800 | 536,544,076 |
| `scripts` | 431 | 2,993,601 |

## 完全相同的文件

按 Git blob 核查，共 **31 组**完全相同的内容，在工作副本额外占用约 **634,341 字节**。Git 本身已共享同一 blob；删一个路径不会直接缩小既有历史。

多数重复项是不同实验名保留的同一排序，或不同复现实验引用的同一缓存。它们保留实验身份与旧命令，继续保留。完整路径如下。

| 相同内容的路径 | 单份字节 | 处理 |
| --- | ---: | --- |
| `runs/rerank_lx_ep2_politics_val.trec`<br>`runs/rerank_lx_possum_politics_val.trec` | 29,480 | Identical run outputs under distinct experiment names; retain provenance paths |
| `runs/rerank_cx_ep1_politics_val.trec`<br>`runs/rerank_cx_qv_politics_val.trec` | 29,379 | Identical run outputs under distinct experiment names; retain provenance paths |
| `runs/rerank_lx_ep2_genealogy_val.trec`<br>`runs/rerank_lx_possum_genealogy_val.trec` | 28,852 | Identical run outputs under distinct experiment names; retain provenance paths |
| `runs/rerank_cx_ep1_genealogy_val.trec`<br>`runs/rerank_cx_qv_genealogy_val.trec` | 28,755 | Identical run outputs under distinct experiment names; retain provenance paths |
| `runs/rerank_lx_ep2_economics_val.trec`<br>`runs/rerank_lx_possum_economics_val.trec` | 27,985 | Identical run outputs under distinct experiment names; retain provenance paths |
| `runs/rerank_cx_ep1_economics_val.trec`<br>`runs/rerank_cx_qv_economics_val.trec` | 27,956 | Identical run outputs under distinct experiment names; retain provenance paths |
| `runs/rerank_lx_ep2_travel_val.trec`<br>`runs/rerank_lx_possum_travel_val.trec` | 27,367 | Identical run outputs under distinct experiment names; retain provenance paths |
| `runs/rerank_cx_ep1_travel_val.trec`<br>`runs/rerank_cx_qv_travel_val.trec` | 27,294 | Identical run outputs under distinct experiment names; retain provenance paths |
| `runs/rerank_lx_ep2_hsm_val.trec`<br>`runs/rerank_lx_possum_hsm_val.trec` | 27,208 | Identical run outputs under distinct experiment names; retain provenance paths |
| `runs/rerank_cx_ep1_hsm_val.trec`<br>`runs/rerank_cx_qv_hsm_val.trec` | 27,173 | Identical run outputs under distinct experiment names; retain provenance paths |
| `runs/rerank_lx_ep2_bitcoin_val.trec`<br>`runs/rerank_lx_possum_bitcoin_val.trec` | 27,162 | Identical run outputs under distinct experiment names; retain provenance paths |
| `runs/rerank_cx_ep1_bitcoin_val.trec`<br>`runs/rerank_cx_qv_bitcoin_val.trec` | 27,065 | Identical run outputs under distinct experiment names; retain provenance paths |
| `runs/rerank_lx_ep2_monero_val.trec`<br>`runs/rerank_lx_possum_monero_val.trec` | 26,618 | Identical run outputs under distinct experiment names; retain provenance paths |
| `runs/rerank_cx_ep1_monero_val.trec`<br>`runs/rerank_cx_qv_monero_val.trec` | 26,596 | Identical run outputs under distinct experiment names; retain provenance paths |
| `runs/rerank_lx_ep2_history_val.trec`<br>`runs/rerank_lx_possum_history_val.trec` | 26,066 | Identical run outputs under distinct experiment names; retain provenance paths |
| `runs/rerank_lx_ep2_cardano_val.trec`<br>`runs/rerank_lx_possum_cardano_val.trec` | 26,058 | Identical run outputs under distinct experiment names; retain provenance paths |
| `runs/rerank_cx_ep1_history_val.trec`<br>`runs/rerank_cx_qv_history_val.trec` | 25,998 | Identical run outputs under distinct experiment names; retain provenance paths |
| `runs/rerank_cx_ep1_cardano_val.trec`<br>`runs/rerank_cx_qv_cardano_val.trec` | 25,949 | Identical run outputs under distinct experiment names; retain provenance paths |
| `runs/rerank_lx_ep2_workplace_val.trec`<br>`runs/rerank_lx_possum_workplace_val.trec` | 21,753 | Identical run outputs under distinct experiment names; retain provenance paths |
| `runs/rerank_cx_ep1_workplace_val.trec`<br>`runs/rerank_cx_qv_workplace_val.trec` | 21,726 | Identical run outputs under distinct experiment names; retain provenance paths |
| `runs/rerank_lx_ep2_law_val.trec`<br>`runs/rerank_lx_possum_law_val.trec` | 20,392 | Identical run outputs under distinct experiment names; retain provenance paths |
| `runs/rerank_cx_ep1_law_val.trec`<br>`runs/rerank_cx_qv_law_val.trec` | 20,293 | Identical run outputs under distinct experiment names; retain provenance paths |
| `runs/rerank_lx_ep2_quant_val.trec`<br>`runs/rerank_lx_possum_quant_val.trec` | 13,976 | Identical run outputs under distinct experiment names; retain provenance paths |
| `runs/rerank_cx_ep1_quant_val.trec`<br>`runs/rerank_cx_qv_quant_val.trec` | 13,931 | Identical run outputs under distinct experiment names; retain provenance paths |
| `results/audit/bc_run1.json`<br>`results/audit/bc_run2.json`<br>`results/replacement_v2/budget_cache_dev.json` | 6,003 | Shared result or cache snapshot; retain evidence paths |
| `runs/rerank_lx_ep2_iota_val.trec`<br>`runs/rerank_lx_possum_iota_val.trec` | 6,151 | Identical run outputs under distinct experiment names; retain provenance paths |
| `runs/rerank_cx_ep1_iota_val.trec`<br>`runs/rerank_cx_qv_iota_val.trec` | 6,142 | Identical run outputs under distinct experiment names; retain provenance paths |
| `results/aggregate_frozenrepro_dev.json`<br>`results/replacement_v2/aggregate_frozenrepro_dev.json` | 2,321 | Shared result or cache snapshot; retain evidence paths |
| `ops/keep_awake.ps1`<br>`scripts/keep_awake.ps1` | 1,525 | Utility or historical launcher copy; consolidate only with caller migration |
| `scripts/_train_sft_variant.sh.disabled`<br>`scripts/train_sft_variant.sh` | 1,164 | Utility or historical launcher copy; consolidate only with caller migration |
| `paper/main.out`<br>`retic` | 0 | Empty files; review each path separately |

## 可从当前目录清理的候选

本轮只列清单，原文件仍保留。论文源文件、PDF、评测日志和结果不在删除清单内。

| 路径 | 字节 | 判断依据 |
| --- | ---: | --- |
| `retic` | 0 | 零字节根目录占位文件，无既有字面引用 |
| `paper/main.aux` | 9,118 | LaTeX 可重建的编译副产物 |
| `paper/main.log` | 25,965 | LaTeX 可重建的编译副产物 |
| `paper/main.out` | 0 | LaTeX 可重建的编译副产物 |

其中 `paper/main.aux`、`paper/main.log`、`paper/main.out` 由 LaTeX 重建；`retic` 是零字节根目录文件，整理前文档、代码与配置中未找到字面引用。这四项合计约 35 KB。实验回放的 `results/test_replay/replay_20261110.log` 是验证证据，继续保留。

已增加仅针对论文编译副产物的忽略规则，避免后续继续积累；已有跟踪文件不因忽略规则自动移除。

## 本地材料同步

对 `D:/RETECO/{docs,scripts,ops,paper}` 逐文件比较，发现 118 个当时未在仓库同名路径下的文件。已补齐 **16 份有独立用途的历史材料**：2 份旧研究文档、8 个研究/审计脚本、4 个历史启动入口和 2 份论文历史版本。源文件内容与 SHA256 记录在[同步清单](../results/analysis/repository_sync_manifest_20261201.json)。旧文档放入 `docs/archive/`，历史启动入口与当前流程分开说明。

其余 102 个本地文件保持原位：67 份论文编译日志、15 张预览图、10 个论文修改脚本、9 份论文修改片段，以及一个一次性补丁脚本。它们没有加入公共工作流程。原根目录的 14 份同名但不同内容的文件也有比较记录；仓库中的维护版本保留，未用较旧副本覆盖。受忽略规则保护的语料、向量、权重与缓存继续留在本地。

原长篇首页逐字保存在 [README_HISTORY.md](../README_HISTORY.md)，其 SHA256 在同步清单中。新首页只承担项目状态与导航，不改变旧实验结论。

## 链接与验证

已检查 **882 个本地 Markdown 链接目标**；维护入口缺失目标数为 **0**。此检查覆盖本地相对路径，不访问网页或校验章节锚点。

已扫描 Markdown 中未发现缺失的本地路径。

研究数字继续由 `python scripts/check_claims.py` 核对。本轮整理不运行训练、不更换模型、不新增官方 dev/test 评测。

## 后续维护

12 月 3 日重查提交 `458d4fd`。Git 树有 4,063 个文件、4,031 个唯一 blob，文件内容合计 1,083,981,281 字节。逐 blob 复核仍是上表的 31 组相同内容，多路径对应的额外字节仍为 634,341。两个空文件仍是 `paper/main.out` 和 `retic`。这次检查的新增实验文件中，完全重复项为零。该树里以 `.pyc`、`.tmp`、`.partial` 或 `.safetensors` 结尾的文件数均为零。

新实验按“协议 → 预测锁定 → 结果 JSON → 完整报告 → 中文状态页”入库。使用[仓库导航](REPOSITORY_GUIDE.md)、[文档目录](README.md)和[结果说明](../results/README.md)查找材料。旧结果与旧稿件保持原路径；需要集中研究阅读时，从导航进入。

12 月 3 日再次核查提交 `0037077`。4,142 个文件、4,110 个唯一 Git blob，内容共 1,101,480,095 字节。完全相同内容仍为 31 组，额外副本共 634,341 字节。此后新增的机制分析与校准实验沿用独立记录，原文件全部保留。
