# RETECO M2 修复与排名来源实验

基于 d7245aa。沿用 scripts/run_phase4.py 的 --skip-fit 修复入口，输出目录命名为 matched。三份服务器原始分数不入库。SciFact、NFCorpus 仅取正文，以匹配原有 BM25 分数。FiQA 沿用标题与正文。历史缓存修复后逐题验证通过 122476 项。matched/summary.txt 的前八行每两行分别为旧和新，列依次为双路、三路、两阶段。后续差值针对两阶段减三路，末行为两阶段 B-A。

在独立的 matched 工作目录中运行本仓库 studies/m2/matched/stats.py。另建同级 rankstudy 工作目录，按 rankstudy/README.txt 中顺序运行仓库内脚本。需要完整原始报告、官方 qrels 和已修复分数，按 docs/PHASE4_AUDIT.md 配置环境。保留源脚本在仓库中的相对位置。

在固定 mxbai 前100、仅重排15篇的条件下，全库 E5 配池内 BM25 单换为 0.560061，全库两路排名单换为 0.560117。池内 BM25 仍使用全库词频统计。域内配对、域间等权的探索性结果不能证明加速或等效。归档分数来自本地 CPU，未在服务器复跑。