在独立工作目录下创建 matched 和 rankstudy 两个子目录，前者放修复后的三个分数文件及 corrected.json.gz，后者作为运行目录。先运行 rank.py、stats.py，再运行 fusion.py、fusion_stats.py。写入逐题文件要求新目录。
scores 按域、查询、条件、模型、方法保存。条件首位 E5，次位 BM25。0 全库前100，1 池内，2 只保留全库可见项并改用池内名次，3 可见项不变、缺失项用池内名次（可能并列，仅诊断）。fusion 的第三位指定最终融合的 E5。模型按 BGE、Qwen，方法按双路、三路、两阶段、BM25单换。固定 mxbai 前100，均重排15篇。
summary 前8行是四方法的宏平均。之后为两阶段减三路相对00的变化，E5和BM为两种切换顺序平均贡献。swap_local 是01单换减00单换，swap_vs_B和swap_B_dual为11单换减同条件三路和双路。best_vs_swap是01三路减00单换。
fusion_summary 比较单换的 E5 选文和融合。每行宏平均、95%区间、SciFact/NFCorpus/FiQA、BGE/Qwen。按问题配对，模型先平均，三域等权，10000次重抽。探索性分析，不代表跨域证明或实测加速。
