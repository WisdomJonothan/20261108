# 查询文本能否预测重排收益
沿用 studies/screen 的 expanded.npz，在独立目录运行 python prepare.py RETECO_ROOT，随后运行 python lexical.py 和 python sensitivity.py。需要本地原始查询和检索缓存。prepare 验证数据集顺序及两种单换的逐题得分，生成的查询文件只留本地。

model 固定单换选 BGE 或 Qwen，joint 同时选择四种筛选器与两种模型。mean 和 by_domain 七列依次为固定单换 Qwen、训练折最佳固定动作、统计特征、64 维 LSA、统计加 LSA、TF-IDF、统计加 TF-IDF。intervals 前六列为第 2 至 7 列减第一列，末两列为第 5 和 7 列各减第 3 列。域内重抽 10000 次，域间等权，固定预测，未校正多重比较或训练不确定性。词表、降维、特征标准化与岭回归均在训练折拟合。

within 使用域内五折并移除与测试题共享正例或文本的训练题。NFCorpus 仅剩 29 至 51 道训练题，另附普通五折敏感性分析。transfer 留一数据集。仅考察词项与潜在语义分析，未完成预训练向量评估。探索性分析，不能推断部署成本和新领域泛化。