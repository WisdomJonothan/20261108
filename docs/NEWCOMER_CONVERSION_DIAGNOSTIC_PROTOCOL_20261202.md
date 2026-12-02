# Diagnose candidate novelty versus rank conversion

The native expansion experiment is complete and its two primary gates failed. Only ten newcomer documents reach the top ten across 433 questions. Before training another reranker, determine whether this reflects few relevant newcomers or failure to promote useful ones.

Use the already frozen complete original and expanded rankings on native panels 242/191, external MuSiQue panels 192/123, and the fresh 128-question confirmation. This is post-result exploratory diagnosis, not another independent confirmation. Keep all panels separate. Access relevance labels only in the diagnostic scorer. Do not change predictions, select a threshold or tune a policy using its output.

1. Count relevant newcomers, relevant departed documents and retained relevant candidates per question.
2. Decompose the exact expanded-minus-original nDCG into newcomer discounted gain, departed discounted loss and surviving-document rank displacement. Assert their sum equals the directly recomputed ranking difference for every question.
3. Measure the relevant-newcomer conversion fraction into the top ten and the corresponding ordinary survivor conversion fraction. Report both aggregate counts and domain-macro rates where the denominator is positive.
4. Construct a privileged diagnostic that can insert at most one or three relevant newcomers into the original top ten, remove only nonrelevant entries and place promoted documents in their ideal slots while preserving the order of all original survivors. This isolates candidate-addition opportunity; it is not a deployable policy.
5. Report standard full-pool oracle separately. A high pool oracle with few useful newcomers motivates ranking existing candidates. Substantial newcomer-only headroom motivates source-aware training. Compare both native and independent data before committing to either explanation.

The next training protocol will be written after this diagnostic. Any policy learning must use official-training fitting partitions, preserve whole-domain exclusions, include simple calibration controls, and reserve new confirmation queries before evaluation. External validation labels remain outside competition model training.
