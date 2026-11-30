# Post-assessment radius audit for fixed-candidate query correction

The registered training comparison has finished and its confirmation gate
fails. The fused target scores 0.536027 on the already assessed MuSiQue block
and 0.810063 on temporal news. Its external query displacement is about 0.26,
versus about 0.39 for the archived KL objective. No new confirmation labels
or official-dev evaluation will be opened for this comparison.

Before calculating this follow-up, fix these label-free interventions for
every seed: keep the KL direction and match the fused model's angular radius;
keep the dense-only pairwise direction and match the fused radius; keep the
fused direction and match the KL radius. Include all three original models
and the frozen reference. The construction uses unit-sphere tangent directions
and matches the target cosine to numerical tolerance. Use the same frozen
100 candidates, unchanged CE scores and equal-z fusion. Report every arm,
both collections, all three seeds and joint seed/query-source intervals.

Primary diagnostic contrasts are fused versus same-radius KL, fused versus
same-radius dense-only, the KL radius change, and fused direction versus KL
at KL radius. These assessed questions are development data; this is an
exploratory mechanism audit, not fresh confirmation or a new trained method.
The original trained corrections require two query inputs; matching another
model's per-query radius requires three. Cached vectors make this audit add
zero neural inference inputs, but its counterfactual deployment budget is
reported separately. This extends the existing matched-radius audit design
to the newly trained final-ranking objectives and changes no promotion rule.
