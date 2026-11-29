# Natural time evidence and exchange transfer

The controlled interval experiments made the relation and date boundaries explicit. This round asks how much of that gain survives when the evidence is an unmodified excerpt, how often the method can run on RETECO candidates, and whether the training-selected head exchange improves ranking on a different starting system. [Earlier controlled study](PAIR_OUTCOMES_AND_INTERVAL_EVIDENCE_20261129.md) · [Fixed natural evidence protocol](NATURAL_INTERVAL_PROTOCOL_20261129.md)

## Independent TimeQA evidence ranking

Use 139 new Wikipedia pages from the author's annotated test release, excluding all 125 previously evaluated pages. Each page contributes two original, nonoverlapping source excerpts and two questions with the same subject and relation and different years. The released annotations identify which excerpt contains the answer for each year. The pair task measures relative preference among these two constructed candidates. All excerpt text is an exact substring of the source annotation packet. This is separate from the published TimeQA question-answering and full-corpus retrieval tasks. [TimeQA paper](https://arxiv.org/abs/2108.06314) · [Pinned author release](https://github.com/wenhuchen/Time-Sensitive-QA/tree/38b05989070c1168b2bef3d5a2656afeeba763dc/dataset) · [Actual predictions and validated offsets](../results/analysis/timeqa_natural_interval_20261129.json.gz)

Each neural arm uses the same Qwen2.5-1.5B-Instruct checkpoint and six prompt sequences per question. The direct-menu control receives the same proposed intervals as the locator. The locator weights each excerpt by the probability of selecting an interval that mathematically contains the year. Both menu arms fall back to direct scoring when either passage has no proposed interval. A parser based on adjacent increasing year mentions proposes intervals without labels. A calendar-only control ranks any passage containing a compatible proposed interval first and gives half credit on ties. Requiring both questions to be ranked correctly on the same page counts every tie as a failure.

| Evidence ranking rule | All 278 questions | Both questions right, 139 pages | 92 questions with menus in both excerpts | 36 with both annotated intervals proposed |
| --- | ---: | ---: | ---: | ---: |
| Direct relevance verdict | 54.68% | 12.95% | 66.30% | 72.22% |
| Direct with interval menu | 53.60% | 10.79% | 63.04% | 69.44% |
| Locator with year visible | **62.23%** | **24.46%** | **89.13%** | **100.00%** |
| Locator with year hidden | 62.23% | 24.46% | 89.13% | 100.00% |
| Calendar-only membership | **67.27%** | 20.86% | 87.50% | 97.22% |

The primary fixed comparison gains **8.63 percentage points** [5.76, 11.87] over the direct-menu control. The gain over the plain direct verdict is **7.55 points** [4.68, 10.61], using a paired page bootstrap. Showing or withholding the year produces the same excerpt preference or tie on every question. Only 46 pages give both excerpts a menu and 18 give both the exact annotated interval as a candidate. The locator's advantage against calendar-only on the 46-page subset is +1.63 points [−1.09, +4.89]. Across the full sample, calendar-only is +5.04 points [2.34, 7.73] ahead of the locator on tie-weighted question accuracy. The locator gets both questions right on 34 pages and calendar-only gets both right on 29.

An input-stratified diagnostic shows where the differences occur. Only 7 of the 278 questions have compatible date pairs in both excerpts. The locator chooses the annotated excerpt in five, versus three for direct scoring. Among the 116 questions where only one excerpt has compatible dates, the calendar control alone is correct in 106. On the remaining 155, neither excerpt has proposed dates covering the year and the calendar control ties. This population offers strong evidence for checking date availability before scoring. It contains limited independent evidence about deciding which event owns already compatible dates.

## RETECO interval availability and ranking ceiling

Inspect only the original first four candidate excerpts on the existing 883 training queries. Apply the fixed query parser for one explicit year or range and the same adjacent-year interval menu. Build menus within contiguous source pieces, stopping pairs from crossing the additional-excerpt separator. Of the 883, **49** have a recognized interrogative time scope. Only **16** meet the menu requirement in at least two candidates. Twelve of those also show a difference in calendar compatibility across candidates. This is a label-free estimate for this particular branch with these existing excerpts. [Rank and eligibility records](../results/analysis/reteco_interval_scope_20261129.json.gz)

| Queries allowed an ideal head swap | Domain-macro nDCG@10 | Gain from maintained | Queries with possible improvement |
| --- | ---: | ---: | ---: |
| None | 0.30827 | 0.00000 | 0 |
| Any recognized single scope | 0.30996 | +0.00169 | 13 |
| Single scope and at least two menus | 0.30857 | **+0.00030** | 2 |
| All 883 queries | 0.38344 | +0.07517 | 266 |

An ideal swap uses official train judgments to choose from the first four positions. Within activated queries it can select even an unscored document, so the value is a generous upper bound for the deployment restriction. Explicit interval identification improves the external evidence task under matched compute. Its most important competition limitation here is how seldom the required information exists in the same eligible candidate configuration. The unrestricted bound leaves a sizeable first-position opportunity for methods that can use implicit, relative, or non-calendar evidence.

## Fixed exchange on the remaining History group

Use 165 training queries outside the 883 archived queries and the earlier 163 History confirmation cases. These 165 are distinct source groups with older temporal-study exposure. Fit the same direct useful, neutral and harmful model on 359 discovery queries outside History. The 165 all start from the existing mxbai plus zero-shot BGE equal-z ranking. The two scored methods read the exact same ten candidates with Mixedbread. The permitted action is one exchange between rank one and ranks two through four. [Protocol and held group](NATURAL_INTERVAL_PROTOCOL_20261129.md) · [Ranking trace and costs](../results/analysis/reteco_history_exchange_20261129.json.gz)

| History arm | nDCG@10 | Swaps | Improved / harmed vs maintained |
| --- | ---: | ---: | ---: |
| Maintained mxbai plus BGE | 0.31542 | 0 | 0 / 0 |
| Fixed Mixedbread score plus rank discount | 0.31557 | 38 | 9 / 5 |
| **Direct three-outcome exchange** | **0.32998** | 41 | 15 / 3 |

The learned exchange gives **+0.01456** [0.00399, 0.02577] against the starting rank and **+0.01441** [0.00152, 0.02813] against the equal-input direct score. The paired intervals resample complete source groups. The same action policy has a positive result on this different start in the competition collection. Its previous external transfer results remain separate. [External news and Wikipedia transfer](PAIR_OUTCOMES_AND_INTERVAL_EVIDENCE_20261129.md#external-ranking-transfer)

## Registered check on all 519 official dev queries

Apply the training-fixed rule once to the maintained competition system across all 13 domains. Use leave-one-domain-out fitting from the original 450 discovery questions and the same four candidate features and pair transformations as in the archived comparator. The official dev population has prior project exposure. The protocol, controls and decision threshold were published before the new lists were scored. Restore the exact maintained ten IDs and allow only one exchange with the first result. [Preregistered decision at 61b22ef](https://github.com/WisdomJonothan/20261108/blob/61b22ef6fbb9d14f2ccc8103716aacf279ece8d2/docs/OFFICIAL_HEAD_EXCHANGE_PROTOCOL_20261129.md) · [Official aggregation](https://datascienceuibk.github.io/RETECO/evaluation.html) · [Complete grades and costs](../results/analysis/reteco_official_head_exchange_20261129.json.gz)

| Fixed ranking | Domain-macro nDCG@10 | Change vs maintained and paired 95% interval | Swaps |
| --- | ---: | ---: | ---: |
| **Maintained competition system** | **0.40674** | 0 | 0 |
| Mixedbread score plus rank discount | 0.39877 | −0.00797 [−0.01631, 0.00004] | 129 |
| Direct three-outcome exchange | 0.39927 | **−0.00747** [−0.01653, 0.00091] | 172 |

The learned exchange changes the control result by +0.00050 [−0.01012, 0.01119]. The registered promotion gate fails and the maintained **0.40674** system remains the competition reference. Query weighting would give a gain of **+0.00158** for the learned exchange. The official equal-domain aggregation gives the negative result above. There are 41 beneficial, 33 harmful and 98 neutral edits. Five domains improve, five fall and three tie. The largest decreases are law and Monero. The gain remains **−0.00082** if the law domain is omitted.

| Domain | Questions | Maintained | Learned exchange | Change |
| --- | ---: | ---: | ---: | ---: |
| Bitcoin | 30 | 0.23980 | 0.26440 | +0.02460 |
| Cardano | 15 | 0.31813 | 0.31813 | 0.00000 |
| Economics | 25 | 0.31527 | 0.32090 | +0.00563 |
| Genealogy | 35 | 0.43801 | 0.45094 | +0.01293 |
| History | 240 | 0.41195 | 0.41775 | +0.00580 |
| Health | 45 | 0.48961 | 0.48526 | −0.00435 |
| IOTA | 3 | 0.84515 | 0.84515 | 0.00000 |
| Law | 11 | 0.49610 | 0.40881 | **−0.08728** |
| Monero | 19 | 0.31558 | 0.27390 | **−0.04168** |
| Politics | 45 | 0.44962 | 0.44788 | −0.00174 |
| Quant | 10 | 0.22289 | 0.20026 | −0.02263 |
| Travel | 30 | 0.32245 | 0.33399 | +0.01155 |
| Workplace | 11 | 0.42311 | 0.42311 | 0.00000 |

All four proposed edits in law demote a judged-relevant first document. In `103790_832`, the question asks about a chiropodist's obligations for retaining or handing over a patient's foot mould. The original first result discusses the duties of podiatry professionals. The promoted text discusses repossession of medical devices in a credit-rule debate. The similar topic is insufficient to answer who may keep the model or how long it must be kept. The new model assigns a 65.2% probability to unchanged relevance and a small +0.0408 probability difference in favor of the swap. Across all official dev edits, the median predicted useful-minus-harmful margins are +0.0385 for successful swaps, +0.0315 for harmful ones and +0.0362 for neutral ones. The fixed positive-margin decision readily makes low-confidence edits. An outcome on this sample can motivate further diagnostics on preserved source evidence. The audited official labels were used to assess this fixed rule.

## Measured inference cost

Use an RTX 4060 Laptop GPU and local checkpoints. Sequence inputs count each prompt or query–document pair. A forward processes the complete within-question batch. Count tokens by attention mask, time through synchronized inference, and PyTorch peak allocated memory. The TimeQA rows include the measured equivalent direct-path cost for cases falling back to it. No calendar model calls are required for the CPU-only control. Cold starts, corpus preparation, retrieval and the published starting stack are outside these incremental GPU times. Local inference incurs zero API charges. At a reference USD 1 per GPU-hour the last column gives illustrative USD per 1,000 questions. [Base-stack costs on the external collections](FROZEN_EXTERNAL_STACK_20261129.md)

| Scored stage per question | Sequences / GPU forwards | Input tokens | GPU stage s | Peak MiB | Questions/s | GPU h/1,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TimeQA direct verdict | 6 / 1 | 1,276 | 0.207 | 3,095 | 4.83 | 0.05755 |
| TimeQA direct with menus | 6 / 1 | 1,405 | 0.227 | 3,176 | 4.41 | 0.06304 |
| TimeQA visible-year locator | 6 / 1 | 1,512 | 0.245 | 3,256 | 4.08 | 0.06812 |
| TimeQA hidden-year locator | 6 / 1 | 1,494 | 0.243 | 3,252 | 4.12 | 0.06744 |
| RETECO History head exchange | 10 / 1 | 3,643 | 0.432 | 1,555 | 2.31 | 0.12008 |
| RETECO official dev head exchange | 10 / 1 | 3,446 | 0.382 | 1,555 | 2.62 | 0.10615 |

The History feature-and-decision stage adds 4.35 ms of CPU time per query in this comparison, including the other heads evaluated by the archived implementation. Preparation takes 11.55 s, fitting takes 0.17 s and checkpoint load takes 13.47 s. On official dev the CPU decision adds 4.06 ms per query. The prepared archive extraction, fitting all 13 models and checkpoint load take 0.28 s, 1.82 s and 14.14 s, respectively. Measured Mixedbread throughput is about 9,018 input tokens/s. The actual TimeQA fallback path runs once in the experiment and its measured cost is used for the other variants that would execute the same path in isolation. The CPU-only calendar control uses zero model sequences, prompt tokens or GPU memory. Repeating on in-memory excerpts takes about 0.078 ms per question including its date parser.

## Reproduce

Use the pinned annotated TimeQA file with SHA-256 `848226a51b31ca71f888e48ee799f48e7490161fad551822285257bb8cc884dc`. The two previous TimeQA evaluation files contain their source page IDs and can be passed to `--previous`. Restore the three fifth-ranker input archives, the prepared rank-feature archive, and the prior locked History confirmation packet using the earlier instructions. The History train datasets and starting TREC runs are the same as in that experiment. Write each output to a fresh path. [Earlier rank feature preparation](EVIDENCE_PREVIEW_ROUTING_20261129.md) · [History archive preparation](RETECO_EVIDENCE_CONFIRMATION_20261129.md)

```text
python scripts/eval_natural_interval_selection.py prepare --source annotated_test.json --previous results/analysis/timeqa_evidence_roles_20261129.json.gz results/analysis/timeqa_interval_selection_20261129.json.gz --truth natural-truth.json.gz --output natural-inputs.json.gz
python scripts/eval_natural_interval_selection.py score --prepared natural-inputs.json.gz --model models/qwen --output natural-ranks.json.gz
python scripts/eval_natural_interval_selection.py evaluate --scores natural-ranks.json.gz --truth natural-truth.json.gz --output natural-results.json.gz
python scripts/replay_natural_evidence_reteco.py scope-prepare --archive inputs-450.json.gz inputs-242.json.gz inputs-191.json.gz --output scope-inputs.json.gz
python scripts/replay_natural_evidence_reteco.py scope-evaluate --prepared scope-inputs.json.gz --data data/track1_tempo --output scope-results.json.gz
python scripts/replay_natural_evidence_reteco.py history-prepare --archive inputs-450.json.gz inputs-242.json.gz inputs-191.json.gz --confirmation confirmation-prepared.json.gz --data data/track1_tempo --dense runs/dense_mxbai_history_train.trec --ce runs/rerank_mxbai_history_train.trec --output history-inputs.json.gz
python scripts/replay_natural_evidence_reteco.py history-score --prepared history-inputs.json.gz --native native-preview.json.gz --data data/track1_tempo --model models/mxbai-rerank-large-v1-98f6558 --output history-ranks.json.gz
python scripts/replay_natural_evidence_reteco.py history-evaluate --scores history-ranks.json.gz --data data/track1_tempo --output history-results.json.gz
python scripts/eval_fifth_ranker.py prepare --official --archive-dir results/analysis --data-root data/track1_tempo --output archived-official-inputs.json.gz
python -c "from pathlib import Path; import subprocess; Path('official-locked.md').write_bytes(subprocess.check_output(['git','show','61b22ef6fbb9d14f2ccc8103716aacf279ece8d2:docs/OFFICIAL_HEAD_EXCHANGE_PROTOCOL_20261129.md']))"
python scripts/replay_natural_evidence_reteco.py official-prepare --official-inputs archived-official-inputs.json.gz --protocol official-locked.md --output official-inputs.json.gz
python scripts/replay_natural_evidence_reteco.py official-score --prepared official-inputs.json.gz --native native-preview.json.gz --data data/track1_tempo --model models/mxbai-rerank-large-v1-98f6558 --protocol official-locked.md --output official-ranks.json.gz
python scripts/replay_natural_evidence_reteco.py official-evaluate --scores official-ranks.json.gz --data data/track1_tempo --protocol official-locked.md --output official-grades.json.gz
```

The natural input digest is `f5942a592cbc959dfa7a107072c567abbd8f6d2e206f38e941be7c03c81d2c00`. The RETECO scope digest is `39388e64bbdda20dcd0030c18ac5f89755187e4da47a4c6b55adfd2015ef0bf2`. The History complement digest is `224d2757c90ec5956178df02ba61772ca2a5804b6e9cd6e9c9c4b6953120beae`. The canonical official input digest is `6217528ef5ef5e8eb60418532c5effa760439ff08910e783d7a5f6760057dced`. Extract the registered protocol as raw bytes when working with a checkout that converts line endings. The competition starter kit scorer independently matches all 1,557 official per-query results. An independent replay verifies the exact 519 starting lists, rank edits and domain averages, and the History and TimeQA scores from their original evidence and labels.
