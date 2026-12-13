# High-scoring deep non-gold entrants: 20-case audit

**Scope.** RETECO TRAIN, 1,211 topics, frozen dense top-100 and fold-shared tuned BGE scores. The audit selects the 20 most extreme documents that (a) lie at dense rank 31–100, (b) are not in the TRAIN qrels gold set, and (c) enter the full-100 tuned-fusion top-10; ranking is by BGE score minus the shallow 10th-place BGE score, with at most two cases per domain. This is a deliberately extreme-tail sample, **not** a prevalence estimate. Unjudged is not negative: a document outside qrels may be relevant but unlabelled.

**Annotation.** One AI annotator reviewed the query and the first 900 characters of each document; labels are `relevant` (directly answers or gives the needed fact), `partial` (same topic or useful background, but does not answer the specific question), `off-topic` (different entity/mechanism/question). This is a manual-style spot check, not a human adjudicated test set and not inter-annotator reliable.

| # | Domain | Query / document | BGE | Dense rank | Fusion top-10 | Label | Reason |
|---:|---|---|---:|---:|---:|---|---|
| 1 | history | `77639_30` / `history/7f200663_1920.txt` | 2.3574 | 70 | 3 | off-topic | Query asks Jules Verne and Rocky Mountain altitude; document is about Napoleon's height and a French/English unit mix-up. |
| 2 | history | `71112_238` / `history/3d116866_207269.txt` | 2.0762 | 83 | 10 | partial | Document is the German patriotic song lyrics; it supplies the quoted song but not the requested explanation of the Düppel lines. |
| 3 | bitcoin | `122862_18` / `bitcoin/ba653cde_18069.txt` | 3.0156 | 92 | 9 | partial | Generic definition of block time; query asks whether the timestamp field must be changed in the mining loop. |
| 4 | bitcoin | `123021_17` / `bitcoin/9d996147_146923.txt` | 1.6670 | 79 | 6 | relevant | BIP relative lock-time; directly addresses making a signed transaction invalid after a specified time/height. |
| 5 | monero | `3586_902` / `monero/bfb16b94_13549.txt` | 0.1110 | 40 | 8 | partial | CPU mining profitability examples; query is a specific RX 470 break-even calculation. |
| 6 | iota | `470_804` / `iota/460c9507_9715.txt` | 2.2637 | 60 | 10 | partial | Simulated TSA throughput under lambda values; does not explain the observed 1–2 TPS on the live Tangle. |
| 7 | monero | `11882_857` / `monero/fe9662bf_14321.txt` | 0.1447 | 99 | 6 | relevant | Release notes explicitly state that duplicate ring members are banned and ring size is raised; answers the duplicate-member question. |
| 8 | hsm | `291_795` / `hsm/291_b16eb37cf24144ea_2.txt` | 4.0898 | 83 | 6 | relevant | History of atomism from Greek/Indian philosophy through scientific dispute; directly supports the “when first scientific theory” question. |
| 9 | politics | `89501_948` / `politics/89501_3343c292e8a6b35f_1.txt` | 2.0020 | 39 | 2 | partial | Vietnam War protest history; describes protests but does not establish a case where protest successfully changed a government decision. |
| 10 | quant | `70286_1087` / `quant/a55c180f_3610.txt` | −2.5898 | 76 | 8 | off-topic | Query asks why SPB's 162-for-1000 reverse split is inconsistent with prices; document is a generic time-series data-filtering pipeline. |
| 11 | economics | `60203_159` / `economics/b173fb09_11176.txt` | 1.1494 | 65 | 4 | partial | DiD with multiple treatments; query asks whether to run separate state-level regressions or one pooled regression. |
| 12 | hsm | `5772_746` / `hsm/0add1ad6_15060.txt` | 1.3740 | 45 | 4 | off-topic | Query asks the first use of function arrow notation `x ↦ y`; document is Leibniz's `dy/dx` derivative notation. |
| 13 | genealogy | `3269_322` / `genealogy/12640_31fdee4ab31c3339_172.txt` | −1.2539 | 36 | 2 | off-topic | Different Samuel (born 1800, Columbiana Co OH, surname A*) from the queried Samuel Brierton of Pennsylvania/Illinois. |
| 14 | genealogy | `18249_244` / `genealogy/a980111e_10771.txt` | −1.2373 | 59 | 4 | off-topic | German (Vechta) betrothal record; query is about 1700s Danish betrothal/confirmation customs. |
| 15 | iota | `2008_802` / `iota/9bdacafc_0227.txt` | 1.3740 | 42 | 7 | partial | General IOTA architecture; query asks how to get testnet tokens, who distributes them, and devnet compatibility. |
| 16 | cardano | `8152_112` / `cardano/4befe63c_85305.txt` | −0.8169 | 34 | 8 | off-topic | Hydra head logic and slot/time conversion; query asks whether chain-index can sync from a particular slot. |
| 17 | travel | `191819_1126` / `travel/3dc8ebf5_11111.txt` | 2.4902 | 41 | 3 | relevant | States the 3-month passport-validity rule after the trip; matches the query's core concern. |
| 18 | politics | `88412_961` / `politics/56cbc11c_182426.txt` | −0.4600 | 43 | 6 | off-topic | A lower-houses-of-national-legislatures navigation template; no information about the first formal dress code. |
| 19 | economics | `45559_224` / `economics/55778_1f887c7af8a90c10_1481.txt` | 0.1198 | 45 | 6 | partial | Explains India's RBI reverse repo rate; query is about US reverse repo versus 3–6 month Treasury data access. |
| 20 | cardano | `3834_129` / `cardano/33b3e58f_7418.txt` | −2.6113 | 38 | 8 | off-topic | Min-ADA/UTXO size calculation; query asks how to calculate a policy lock slot six months ahead. |

## Counts

| Label | Cases | Share of 20 |
|---|---:|---:|
| relevant | 4 | 20% |
| partial | 8 | 40% |
| off-topic | 8 | 40% |

## What the audit says

- The extreme high-score tail is **not** uniformly nonsense. Half the cases are topically related and four directly answer the question; a simple “high BGE score = false positive” rule would be wrong.
- Eight of 20 are clearly off-topic despite high BGE scores, including entity confusions (Napoleon vs Verne; two different Samuels), notation confusions (Leibniz `dy/dx` vs arrow notation), and template/navigation text. These are ranking-competition failures, not label noise.
- Because the sample is the extreme tail, the 40% off-topic rate cannot be extrapolated to all 329 deep non-gold top-10 entrants. It does establish that high-scoring deep intruders are heterogeneous and require document-level adjudication.
- For the paper, this supports the distinction between **candidate availability** (deep positives exist), **score competition** (deep positives beat shallow non-gold only about half the time), and **answer-level errors** (a subset of high-scoring deep intruders are genuinely off-topic).
- The 20-case audit is diagnostic and deliberately extreme-tail; it is **not** a prevalence estimate.

## Random 100-case audit (follow-up)

The review asked for a random two-annotator audit rather than another extreme-tail spot check. We sampled 100 of the 329 deep non-gold top-10 entrants (the parent pool spans 263 queries; the 100 sampled cases cover 96 distinct queries; seed 20261213), gave two independent AI annotators identical query/document sheets with documents truncated to 2,500 characters, and had a third pass adjudicate every disagreement. The annotators did not see qrels, scores, rankings, the sample key, or each other's labels.

| Item | Value |
|---|---:|
| Sampled entrants | 100 (of 329) |
| Distinct queries in parent pool | 263 |
| Distinct queries in sample | 96 |
| Observed agreement | 90/100 = 90% |
| Cohen's κ (3 labels) | 0.824 |
| Adjudicated disagreements | 10 |
| Final `relevant` | 17% (Wilson 95% 10.9–25.5%) |
| Final `partial` | 58% |
| Final `off-topic` | 25% |
| Final `relevant` or `partial` | 75% (Wilson 95% 65.7–82.5%) |

The random audit is less optimistic than the extreme-tail 20-case audit (17% strict relevant versus 20%), but it reaches the same qualitative conclusion: the deep entrants are heterogeneous. Most are topically related, a substantial minority are directly useful, and one quarter are genuinely off-topic. The 17% strict-relevant share is a **model-assisted** estimate for this particular entrant pool, not a human-adjudicated prevalence estimate; the truncation likely biases borderline cases toward `partial`, and the pool is conditional on entering the full-100 fusion top-10. A human two-annotator replication is still required before treating the number as a benchmark.

Artifacts: `results/analysis/deep_audit_random100_20261213.json`, `deep_audit_{A,B}_labels.jsonl`, `deep_audit_adjudicated_20261213.jsonl`, and `deep_audit_agreement_20261213.json`.
