# Locate grounded evidence in the head reader's actual excerpts

Audit the same three front documents on 183 and 242 official TRAIN questions and the independent 192 MuSiQue and 42 MultiHop-RAG temporal-news questions. Verify exact query and document IDs against the archived 4B pair fixture, with both excerpt strings recovered from that actual input. Check the older official TRAIN spans against the original prepared source-grounded packet. Collapse repeated annotations. Event and time visibility is literal and only counted as a joint match when both occur within one displayed section. Also report whether the closest pair of matching phrases is separated by at most 24 whitespace-delimited tokens. These are visibility measures. Gold labels are used for the descriptive audit and rank-gain oracle.

For the alternate policy, keep the first excerpt of a two-excerpt input and replace only the second. With a one-excerpt input, allow one replacement of its existing length. Search the same document with an 80-word stride and an end-aligned window, holding the replaced section's exact word count. Rank windows by the number of question terms within twelve words of a dated expression, giving a second vote to terms missing from the retained section. Keep the original unless the localized score strictly improves. This selector uses the question and document text alone. Freeze its excerpt hashes and all unchanged inputs before joining annotations. Measure whether the eligible window grid could bring event and time together within a section, along with the results of the actual selector.

Native reporting splits all observed positives and the subset that could usefully displace the original first result. For each visibility state, report the ideal nDCG@10 gain if one useful candidate can be promoted and at most the original number of adjudicated questions can change in each domain. These bounds use released labels and may overlap across queries. For independent MuSiQue, look for an exact substring match to its original annotated support paragraphs. For temporal MultiHop-RAG, check the original supporting fact text and the calendar or duration expressions within that fact, counting only strings that can first be matched to the full archived article. These two separate external measures keep their own denominators. They are lexical diagnostics of supplied evidence.

## Results on the locked excerpts

| Native TRAIN panel | Useful rank-two/three candidates | Event and time in one original section | Selected by the original direct judge from those candidates | Event and time in one alternate section | Ideal nDCG@10 gain, all useful candidates | Ideal gain, useful candidates with both strings originally visible |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RETECO 183 | 49 | 17 | 5 | 21 | +.04867 | +.01712 |
| RETECO 242 | 73 | 34 | 9 | 35 | +.06194 | +.02360 |

Counts are query–document pairs. A useful candidate is a judged-relevant document at rank two or three ahead of which the original rank-one document has no positive judgment. In the two panels, **37 of 51** useful candidates with both strings in an original section were passed over by the old two-order direct judge. Of those, 31 had a nonpositive direct margin against the incumbent or abstention, and six lost to the other candidate despite a positive margin. The alternate selector supplies both strings to **five** additional useful candidates, with no losses in that subset. An ideal policy using only these newly co-located candidates would add **+.00477** and **+.00086** over the unchanged ranking, under the original per-domain edit caps. The corresponding ideal gains for candidates already showing both strings and passed over by the reader are **+.01284** and **+.00862**. The released source packet provides both string types for 61 of the 122 useful pairs. Co-location measures visible words and leaves the event–date relation and relevance judgment to the reader.

| Independent data | Positive pairs in the head | Original → alternate literal support | Original → alternate temporal expression |
| --- | ---: | ---: | ---: |
| MuSiQue 192 | 273 | 193 → 193 | 175 → 177 of 179 with grounded expressions |
| MultiHop-RAG temporal news 42 | 68 | 24 → 26 | 4 → 8 of 10 with grounded expressions |

The selector changes **385 of 1,977** document excerpts: 123 and 174 in the native panels, 16 on MuSiQue, and 72 on temporal news. An independent reconstruction checks the query roster, matches the original per-domain edit caps and reproduces the reported oracle gains from individual swaps. The results give priority to holding the text fixed and testing whether a reader can explicitly link a requested event to its time relation. Alternate window selection remains a smaller diagnostic arm. No alternate excerpt was passed through the reader in this audit.

The CPU run spent **10.47 seconds** freezing excerpts and **5.87 seconds** joining annotations and scoring diagnostics for 659 questions. The measured stages took **.0248 seconds per question**, about **40.3 questions per CPU second** or **24.8 CPU seconds per 1,000 questions**. Additional model calls, prompt tokens, GPU time, GPU memory and paid API charges were zero.

[Original judge predictions](../results/analysis/head_pair_consistency_predictions_20261212.json.gz) · [Frozen alternate excerpt hashes](../results/analysis/head_excerpt_geometry_predictions_20261212.json.gz) · [Per-document audit and ideal gains](../results/analysis/head_excerpt_geometry_results_20261212.json.gz)

## Reproduction

Run the two stages in order and preserve the frozen output before joining labels. Use the original private head fixture, the reader workspace holding the hashed corpus subsets, and the prepared grounded TRAIN packet referenced by its public manifest.

```bash
python scripts/audit_head_excerpt_geometry.py freeze \
  --archive results/analysis --reader-work "$READER_WORK" --head-lock "$HEAD_LOCK" \
  --fixture "$HEAD_FIXTURE" --alternative "$WORK/alternate.private.json.gz" \
  --output "$WORK/frozen.json.gz"
python scripts/audit_head_excerpt_geometry.py audit \
  --archive results/analysis --reader-work "$READER_WORK" --head-lock "$HEAD_LOCK" \
  --fixture "$HEAD_FIXTURE" --alternative "$WORK/alternate.private.json.gz" \
  --frozen "$WORK/frozen.json.gz" --prior "$HEAD_PREDICTIONS" \
  --grounded-private "$GROUNDED_TRAIN_PACKET" \
  --grounded-manifest results/analysis/grounded_time_pairs_manifest_20261202.json.gz \
  --data-root "$RETECO_DATA" --external "$INDEPENDENT_DATA" --output "$WORK/audit.json.gz"
```
