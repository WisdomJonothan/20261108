# Official-query coverage under matched training budgets

The preceding fused-objective comparison has ended with its failed gate.
This separate experiment tests a stronger official-data baseline before
adding new method components. It never uses official dev for selection.

## Fixed two-by-two comparison

Compare the original 450 fitting questions with the 1,210 eligible official
training questions recorded in `query_training_coverage_20261130.json`.
Keep the original 128-document fitting recipe, query encoder, 131,072 LoRA
parameters, full-distribution KL recipe, optimizer and domain exclusions.
The excluded History question `52284_799` needs 131 slots for complete
dense-top100 plus all positives and remains separately recorded. No external
training questions or labels are added.

Use seeds 431/432/433 and the same two alternating held-domain groups, plus
one full-transfer model. The 450 pool retains its original ordered rows and
vectors exactly. For the expanded pool, all original rows come first, then
the 760 additional eligible official queries. Prediction queries and order
remain the archived 1,011-row manifest; newly added fitting queries are
encoded separately only to construct their frozen KL references.

Use the original 450-question sampler as an exposure template. In each
virtual epoch shuffle its available fold-specific rows with the original
seed, split at sixteen queries and microbatch two exactly as before. The
450 arm uses those rows directly. At every position the expanded arm draws
a query from the SAME domain using an independent seeded, cyclic shuffled
queue over all available questions of that domain. Use the template's domain
weights in both arms. This matches domain exposure, optimizer updates,
query input counts and group sizes exactly. Token/padding counts can differ
because different query texts have different lengths; report them directly.

Save checkpoints at 8 and 24 virtual epochs from each trajectory. The two
data pools each fit three folds per seed: eighteen new training trajectories,
thirty-six checkpoints. The 24 point has exactly three times the updates
and query exposures of the 8 point. The original 450/8 checkpoints are a
replay audit as well as the paired baseline. Compare initialization, inputs,
updates, domain counts, weights, tensors and frozen vectors with their archived
KL models; record any numerical differences rather than selecting a replay.
Primary evaluation uses the newly paired 450/8 versus 1,210/8 systems.

The additional 24-budget comparisons and the data-by-budget interaction are
secondary. No best seed, checkpoint, epoch, coefficient or case is selected
from assessment outcomes. New candidates are drawn from the complete fixed
document-vector corpora; each deployed first-stage arm encodes one query.

## Assessment roles and registered gate

The native 242/13-domain and historical 191/8-domain panels are previously
assessed development panels; query adaptation excludes their entire domain
group from fitting. The 450 panel is a domain-excluded diagnostic. The
previous 96 MuSiQue and 32 temporal-news questions are also development,
not a new confirmation block. Report all four cases and seeds for nDCG@10,
Recall@100/1000 and available step coverage, using equal observed-domain or
fixed-hop weights. Use the established joint global-seed/source-cluster
bootstrap; pointwise intervals do not multiply the independent query count.

The primary matched-budget expanded model qualifies for a reserved fresh
block only if its mean change from the matched 450 model satisfies ALL:

- 242 nDCG@10 at least +0.002 and Recall@100 at least zero;
- 191 nDCG@10 at least -0.002 and Recall@100 at least -0.005;
- assessed MuSiQue nDCG@10 at least -0.005 and Recall@100 at least -0.010;
- assessed temporal-news nDCG@10 at least -0.010.

These thresholds decide whether to spend a fresh confirmation block; they
choose no model setting. If the gate fails, end this comparison with all
results retained, no fresh block and no official-dev evaluation. The
24-budget arm never replaces the primary case for this gate.

If it passes, reserve 16 unique MuSiQue questions per hop by forward scan
after position 385, excluding all previous IDs/normalized texts, plus 32
temporal-news questions at positions 264-295. Freeze every case/seed before
grading. Report all four cases, with matched-budget data coverage primary.

## Integration, costs and interpretation

On the assessed external block also report the frozen dense+canonical BGE
pipeline and all four data/budget cases. Cache the union of required documents
once, retain each deployed top-100 budget and original within-query equal-z
fusion. Report joint candidate/scoring changes and the fixed-candidate and
candidate-only diagnostic cells. These results do not replace the maintained
0.40674178096988606 competition reference. The fixed CE retains its earlier
RETECO training exposure; domain exclusion refers to the query adapters.

Report all eighteen full-trajectory costs without double-counting their
8-epoch snapshots, observed query/CE token and batch counts, timing, memory,
throughput, and hardware-specific GPU-hours per thousand questions. Separate
actual new CE work from shared cache reuse. Generated tokens/API charges are
zero. This experiment establishes data/budget effects for a stronger baseline;
data expansion itself is not presented as a new ranking method. All prior
records, checkpoints and failed gates remain preserved.
