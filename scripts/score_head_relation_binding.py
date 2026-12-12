"""Compare explicit event-to-time and event-to-entity evidence on identical excerpts."""

from score_head_conflict_checks import infer, inference_args


COMMON = (
    "Find source sentences that establish one fact requested by the question. "
    "Use one sentence or explicitly connected sentences. {criterion} "
    "If that part has no such constraint, ordinary factual support is sufficient. "
    "The other requirements for that part still apply."
)
INSTRUCTIONS = {
    "event_time": COMMON.format(criterion=(
        "If that part is time constrained, the evidence must place the requested event at the "
        "required time or show the required order, interval or duration. An unrelated date gives no support."
    )),
    "event_entity": COMMON.format(criterion=(
        "If that part is entity constrained, the evidence must attribute the requested event to the "
        "required person or show the required entity, place or version. An unrelated name gives no support."
    )),
}


if __name__ == "__main__":
    infer(inference_args(__doc__), INSTRUCTIONS)
