"""Shared pinned-actor trial and paired bootstrap helpers used across experiments."""

from .acceptance import METRIC, interval
from .io import WEIGHTS_CACHE
from .policy import Policy, apply_ops
from .world import CONDITIONS, evaluate

BASE_WEIGHTS = WEIGHTS_CACHE / "base.npz"
BASE_DIGEST = "1ac3f4a0268e4ae96211a5c78e3f076afc08c1f412c0d4de521918fe9cc77df6"


def trial(task):
    """Evaluate one (condition, ops, start_seed, n_episodes) edit against damaged and nominal physics."""
    condition_name, ops, start, n = task
    base = Policy.load(BASE_WEIGHTS)
    assert base.digest() == BASE_DIGEST
    actor = apply_ops(base, ops)
    record = {"ops": ops, "digest": actor.digest(), "changed": actor.changed(base)}
    for key, name in [("damaged", condition_name), ("nominal", "nominal")]:
        result = evaluate(actor, CONDITIONS[name], list(range(start, start + n)))
        record[key] = {
            METRIC: result[METRIC],
            "mean_return": result["mean_return"],
            "bits": "".join(str(int(r["goal_success"])) for r in result["per_episode"]),
        }
    return record


def paired(before, after, mode, alpha):
    """Compute a paired bootstrap interval from compact binary-string episode outcomes."""

    def expand(r):
        return {"per_episode": [{"goal_success": int(b)} for b in r[mode]["bits"]]}

    return interval(expand(before), expand(after), alpha)
