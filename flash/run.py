"""Rebuild a two-batch extension with the original simulation and gates."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from policy_surgery.acceptance import METRIC, choose, decision, interval
from policy_surgery.policy import Policy, apply_ops
from policy_surgery.world import CONDITIONS, evaluate

BASE = Path("output/weights/base.npz")
NAMES = ["weak_main", "crosswind", "compound", "mirrored_thrusters"]


def proposals(folder, i):
    raw = json.loads((folder / f"round{i}.json").read_text())["content"]
    obj = json.loads(raw[raw.index("{") : raw.rindex("}") + 1])
    for k in NAMES[: 4 if i == 1 else 3]:
        values = obj[k]
        if isinstance(values[0], dict):
            values = [[v] for v in values]
        if len(values) != (1 if k == "mirrored_thrusters" else 6):
            raise ValueError(k)
        for ops in values:
            yield k, ops


def trial(task):
    k, ops, start, n = task
    base = Policy.load(BASE)
    assert base.digest() == "1ac3f4a0268e4ae96211a5c78e3f076afc08c1f412c0d4de521918fe9cc77df6"
    actor = apply_ops(base, ops)
    record = {"ops": ops, "digest": actor.digest(), "changed": actor.changed(base)}
    for key, name in [("damaged", k), ("nominal", "nominal")]:
        result = evaluate(actor, CONDITIONS[name], list(range(start, start + n)))
        record[key] = {
            METRIC: result[METRIC],
            "mean_return": result["mean_return"],
            "bits": "".join(str(int(r["goal_success"])) for r in result["per_episode"]),
        }
    return record


def paired(before, after, mode, alpha):
    def expand(r):
        return {"per_episode": [{"goal_success": int(b)} for b in r[mode]["bits"]]}

    return interval(expand(before), expand(after), alpha)


def stage(pool, items, start, n, names=NAMES):
    rows = {k: [] for k in names}
    for (k, _), result in zip(items, pool.map(trial, [(k, o, start, n) for k, o in items])):
        result["candidate"] = {"id": len(rows[k])}
        rows[k].append(result)
    return rows


def save(folder, name, obj):
    (folder / (name + ".json")).write_text(json.dumps(obj, indent=2) + "\n")


def run(folder, phase):
    items = [(k, []) for k in NAMES] + list(proposals(folder, 1))
    with ProcessPoolExecutor(6) as pool:
        if phase == "develop":
            rows = stage(pool, items, 50000, 64)
            save(folder, "development", rows)
            save(
                folder,
                "feedback",
                {
                    k: [
                        [r["ops"], r["damaged"]["bits"].count("1"), r["nominal"]["bits"].count("1")]
                        for r in rows[k]
                    ]
                    for k in NAMES[:3]
                },
            )
            return
        second = list(proposals(folder, 2))
        save(folder, "development2", stage(pool, second, 50000, 64))
        assess(folder, pool, items + second, NAMES)


def assess(folder, pool, items, names):
    """Apply identical selection, approval and test rules to either interface."""
    selections = stage(pool, items, 60000, 64, names)
    selected = {}
    for k in names:
        base, *others = selections[k]
        best = choose(
            others,
            base["damaged"][METRIC],
            base["nominal"][METRIC],
            context_specific=CONDITIONS[k].mirrored,
        )
        if best:
            selected[k] = best["ops"]
    save(folder, "selection", {"pool": selections, "selected": selected})
    approval = stage(
        pool, [(k, ops) for k, v in selected.items() for ops in ([], v)], 61000, 256, names
    )
    gates = {}
    for k in selected:
        task, nominal = [paired(*approval[k], m, 0.05 / 72) for m in ("damaged", "nominal")]
        gates[k] = dict(
            task=task,
            nominal=nominal,
            **decision(task, nominal, 0.05, 0.05, CONDITIONS[k].mirrored),
        )
    save(folder, "approval", {"pool": approval, "gates": gates})
    final = stage(
        pool,
        [
            (k, ops)
            for k in names
            for ops in ([], selected[k] if gates.get(k, {}).get("accepted") else [])
        ],
        62000,
        256,
        names,
    )
    for k, (a, b) in final.items():
        print(
            k,
            [r["damaged"]["bits"].count("1") for r in (a, b)],
            gates.get(k, {}).get("accepted"),
            paired(a, b, "damaged", 0.05),
        )
    save(folder, "final", final)


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])
