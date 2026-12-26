"""Batched N0.5 Flash interface experiment: proposal requests, replay, and gate assessment."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from policy_surgery.acceptance import METRIC, choose, decision
from policy_surgery.evaluation import paired, trial
from policy_surgery.inference import ask_naiveai
from policy_surgery.io import read_json, write_json
from policy_surgery.world import CONDITIONS

NAMES = ["weak_main", "crosswind", "compound", "mirrored_thrusters"]

BATCH_PROMPT = (
    "Edit a frozen 8-64-64-4 tanh PPO LunarLander-v3 actor. Gym default dynamics, "
    "deterministic argmax. Win = both feet on pad at rest, no crash. Observations "
    "x,y,vx,vy,angle,angular velocity,left/right contact. Actions coast,left engine,"
    "main,right engine. Output JSON object keyed by condition. Values are arrays of "
    "candidates, each candidate a list of weight edits starting from base. Only edits "
    'allowed: {"op":"input_affine","scale":[8 numbers],"offset":[8 numbers]} folds '
    'into first layer, {"op":"output_affine","scale":[4 numbers],"offset":[4 numbers],'
    '"permutation":[0,1,2,3]} permutes output rows then scales and offsets logits. '
    "Omit unchanged fields. Return JSON only. For weak_main (75% main power), "
    "crosswind (wind 18 turbulence 1.5), compound (80% main power, gravity -11.5, "
    "wind 12 turbulence 1), give six different candidates EACH. Improve success "
    "while retaining nominal success within 5 percentage points. "
)


def propose(folder: Path, round_index: int):
    """Request one batched proposal round from NaiveAI N0.5 Flash (spends API credits)."""
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / f"round{round_index}.json"
    if path.exists():
        raise FileExistsError(path)
    extra = (
        "Also include one candidate for mirrored_thrusters (side actions swapped, "
        "exempt from nominal constraint)."
        if round_index == 1
        else "Give six new edits per hard condition. Development feedback on 64 seeds, "
        "counts of successful landings, every candidate starts from base: "
        + (folder / "feedback.json").read_text()
    )
    write_json(path, ask_naiveai(BATCH_PROMPT + extra))


def proposals(folder: Path, round_index: int):
    raw = read_json(folder / f"round{round_index}.json")["content"]
    obj = json.loads(raw[raw.index("{") : raw.rindex("}") + 1])
    for k in NAMES[: 4 if round_index == 1 else 3]:
        values = obj[k]
        if isinstance(values[0], dict):
            values = [[v] for v in values]
        if len(values) != (1 if k == "mirrored_thrusters" else 6):
            raise ValueError(k)
        for ops in values:
            yield k, ops


def stage(pool, items, start, n, names=NAMES):
    rows = {k: [] for k in names}
    for (k, _), result in zip(items, pool.map(trial, [(k, o, start, n) for k, o in items])):
        result["candidate"] = {"id": len(rows[k])}
        rows[k].append(result)
    return rows


def assess(folder: Path, pool, items, names):
    """Apply identical selection, approval and test rules to either Flash interface."""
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
    write_json(folder / "selection.json", {"pool": selections, "selected": selected})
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
    write_json(folder / "approval.json", {"pool": approval, "gates": gates})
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
    write_json(folder / "final.json", final)


def run(folder: Path, phase: str):
    folder = Path(folder)
    items = [(k, []) for k in NAMES] + list(proposals(folder, 1))
    with ProcessPoolExecutor(6) as pool:
        if phase == "develop":
            rows = stage(pool, items, 50000, 64)
            write_json(folder / "development.json", rows)
            write_json(
                folder / "feedback.json",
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
        write_json(folder / "development2.json", stage(pool, second, 50000, 64))
        assess(folder, pool, items + second, NAMES)


if __name__ == "__main__":
    if sys.argv[1] == "propose":
        propose(Path(sys.argv[2]), int(sys.argv[3]))
    else:
        run(Path(sys.argv[1]), sys.argv[2])
