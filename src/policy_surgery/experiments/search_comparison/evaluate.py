"""Freeze the matched 12-step search path from recorded turns, then test on fresh starts."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from policy_surgery.evaluation import BASE_WEIGHTS, paired, trial
from policy_surgery.io import (
    DEPLOYMENT_DIR,
    FLASH_INTERFACE_DIR,
    SEARCH_COMPARISON_DIR,
    read_json,
    write_json,
)
from policy_surgery.policy import Policy, apply_ops

SOURCE = DEPLOYMENT_DIR / "control-objective-comparison-v1"
ROOT = SEARCH_COMPARISON_DIR
TASKS = ("weak_main", "crosswind", "compound")
EDITORS = ("gpt", "flash")
START, N = 910000, 1024


def count(row):
    return round(row["goal_success_rate"] * 64)


def freeze(flash_root: Path):
    base = Policy.load(BASE_WEIGHTS)
    baseline = read_json(SOURCE / "development-baseline.json")
    assert base.digest() == read_json(SOURCE / "protocol.json")["source"]["actor_sha256"]
    out = {}
    for task in TASKS:
        out[task] = {}
        for editor, src in zip(EDITORS, [SOURCE, Path(flash_root)], strict=True):
            name = f"{task}-llm-completion-seed0"
            rows = read_json(src / "search" / name / "candidates.json")
            raw = (
                SOURCE / "search" / name / "transcript.json"
                if editor == "gpt"
                else FLASH_INTERFACE_DIR / "records/interactive" / f"{task}.json"
            )
            calls = []
            for turn in read_json(raw):
                try:
                    action = json.loads(turn["content"])
                except ValueError:
                    continue
                if action.get("tool") == "evaluate":
                    calls.append(action["args"]["ops"])
            assert len(calls) == len(rows) == 12
            nominal = count(baseline["nominal"])
            best = (count(baseline[task]), nominal, 0)
            steps = []
            for i, (row, ops) in enumerate(zip(rows, calls, strict=True), 1):
                assert row["ops"] == ops and row["id"] == i - 1
                step = {"slot": i, "name": row["name"]}
                if "development" in row:
                    actor = apply_ops(base, ops)
                    assert actor.digest() == row["actor_sha256"]
                    a, b = count(row["development"]), count(row["nominal"])
                    step.update(changed=a, nominal=b, digest=actor.digest())
                    if b >= nominal - 3:
                        best = max(best, (a, b, -i))
                else:
                    step.update(error=row["error"])
                step["pick"] = -best[2]
                steps.append(step)
            out[task][editor] = {
                "base": [count(baseline[task]), nominal],
                "steps": steps,
                "ops": {str(j): calls[j - 1] for j in sorted({s["pick"] for s in steps}) if j},
            }
    return out


def evaluate(plan):
    jobs = {}
    for task in TASKS:
        jobs[task + "/base"] = (task, [])
        for editor, run in plan[task].items():
            for slot, ops in run["ops"].items():
                jobs[f"{task}/{editor}/{slot}"] = (task, ops)
    chunks = [
        (task, ops, i, 64) for task, ops in jobs.values() for i in range(START, START + N, 64)
    ]
    with ProcessPoolExecutor(8) as pool:
        results = iter(pool.map(trial, chunks))
        data = {}
        for key in jobs:
            parts = [next(results) for _ in range(N // 64)]
            data[key] = {
                k: {"bits": "".join(p[k]["bits"] for p in parts)} for k in ("damaged", "nominal")
            }
            print(key, *[x["bits"].count("1") for x in data[key].values()], flush=True)
    return data


def key(plan, task, editor, budget):
    pick = plan[task][editor]["steps"][budget - 1]["pick"]
    return f"{task}/{editor}/{pick}" if pick else task + "/base"


def summary(plan, data):
    report = {}
    for task in TASKS:
        base = data[task + "/base"]
        item = {}
        for editor in EDITORS:
            first, last = [data[key(plan, task, editor, b)] for b in (1, 12)]
            item[editor] = {
                "search": paired(first, last, "damaged", 0.05),
                "gain": paired(base, last, "damaged", 0.05),
                "retention": paired(base, last, "nominal", 0.05),
            }
        item["flash_minus_gpt"] = paired(
            *[data[key(plan, task, e, 12)] for e in EDITORS], "damaged", 0.05
        )
        report[task] = item
    return report


def run_freeze(dest: Path, flash_root: Path):
    dest = Path(dest)
    write_json(dest / "choices.json", freeze(flash_root))


def run_test(dest: Path):
    dest = Path(dest)
    plan = read_json(dest / "choices.json")
    data = evaluate(plan)
    write_json(dest / "episodes.json", data)
    write_json(dest / "summary.json", summary(plan, data))


if __name__ == "__main__":
    dest = Path(sys.argv[2])
    if sys.argv[1] == "freeze":
        run_freeze(dest, Path(sys.argv[3]))
    elif sys.argv[1] == "test":
        run_test(dest)
