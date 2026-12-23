"""Reconstruct selections, score unique policy/physics pairs and report matched effects."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from feedback.search import FAULTS, ops
from flash.run import BASE, trial
from policy_surgery.io import write_json
from policy_surgery.policy import Policy, apply_ops
from policy_surgery.world import CONDITIONS, episode

START, N = 920000, 1024
ARMS = ("blind", "feedback")


def read(path):
    return json.loads(path.read_text())


def choose(scores, base):
    assert len(scores) == 12
    candidates = [base] + scores
    return max(
        (i for i, (_, n) in enumerate(candidates) if n >= base[1] - 3),
        key=lambda i: (*candidates[i], -i),
    )


def freeze(raw, models):
    base = Policy.load(BASE)
    plan = {"actors": {base.digest(): []}, "pairs": {}, "original": base.digest()}
    for task in FAULTS:
        baseline = trial((task, [], 50000, 64))
        orig = [baseline[k]["bits"].count("1") for k in ("damaged", "nominal")]
        for model in models:
            for rep in range(3):
                folder = raw / f"{model}-{task}-{rep}"
                record = read(folder.with_suffix(".json"))
                pick = {}
                for arm in ARMS:
                    labels = ["first", arm + "2", arm + "3"]
                    edits = [r for l in labels for r in record[l]["edits"]]
                    if arm == "blind":
                        scores = record["blind-scores"]
                    else:
                        scores = [s for l in labels for s in record[l + "-scores"]]
                        assert scores[:4] == record["blind-scores"][:4]
                    slot = choose(scores, orig)
                    edit = ops(edits[slot - 1]) if slot else []
                    sha = apply_ops(base, edit).digest()
                    plan["actors"][sha] = edit
                    pick[arm] = {
                        "slot": slot,
                        "actor": sha,
                        "dev": scores[slot - 1] if slot else orig,
                    }
                plan["pairs"][folder.name] = {"task": task, "model": model, "repeat": rep, **pick}
    return plan


def simulate(job):
    digest, task, edit, seed = job
    actor = apply_ops(Policy.load(BASE), edit)
    assert actor.digest() == digest
    return "".join(
        str(int(episode(actor, CONDITIONS[task], i)["goal_success"]))
        for i in range(seed, seed + 64)
    )


def test(plan, cache):
    jobs = {(plan["original"], t) for t in (*FAULTS, "nominal")}
    for p in plan["pairs"].values():
        jobs.update((p[a]["actor"], t) for a in ARMS for t in [p["task"], "nominal"])
    cache.mkdir(exist_ok=True, parents=True)
    data = {}
    todo = []
    for h, t in sorted(jobs):
        k = t + "/" + h
        path = cache / (t + "-" + h)
        if path.exists():
            data[k] = path.read_text()
            assert len(data[k]) == N
        else:
            todo.append((h, t))
    print(len(todo), "new panels", flush=True)
    blocks = [(h, t, plan["actors"][h], s) for h, t in todo for s in range(START, START + N, 64)]
    with ProcessPoolExecutor(8) as pool:
        results = iter(pool.map(simulate, blocks))
        for h, t in todo:
            bits = "".join(next(results) for _ in range(N // 64))
            (cache / (t + "-" + h)).write_text(bits)
            data[t + "/" + h] = bits
            print(t, h[:8], bits.count("1"), flush=True)
    return data


def report(plan, data):
    def hits(t, h):
        return data[t + "/" + h].count("1")

    by_model = {}
    for p in plan["pairs"].values():
        t = p["task"]
        rows = by_model.setdefault(p["model"], {}).setdefault(t, [])
        rows.append(
            [hits(t, p[a]["actor"]) for a in ARMS] + [hits("nominal", p[a]["actor"]) for a in ARMS]
        )
    result = {
        "baseline": {t: hits(t, plan["original"]) for t in (*FAULTS, "nominal")},
        "models": {},
    }
    for m, cells in by_model.items():
        arr = np.array(list(cells.values()))
        delta = arr[:, :, 1] - arr[:, :, 0]
        result["models"][m] = {
            "counts": cells,
            "gain_pp": float(delta.mean() * 100 / N),
            "wins": int((delta > 0).sum()),
            "ties": int((delta == 0).sum()),
            "losses": int((delta < 0).sum()),
        }
    result["mean_pp"] = float(np.mean([v["gain_pp"] for v in result["models"].values()]))
    # Exploratory sensitivity check, conditional on these test starts.
    cells = np.array([cell for row in by_model.values() for cell in row.values()])
    delta = (cells[:, :, 1] - cells[:, :, 0]) * 100 / N
    indices = np.random.default_rng(912).integers(0, 3, (20000, *delta.shape))
    estimates = delta[np.arange(len(delta))[:, None], indices].mean(axis=(1, 2))
    result["repeat_interval_pp"] = np.quantile(estimates, [0.025, 0.975]).tolist()
    return result


if __name__ == "__main__":
    mode = sys.argv[1]
    root = Path(sys.argv[2])
    if mode == "freeze":
        write_json(root / "plan.json", freeze(Path(sys.argv[3]), sys.argv[4].split(",")))
    if mode == "test":
        plan = read(root / "plan.json")
        data = test(plan, Path("output/feedback-920000"))
        write_json(root / "episodes.json", data)
        write_json(root / "summary.json", report(plan, data))
