"""Secondary crosswind factorial ablation and original-panel reversal verification."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from policy_surgery.evaluation import paired, trial
from policy_surgery.io import DEPLOYMENT_DIR, read_json, write_json


def run(folder: Path):
    folder = Path(folder)
    selected = read_json(folder / "selection.json")["selected"]
    old = DEPLOYMENT_DIR / "control-completion-v1"
    seeds = read_json(old / "protocol.json")["test_seeds"]
    assert seeds == list(range(22000, 22256))
    reversal = trial(("mirrored_thrusters", selected["mirrored_thrusters"], seeds[0], len(seeds)))
    historical = next(
        r
        for r in read_json(old / "evaluation.json")["runs"]
        if r["condition"] == "mirrored_thrusters"
    )
    assert reversal["digest"] == historical["deployed_sha256"]
    assert reversal["damaged"]["bits"] == "".join(
        str(int(r["goal_success"])) for r in historical["deployed"]["per_episode"]
    )
    write_json(folder / "original-panel.json", reversal)
    ops = selected["crosswind"]
    assert [o["op"] for o in ops] == ["input_affine", "output_affine"]
    arms = {"base": [], "inputs": ops[:1], "outputs": ops[1:], "both": ops}
    tasks = [("crosswind", v, i, 128) for v in arms.values() for i in range(73000, 74024, 128)]
    with ProcessPoolExecutor(6) as pool:
        chunks = list(pool.map(trial, tasks))
    out = {}
    for index, name in enumerate(arms):
        rows = chunks[index * 8 : index * 8 + 8]
        out[name] = {
            key: {"bits": "".join(r[key]["bits"] for r in rows)} for key in ("damaged", "nominal")
        }
        for key in ("damaged", "nominal"):
            r = out[name][key]
            r["successes"] = r["bits"].count("1")
            r["paired"] = paired(out["base"], out[name], key, 0.05)
            print(name, key, r["successes"], r["paired"]["interval"])
    write_json(folder / "factorial.json", out)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
