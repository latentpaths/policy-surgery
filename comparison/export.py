"""Produce the article's budget curves and balanced crosswind replay."""

import json
import subprocess
import sys
from pathlib import Path

from comparison.run import BASE, EDITORS, ROOT, START, TASKS, key
from policy_surgery.io import write_json
from policy_surgery.policy import Policy, apply_ops
from policy_surgery.rendering import panel_frame
from policy_surgery.world import CONDITIONS, episode


def curves(plan, data):
    def row(task, editor, budget):
        run = plan[task][editor]
        pick = run["steps"][budget - 1]["pick"]
        score = data[key(plan, task, editor, budget)]
        return [pick, score["damaged"]["bits"].count("1"), score["nominal"]["bits"].count("1")]

    return {
        task: {
            "base": data[task + "/base"]["damaged"]["bits"].count("1"),
            **{e: [row(task, e, b) for b in range(1, 13)] for e in EDITORS},
        }
        for task in TASKS
    }


def film(plan, data, folder):
    task = "crosswind"
    base = Policy.load(BASE)
    actors = [base]
    keys = [task + "/base"]
    for editor in EDITORS:
        k = key(plan, task, editor, 12)
        keys.append(k)
        actors.append(apply_ops(base, plan[task][editor]["ops"][k.split("/")[-1]]))
    outcomes = list(zip(*(data[k]["damaged"]["bits"] for k in keys), strict=True))
    seeds = sorted([START + outcomes.index(tuple(pattern)) for pattern in ("010", "001")])
    print("Illustrative seeds", seeds)
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1800x464",
        "-r",
        "25",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "16",
        "-movflags",
        "+faststart",
        str(folder / "editors.mp4"),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for seed in seeds:
            eps = [episode(actor, CONDITIONS[task], seed, render=True) for actor in actors]
            assert tuple(str(int(ep["goal_success"])) for ep in eps) == outcomes[seed - START]
            n = max(len(ep["frames"]) for ep in eps)
            for i in range(n):
                frame = panel_frame(eps, ["Original", "GPT-OSS", "N0.5 Flash"], i)
                if seed == seeds[0] and i == n // 2:
                    frame.save(folder / "editors.png")
                proc.stdin.write(frame.tobytes())
            proc.stdin.write(frame.tobytes() * 25)
    if proc.returncode:
        raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    folder.mkdir(exist_ok=True, parents=True)
    plan = json.loads((ROOT / "choices.json").read_text())
    data = json.loads((ROOT / "episodes.json").read_text())
    write_json(folder / "curves.json", curves(plan, data))
    film(plan, data, folder)
