"""Export article budget curves and balanced crosswind comparison replay."""

import sys
from pathlib import Path

from policy_surgery.evaluation import BASE_WEIGHTS
from policy_surgery.io import read_json, write_json
from policy_surgery.policy import Policy, apply_ops
from policy_surgery.rendering import encode_panel_video
from policy_surgery.world import CONDITIONS, episode

from .evaluate import EDITORS, ROOT, START, TASKS, key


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


def film(plan, data, folder: Path):
    task = "crosswind"
    base = Policy.load(BASE_WEIGHTS)
    actors = [base]
    keys = [task + "/base"]
    for editor in EDITORS:
        k = key(plan, task, editor, 12)
        keys.append(k)
        actors.append(apply_ops(base, plan[task][editor]["ops"][k.split("/")[-1]]))
    outcomes = list(zip(*(data[k]["damaged"]["bits"] for k in keys), strict=True))
    seeds = sorted([START + outcomes.index(tuple(pattern)) for pattern in ("010", "001")])
    print("Illustrative seeds", seeds)
    clips = []
    for seed in seeds:
        eps = [episode(actor, CONDITIONS[task], seed, render=True) for actor in actors]
        assert tuple(str(int(ep["goal_success"])) for ep in eps) == outcomes[seed - START]
        clips.append(eps)
    encode_panel_video(
        clips,
        ["Original", "GPT-OSS", "N0.5 Flash"],
        folder / "editors.mp4",
        poster_path=folder / "editors.png",
        poster_selector=lambda clip_idx, frame_idx, count: (
            clip_idx == 0 and frame_idx == count // 2
        ),
        hold_frames=25,
        crf=16,
        overwrite=True,
    )


def export(folder: Path, source: Path = ROOT):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    plan = read_json(source / "choices.json")
    data = read_json(source / "episodes.json")
    write_json(folder / "curves.json", curves(plan, data))
    film(plan, data, folder)


if __name__ == "__main__":
    export(Path(sys.argv[1]))
