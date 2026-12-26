"""Replay original success-guided searches with N0.5 Flash. Defaults to offline replay."""

import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from policy_surgery.experiments.deployment.campaign import Search, editor_feedback
from policy_surgery.inference import ask_naiveai
from policy_surgery.io import DEPLOYMENT_DIR, FLASH_INTERFACE_DIR, read_json, write_json

from .batched import NAMES, assess

SOURCE = DEPLOYMENT_DIR / "control-objective-comparison-v1"
RECORDS = FLASH_INTERFACE_DIR / "records/interactive"


def search(task):
    root, name, live = task
    run = Search(root, name, "llm-completion", 0)
    intro = read_json(SOURCE / "search" / run.output.name / "editor-input.json")
    messages = [
        {"role": "system", "content": intro["system"]},
        {"role": "user", "content": json.dumps(intro["introduction"])},
    ]
    path = root / f"{name}.json"
    history = read_json(path) if path.exists() else []
    saved = history if live else read_json(RECORDS / path.name)
    for turn in range(run.protocol["tool_turn_budget"]):
        if len(run.candidates) >= run.protocol["candidate_budget"]:
            break
        if turn == len(saved) and live:
            reply = ask_naiveai(messages, interactive=True)
            saved.append({k: reply[k] for k in ("model", "content", "usage")})
            write_json(path, saved)
        content = saved[turn]["content"]
        try:
            action = json.loads(content)
            json.dumps(action, allow_nan=False)
            tool = action["tool"]
            if tool == "finish":
                break
            if tool == "evaluate":
                feedback = editor_feedback(run.candidate(action["args"]))
                feedback.pop("seconds", None)
            elif tool == "inspect":
                feedback = run.inspect(action["args"])
            else:
                raise ValueError("Unknown tool")
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            feedback = {"error": str(exc), "instruction": "Return a valid JSON tool action"}
        print(name, turn + 1, len(run.candidates), feedback.get("error", ""), flush=True)
        messages.extend(
            [
                {"role": "assistant", "content": content},
                {"role": "user", "content": json.dumps(feedback)},
            ]
        )
    write_json(root / f"{name}-pool.json", [c["ops"] for c in run.candidates if "development" in c])


def score(root: Path):
    names = NAMES[:3]
    items = [(k, []) for k in names]
    for k in names:
        items.extend((k, ops) for ops in read_json(root / f"{k}-pool.json"))
    with ProcessPoolExecutor(6) as pool:
        assess(root, pool, items, names)


def run(root: Path, *, live: bool = False, score_only: bool = False):
    root = Path(root)
    if score_only:
        score(root)
        return
    root.mkdir(parents=True, exist_ok=True)
    shutil.copy(SOURCE / "protocol.json", root)
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(search, [(root, k, live) for k in NAMES[:3]]))
    score(root)


if __name__ == "__main__":
    run(Path(sys.argv[1]), live="--live" in sys.argv, score_only="--score" in sys.argv)
