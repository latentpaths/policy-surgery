"""Replay original success-guided searches with Flash. Default to offline mode."""

import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from flash.propose import ask
from flash.run import NAMES, assess
from policy_surgery.campaign import Search, editor_feedback
from policy_surgery.io import write_json

SOURCE = Path("results/control-objective-comparison-v1")
RECORDS = Path("flash/records/interactive")


def search(task):
    root, name, live = task
    run = Search(root, name, "llm-completion", 0)
    intro = json.loads((SOURCE / "search" / run.output.name / "editor-input.json").read_text())
    messages = [
        {"role": "system", "content": intro["system"]},
        {"role": "user", "content": json.dumps(intro["introduction"])},
    ]
    path = root / f"{name}.json"
    history = json.loads(path.read_text()) if path.exists() else []
    saved = history if live else json.loads((RECORDS / path.name).read_text())
    for turn in range(run.protocol["tool_turn_budget"]):
        if len(run.candidates) >= run.protocol["candidate_budget"]:
            break
        if turn == len(saved) and live:
            reply = ask(messages, interactive=True)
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


def score(root):
    names = NAMES[:3]
    items = [(k, []) for k in names]
    for k in names:
        items.extend((k, ops) for ops in json.loads((root / f"{k}-pool.json").read_text()))
    with ProcessPoolExecutor(6) as pool:
        assess(root, pool, items, names)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if "--score" in sys.argv:
        score(root)
        sys.exit()
    root.mkdir(parents=True, exist_ok=True)
    shutil.copy(SOURCE / "protocol.json", root)
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(search, [(root, k, "--live" in sys.argv) for k in NAMES[:3]]))
    score(root)
