"""Request structured edits. Never execute model-supplied code."""

import json
import os
import sys
import urllib.request
from pathlib import Path


def ask(prompt, *, interactive=False, temperature=0.3, max_tokens=8192):
    payload = {
        "model": "naive-n0.5-flash",
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": 32768,
    }
    if interactive:
        payload.update(messages=prompt, max_tokens=max_tokens, temperature=temperature)
    req = urllib.request.Request(
        "https://api.naive.ai/v1/chat/completions",
        json.dumps(payload).encode(),
        {
            "Authorization": "Bearer " + os.environ["NAIVEAI_API_KEY"],
            "Content-Type": "application/json",
        },
    )
    raw = ""
    usage = None
    with urllib.request.urlopen(req, timeout=500) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            if line[5:].strip() == b"[DONE]":
                break
            reply = json.loads(line[5:])
            usage = reply.get("usage") or usage
            if reply.get("choices"):
                raw += reply["choices"][0]["delta"].get("content") or ""
    return {"request": payload, "model": reply["model"], "usage": usage, "content": raw}


PROMPT = """Edit a frozen 8-64-64-4 tanh PPO LunarLander-v3 actor. Gym default dynamics, deterministic argmax. Win = both feet on pad at rest, no crash. Observations x,y,vx,vy,angle,angular velocity,left/right contact. Actions coast,left engine,main,right engine. Output JSON object keyed by condition. Values are arrays of candidates, each candidate a list of weight edits starting from base. Only edits allowed: {"op":"input_affine","scale":[8 numbers],"offset":[8 numbers]} folds into first layer, {"op":"output_affine","scale":[4 numbers],"offset":[4 numbers],"permutation":[0,1,2,3]} permutes output rows then scales and offsets logits. Omit unchanged fields. Return JSON only. For weak_main (75% main power), crosswind (wind 18 turbulence 1.5), compound (80% main power, gravity -11.5, wind 12 turbulence 1), give six different candidates EACH. Improve success while retaining nominal success within 5 percentage points. """
if __name__ == "__main__":
    folder = Path(sys.argv[1])
    folder.mkdir(exist_ok=True, parents=True)
    i = int(sys.argv[2])
    path = folder / f"round{i}.json"
    if path.exists():
        raise FileExistsError(path)
    extra = (
        "Also include one candidate for mirrored_thrusters (side actions swapped, exempt from nominal constraint)."
        if i == 1
        else "Give six new edits per hard condition. Development feedback on 64 seeds, counts of successful landings, every candidate starts from base: "
        + (folder / "feedback.json").read_text()
    )
    path.write_text(json.dumps(ask(PROMPT + extra), indent=2))
