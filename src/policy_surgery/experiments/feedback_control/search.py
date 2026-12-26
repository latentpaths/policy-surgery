"""Paired batched blind-vs-feedback policy search. Model replies are data only."""

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path

from policy_surgery.evaluation import BASE_WEIGHTS, trial
from policy_surgery.experiments.deployment.campaign import Budget
from policy_surgery.inference import ChatEditor, ask_naiveai
from policy_surgery.io import read_json, write_json
from policy_surgery.policy import Policy, apply_ops

MODELS = {
    "gpt": ("openai/gpt-oss-120b", 0.35, 0.75),
    "deepseek": ("deepseek/deepseek-v4-flash", 0.44, 1.32),
    "minimax": ("minimax/minimax-m2.5", 0.6, 2.4),
    "flash": ("naive-n0.5-flash", 0, 0),
}
FAULTS = {
    "crosswind": "wind power 18, turbulence 1.5",
    "weak_main": "75% main engine power",
    "compound": "80% main engine power, gravity -11.5, wind power 12, turbulence 1.0",
}
PROMPT = """You design experiments to repair a pretrained LunarLander-v3 PPO actor, two 64-unit tanh layers, deterministic argmax. Nominal physics: main engine 100%, gravity -10, no wind. Maximize landings in changed physics while retaining normal performance. A success requires both legs on the pad at rest without a crash by 1000 steps. The evaluator selects from all 12 proposals and the base on 64 starts per condition. At most 3 fewer normal successes than base, then maximize changed successes, break ties by normal successes then earliest. Each proposal starts from base.
Return JSON only: {"edits":[{"idea":"brief hypothesis","s":[1,1,1,1,1,1,1,1],"b":[0,0,0,0,0,0,0,0],"g":[1,1,1,1],"d":[0,0,0,0]}]} with EXACTLY FOUR different edits this round. Each field except idea is optional and defaults as shown. Inputs x are transformed to s*x+b in order [horizontal position from pad,height,vx,vy,angle,angular velocity,left leg contact,right leg contact]. Logits z become g*z+d ordered [coast,left engine,main engine,right engine]. These edits are folded into weights. All values finite numbers within [-20,20]. Return four complete candidates, not deltas. Keep reasoning concise."""


def parse(raw):
    text = raw.split("</think>")[-1]
    obj = json.loads(text[text.index("{") : text.rindex("}") + 1])
    rows = obj["edits"]
    if not isinstance(rows, list) or len(rows) != 4:
        raise ValueError("count")
    for r in rows:
        if not isinstance(r, dict) or set(r) - {"idea", "s", "b", "g", "d"}:
            raise ValueError("schema")
        for k, n in zip("sbgd", [8, 8, 4, 4]):
            if k in r and (
                not isinstance(r[k], list)
                or len(r[k]) != n
                or any(type(x) not in [float, int] or not -20 <= x <= 20 for x in r[k])
            ):
                raise ValueError("vector")
        apply_ops(Policy.load(BASE_WEIGHTS), ops(r))
    return rows


def ops(r):
    return [
        {"op": "input_affine", "scale": r.get("s", [1] * 8), "offset": r.get("b", [0] * 8)},
        {"op": "output_affine", "scale": r.get("g", [1] * 4), "offset": r.get("d", [0] * 4)},
    ]


def request(model, prompt):
    name, ip, op = MODELS[model]
    if model == "flash":
        a = ask_naiveai(
            [{"role": "user", "content": prompt}],
            interactive=True,
            temperature=0.7,
            max_tokens=32768,
        )
        return {k: a[k] for k in ["model", "usage", "content"]}
    body = {
        "model": name,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.7,
        "max_tokens": 32768,
    }
    ledger = Budget()
    reservation = ledger.reserve(
        name, (len(json.dumps(body).encode()) * ip + 32768 * op + 500 * ip) / 1e6
    )
    result = ChatEditor(
        name, input_price=ip, output_price=op, max_tokens=32768, request_timeout=400
    ).request(body)
    u = result["usage"]
    ledger.settle(reservation, (ip * u["prompt_tokens"] + op * u["completion_tokens"]) / 1e6)
    return {
        "model": result.get("model", name),
        "usage": {k: u[k] for k in ("prompt_tokens", "completion_tokens")},
        "content": result["choices"][0]["message"]["content"] or "",
    }


def batch(folder, model, task, label, rows, scores):
    path = folder / f"{label}.json"
    prompt = make_prompt(task, rows, scores)
    return fetch(path, model, prompt)


def make_prompt(task, rows, scores):
    prompt = PROMPT + "\nChanged physics: " + FAULTS[task] + f". Round {len(rows) // 4 + 1} of 3."
    if rows:
        prompt += "\nEarlier edits: " + json.dumps(rows, separators=(",", ":"))
    if scores:
        prompt += (
            "\n[changed, normal] landings out of 64 for earlier edits in order: "
            + json.dumps(scores)
        )
    return prompt


def fetch(path, model, prompt):
    folder, label = path.parent, path.stem
    if path.exists():
        return parse(read_json(path)["content"])
    for i in range(5):
        try:
            resp = request(model, prompt)
            try:
                new = parse(resp["content"])
            except (ValueError, KeyError, TypeError, IndexError):
                write_json(folder / f"{label}-invalid-{time.time_ns()}.json", resp)
                raise
            write_json(path, resp)
            print(folder.name, label, flush=True)
            return new
        except Exception as exc:
            print(
                folder.name,
                label,
                i,
                type(exc).__name__,
                getattr(exc, "code", ""),
                str(exc)[:75] if isinstance(exc, (RuntimeError, ValueError)) else "",
                flush=True,
            )
            if i == 4 or "HTTP 401" in str(exc):
                raise
            time.sleep(10 * (i + 1))


def dev(folder, task, label, rows):
    path = folder / f"{label}-scores.json"
    if not path.exists():
        result = []
        for r in rows:
            d = trial((task, ops(r), 50000, 64))
            result.append([d[k]["bits"].count("1") for k in ["damaged", "nominal"]])
        write_json(path, result)
    return read_json(path)


def run(job):
    root, model, task, rep, job_arm = job
    folder = root / f"{model}-{task}-{rep}"
    folder.mkdir(exist_ok=True, parents=True)
    first = batch(folder, model, task, "first", [], [])
    if job_arm == "first":
        return
    arm = job_arm
    rows = first.copy()
    scores = []
    for i in (2, 3):
        if arm == "feedback":
            scores += dev(folder, task, "first" if i == 2 else "feedback2", rows[-4:])
        rows += batch(folder, model, task, arm + str(i), rows, scores)
    if arm == "blind":
        dev(folder, task, "blind", rows)
    else:
        dev(folder, task, "feedback3", rows[-4:])


def run_campaign(root: Path, repeats: int, models: list[str], workers: int):
    jobs = [(Path(root), m, t, r) for r, t, m in product(range(repeats), FAULTS, models)]
    with ProcessPoolExecutor(workers) as pool:
        pending = {pool.submit(run, (*j, "first")): (j, "first") for j in jobs}
        failed = False
        while pending:
            f = next(as_completed(pending))
            job, arm = pending.pop(f)
            if f.exception():
                print("INCOMPLETE", job, arm, type(f.exception()).__name__, flush=True)
                failed = True
            elif arm == "first":
                for branch in ("blind", "feedback"):
                    pending[pool.submit(run, (*job, branch))] = (job, branch)
        if failed:
            sys.exit(1)


if __name__ == "__main__":
    if "--live" not in sys.argv:
        raise SystemExit("Pass --live for paid inference")
    run_campaign(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3].split(","), int(sys.argv[4]))
