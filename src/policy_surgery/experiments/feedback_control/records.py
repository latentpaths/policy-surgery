"""Store only parsed proposals, token accounting and scores. Replay without API access."""

import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from policy_surgery.evaluation import trial
from policy_surgery.io import read_json, write_json

from .search import FAULTS, MODELS, ops, parse


def pack(src: Path, dst: Path):
    src, dst = Path(src), Path(dst)
    for m, t, r in product(MODELS, FAULTS, range(3)):
        name = f"{m}-{t}-{r}"
        folder = src / name
        record = {}
        for label in ("first", "blind2", "blind3", "feedback2", "feedback3"):
            response = read_json(folder / (label + ".json"))
            assert response["model"] == MODELS[m][0]
            record[label] = {
                "model": response["model"],
                "usage": response["usage"],
                "edits": parse(response["content"]),
            }
        for label in ("blind", "first", "feedback2", "feedback3"):
            record[label + "-scores"] = read_json(folder / f"{label}-scores.json")
        assert record["blind-scores"][:4] == record["first-scores"]
        write_json(dst / f"{name}.json", record)


def check(job):
    t, row, expected = job
    result = trial((t, ops(row), 50000, 64))
    actual = [result[k]["bits"].count("1") for k in ["damaged", "nominal"]]
    if actual != expected:
        raise ValueError((t, row, expected, actual))


def replay(src: Path):
    src = Path(src)
    jobs = []
    for m, t, r in product(MODELS, FAULTS, range(3)):
        entry = read_json(src / f"{m}-{t}-{r}.json")
        assert entry["first-scores"] == entry["blind-scores"][:4]
        for key in ("first", "blind2", "blind3", "feedback2", "feedback3"):
            s = (
                entry[key + "-scores"]
                if not key.startswith("blind")
                else entry["blind-scores"][4 * (int(key[-1]) - 1) : 4 * int(key[-1])]
            )
            jobs.extend((t, row, score) for row, score in zip(entry[key]["edits"], s, strict=True))
    assert len(jobs) == 720
    with ProcessPoolExecutor(7) as pool:
        list(pool.map(check, jobs))
    print("Verified all 720 proposals, each under changed and normal dynamics.")


if __name__ == "__main__":
    if sys.argv[1] == "pack":
        pack(Path(sys.argv[2]), Path(sys.argv[3]))
    elif sys.argv[1] == "replay":
        replay(Path(sys.argv[2]))
