import json

from policy_surgery.experiments.feedback_control import search
from policy_surgery.experiments.feedback_control.evaluate import (
    ARMS,
    RECORDS_DIR,
    N,
    choose,
    report,
)
from policy_surgery.io import read_json


def test_blind_submits_all_before_scoring(tmp_path, monkeypatch):
    events = []

    def generate(folder, model, task, label, rows, scores):
        events.append((label, len(rows), len(scores)))
        return [{}] * 4

    def score(folder, task, label, rows):
        events.append(("score", label, len(rows)))
        return [[1, 2]] * len(rows)

    monkeypatch.setattr(search, "batch", generate)
    monkeypatch.setattr(search, "dev", score)
    search.run((tmp_path, "flash", "compound", 0, "blind"))
    assert events == [("first", 0, 0), ("blind2", 4, 0), ("blind3", 8, 0), ("score", "blind", 12)]
    events.clear()
    search.run((tmp_path, "flash", "compound", 0, "feedback"))
    assert events == [
        ("first", 0, 0),
        ("score", "first", 4),
        ("feedback2", 4, 4),
        ("score", "feedback2", 4),
        ("feedback3", 8, 8),
        ("score", "feedback3", 4),
    ]


def test_prompts_differ_only_by_score_appendix():
    rows = [{"idea": "try scaling"}] * 4
    blind = search.make_prompt("crosswind", rows, [])
    guided = search.make_prompt("crosswind", rows, [[4, 52]] * 4)
    assert guided.startswith(blind + "\n[changed, normal]")
    assert json.dumps([[4, 52]] * 4) not in blind


def test_nominal_constraint_ties_and_original():
    scores = [[7, 52], [6, 53], [6, 54], [6, 54]] + [[0, 60]] * 8
    assert choose(scores, [5, 56]) == 3
    assert choose(scores, [6, 56]) == 0


def test_retained_pairs_and_summary():
    plan = read_json(RECORDS_DIR / "plan.json")
    data = read_json(RECORDS_DIR / "episodes.json")
    assert len(plan["pairs"]) == 36
    for key, row in plan["pairs"].items():
        source = read_json(RECORDS_DIR / "records" / (key + ".json"))
        assert source["blind-scores"][:4] == source["first-scores"]
        for name in ("first", "blind2", "blind3", "feedback2", "feedback3"):
            assert source[name]["model"] == search.MODELS[row["model"]][0]
            assert len(source[name]["edits"]) == 4
        for arm in ARMS:
            scores = (
                source["blind-scores"]
                if arm == "blind"
                else [
                    pair
                    for k in ("first", "feedback2", "feedback3")
                    for pair in source[k + "-scores"]
                ]
            )
            base = {"crosswind": 5, "weak_main": 51, "compound": 3}[row["task"]]
            assert row[arm]["slot"] == choose(scores, [base, 56])
            if row[arm]["slot"] == 0:
                assert row[arm]["actor"] == plan["original"]
    for bits in data.values():
        assert set(bits) <= set("01") and len(bits) == N
    assert report(plan, data) == read_json(RECORDS_DIR / "summary.json")
