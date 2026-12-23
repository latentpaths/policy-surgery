import json

from feedback import search
from feedback.evaluate import choose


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
