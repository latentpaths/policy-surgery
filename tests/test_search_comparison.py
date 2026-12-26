from policy_surgery.experiments.search_comparison.evaluate import (
    EDITORS,
    ROOT,
    TASKS,
    N,
    summary,
)
from policy_surgery.experiments.search_comparison.export import curves
from policy_surgery.io import read_json


def test_selection_uses_only_eligible_development_scores():
    choices = read_json(ROOT / "choices.json")
    for task in TASKS:
        for editor in EDITORS:
            run = choices[task][editor]
            eligible = [(*run["base"], 0)]
            assert len(run["steps"]) == 12
            for i, row in enumerate(run["steps"], 1):
                if "error" not in row and (run["base"][1] - row["nominal"]) / 64 <= 0.05:
                    eligible.append((row["changed"], row["nominal"], -i))
                assert row["pick"] == -max(eligible)[2]


def test_paired_results_and_article():
    plan = read_json(ROOT / "choices.json")
    data = read_json(ROOT / "episodes.json")
    for score in data.values():
        for mode in ("damaged", "nominal"):
            assert len(score[mode]["bits"]) == N
            assert set(score[mode]["bits"]) <= set("01")
    assert summary(plan, data) == read_json(ROOT / "summary.json")
    trace = curves(plan, data)
    for task, expected in zip(
        TASKS,
        [(810, 805, 875, 804, 853), (63, 129, 129, 57, 104), (34, 34, 34, 34, 29)],
        strict=True,
    ):
        row = trace[task]
        assert (row["base"], *[row[e][i][1] for e in EDITORS for i in [0, -1]]) == expected
