# The value of simulator feedback

Each matched pair starts with four common proposals. The blind branch then proposes four more twice, conditioned on its prior proposals alone. The feedback branch does the same with earlier development landing counts appended. Each has three calls and twelve slots. There are five distinct valid calls per pair. This design controls opportunities to propose edits. It does not equalize actual reasoning tokens or make the two continuations deterministic.

[Protocol](PROTOCOL.md) · [Model requests](search.py) · [Recorded proposals](records/) · [Frozen choices](plan.json) · [Test episodes](episodes.json) · [Paired results](summary.json)

The rules and amendment are recorded before the new test. We discarded a pilot after output truncation and increased the ceiling for every model. A transport failure or malformed batch is retried without score feedback. Duplicated proposals stay in the search. Only validated numerical tensors run in the simulator.

## Audit without inference

Use the repository root and prepare the pinned actor as described in the main README. The commands below use saved responses and need no model API access. The full simulation takes several minutes.

```sh
uv run python -m feedback.records replay feedback/records
uv run python -m feedback.evaluate freeze output/control-check feedback/records gpt,flash,deepseek,minimax
cmp output/control-check/plan.json feedback/plan.json
uv run python -m feedback.evaluate test output/control-check
cmp output/control-check/episodes.json feedback/episodes.json
cmp output/control-check/summary.json feedback/summary.json
```

Each file in records stores the five accepted responses as parsed edits with model IDs and usage, and four score arrays. Each development score is [changed, normal] out of 64. The first four blind rows coincide with the first round. The experiment has 720 generated proposals counting shared first batches once, including any duplicates. Test outcomes are keyed by environment and actor digest. Each character is a landing indicator ordered by ascending seed. The evaluator reuses a simulation only for identical weights, physics and seeds. Delete only the generated cache at `output/feedback-920000` for a cold replay.

In summary.json each replicate has four counts out of 1,024 in order: blind, feedback, blind under normal dynamics, feedback under normal dynamics. Differences use raw counts before rounding. The mean gives each of the twelve model/environment combinations equal weight. Ties include both branches selecting the original or the same first-round edit.

## Generate new proposals

This step spends API credits. Check provider pricing and the existing Prime budget first. Use the Prime inference extra and a signed-in Prime CLI or PRIME_API_KEY. Provide NAIVEAI_API_KEY through the environment. Use a fresh directory for every independent campaign. Repeating the same command resumes completed calls. A new experiment also needs unseen test seeds and a separate cache.

```sh
uv run --extra inference python -m feedback.search output/new-control 3 flash,gpt,deepseek,minimax 5 --live
uv run python -m feedback.records pack output/new-control output/new-records
```

NaiveAI provided API credits for N0.5 Flash as part of a paid collaboration.

The production run used 180 valid model calls. Failed transport attempts were resumed from disk. The blinded and feedback branches shared the first four proposals and never exchanged subsequent proposals. We replayed all 720 generated proposals on the development seeds and verified their scores. Fifty distinct actors including the base produced 102 distinct actor/environment panels in testing.

The reported interval is an exploratory sensitivity analysis added after the primary comparison. Within each of the twelve model/environment cells, resample the three search pairs with replacement 20,000 times (NumPy generator seed 912). Preserve pairing, the original task weights and all test starts. Report the 2.5 and 97.5 percentiles. Three repeats per cell give limited precision.
