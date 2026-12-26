# Policy Surgery

Does seeing earlier rollout scores help a language model repair a LunarLander PPO actor? I gave four editors twelve proposal slots each, with and without feedback, across three changes in physics. Each pairing shared the first four proposals. I ran three pairs per model and condition, then tested the frozen selections on 1,024 new episode seeds.

| Editor | Blind | Feedback | Difference (pp) |
| --- | ---: | ---: | ---: |
| GPT-OSS-120B | 32.55% | 32.06% | −0.49 |
| N0.5 Flash | 31.76% | 32.30% | +0.54 |
| DeepSeek V4 Flash | 33.07% | 32.38% | −0.69 |
| MiniMax M2.5 | 33.82% | 31.81% | −2.01 |

Across 36 pairs, feedback won 12, lost 13 and tied 11. The average change was −0.66 percentage points. The central 95% of an exploratory resampling of search repeats ranged from −1.42 to +0.09 points. These runs give little evidence of a consistent benefit from showing scores. They do not establish a general ranking of the editors.

[Control protocol](experiments/feedback-control/PROTOCOL.md) · [Results](experiments/feedback-control/summary.json) · [Reproduction](experiments/feedback-control/README.md) · [All experiments](experiments/README.md) · [Terms](NOTICE.md)

## Repository layout

- `src/policy_surgery/` — shared simulator, policy ops, evaluation, acceptance gates, rendering, and unified `policy-surgery` CLI; experiment runners live under `src/policy_surgery/experiments/`.
- `experiments/` — immutable retained evidence and protocols organized by experiment (`feedback-control/`, `search-comparison/`, `flash-interface/`, `deployment/`).
- `output/` — gitignored destination for reconstructed weights, fresh replays, analyses, figures, and videos.
- `tests/` — offline verification and regression suite.

## Earlier interactive search

How much do eleven more experiments buy? GPT-OSS-120B and Naive-N0.5-Flash each proposed twelve edits to the same pretrained LunarLander PPO actor per environment. Both could inspect tensor rows and see rollout feedback. The actor flies alone.

[Analysis plan](experiments/search-comparison/PROTOCOL.md) · [Frozen selections](experiments/search-comparison/choices.json) · [Paired episodes](experiments/search-comparison/episodes.json) · [Intervals](experiments/search-comparison/summary.json) · [Terms](NOTICE.md)

Each arrow compares the actor selected after one proposal with the actor selected after twelve. Each count uses the same 1,024 new test seeds.

| Environment | Original | GPT-OSS-120B | N0.5 Flash |
| --- | ---: | ---: | ---: |
| Crosswind | 63 | 129 → 129 | 57 → 104 |
| Reduced thrust | 810 | 805 → 875 | 804 → 853 |
| Combined | 34 | 34 → 34 | 34 → 29 |

The crosswind policies illustrate two different outcomes. Flash gained 47 landings over its first edit. GPT-OSS found its strongest eligible development candidate on the first try. One search per editor and environment cannot rank models reliably. The original idea comes from [Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/).

## Reproduce the comparison

Run from the repository root with Python 3.12 and uv. Downloading the pinned actor requires network access. Replaying saved editor turns requires no API credentials. Use a fresh output directory.

```sh
uv sync --frozen --extra weights
uv run --extra weights policy-surgery weights
uv run policy-surgery flash interactive output/search-replay
uv run policy-surgery comparison freeze output/matched output/search-replay
cmp experiments/search-comparison/choices.json output/matched/choices.json
uv run policy-surgery comparison test output/matched
cmp experiments/search-comparison/episodes.json output/matched/episodes.json
cmp experiments/search-comparison/summary.json output/matched/summary.json
uv run policy-surgery flash contact output/search-replay
uv run policy-surgery comparison export output/article
```

The freeze step checks all 72 proposals against the [GPT-OSS transcripts](experiments/deployment/control-objective-comparison-v1/search/) and [Flash responses](experiments/flash-interface/records/interactive/) and checks each valid actor digest. Two invalid GPT-OSS edits consumed slots. The evaluation stores one success indicator per seed in ascending order under changed and normal dynamics. The export command uses ffmpeg and the retained records. It selects the first crosswind episode for each editor where only that editor’s policy landed.

NaiveAI provided API credits for N0.5 Flash.

## Earlier experiments

The [original deployment study](experiments/deployment/REPORT.md) and [Flash interface experiments](experiments/flash-interface/README.md) used separate approval rules. The comparison above evaluates the search paths directly.

<details>
<summary>Original deployment results, reproduction and research tools</summary>

## Reproduce

Python 3.12 and [uv](https://docs.astral.sh/uv/), from this checkout:

```sh
uv sync --frozen
uv run policy-surgery verify
uv run policy-surgery reproduce
```

After installation, both commands run offline without credentials or weight
downloads. Results go to `output/analysis/` as CSV, JSON, and Markdown; retained
measurements are unchanged.

## Results

All rows use 256 held-out episodes. Intervals are descriptive paired 95% bootstrap
bounds; gains are percentage points.

| Condition / LLM objective / search seed | Base → edited successes | Gain [95% interval] |
| --- | ---: | ---: |
| Reversed thrusters | 0 → 226 | +88.3 [+84.4, +92.2] |
| Crosswind / success / 0 | 25 → 40 | +5.9 [+0.8, +11.3] |
| Crosswind / return / 1 | 25 → 36 | +4.3 [−0.4, +9.0] |
| Crosswind / return / 2 | 25 → 36 | +4.3 [0.0, +9.0] |
| Reduced thrust / success / 1 | 207 → 216 | +3.5 [−0.4, +7.4] |

Reversal is an exact action permutation specific to reversed thrusters. Of the
four harder-condition policies that passed approval, only one final interval
excludes zero. No combined-dynamics repair qualified. Four provider-limited
searches remain in the records. One target and three search seeds do not establish
an advantage over PPO adaptation, other optimizers, or across-policy generalization.

## More commands

<details>
<summary>Rebuild figures and demos, verify replays, or run new experiments</summary>

### Weights, figures, and demos

```sh
uv sync --frozen --extra weights --extra figures
uv run policy-surgery weights
uv run policy-surgery verify --replay
uv run policy-surgery figures
SDL_VIDEODRIVER=dummy uv run policy-surgery render
```

`weights` downloads the pinned upstream actor and reconstructs the exact edits,
checking tensor hashes. `verify --replay` checks 384 candidate episodes and 36
deployments: 420 simulator replays. No inference calls are made. Figures and four
fixed-seed demos go to `output/`; rendering requires `ffmpeg`. Upstream weight
terms are separate, and reconstructed checkpoints stay out of Git.

### New runs

```sh
uv sync --frozen --extra weights --extra inference
# Authenticate Prime, or set PRIME_API_KEY privately in your shell.
uv run policy-surgery run --output output/new-campaign --max-cost 5 --workers 1
```

This command buys inference under the explicit cumulative USD cap. It freezes
settings and current model prices before dispatch. Unknown outcomes retain budget
reservations. Existing results cannot be overwritten; provider sampling can make
fresh runs differ. Low-level operations: `policy-surgery experiment --help`.

</details>

## Experiment protocol

<details>
<summary>Read the protocol, evaluation rules, and retained-record reference</summary>

The target has 4,996 parameters: `8 → tanh(64) → tanh(64) → 4 logits`, argmax
actions, no observation normalization. Its pinned upstream revision is recorded
in [NOTICE.md](NOTICE.md). Evaluation uses Gymnasium 1.4.0 LunarLander-v3.
The editor sees disclosed dynamics changes and development feedback, can inspect
weights, and proposes numeric edits. Every candidate starts from the original
policy; each search allows 12 candidates and 28 tool turns.

The harder-condition campaign contains 18 LLM runs: reduced thrust, crosswind,
and combined perturbations × return/success objectives × three search seeds.
The success objective also targets original-dynamics retention. Auxiliary controls
bring the original campaign to 36 runs; all controls and failures are retained.

| Phase | Episodes | Seeds |
| --- | ---: | ---: |
| Development | 64 | 50000–50063 |
| Selection | 64 | 60000–60063 |
| Approval | 256 | 61000–61255 |
| Final test | 256 | 62000–62255 |

Success requires both grounded legs inside the helipad, the body at rest, and no
crash within 1,000 steps. Selection requires ≥5 pp gain and ≤5 pp nominal loss.
Approval requires ≥5 pp gain, a positive task-gain lower bound, and nominal-gain
lower bound ≥−5 pp, using 20,000 paired resamples and Bonferroni alpha 0.05/72.
Rejection deploys the base policy. Final intervals are unadjusted; shared episode
seeds are not independent replications across policies.

Exact settings, prompts, edits, decisions, and episodes live in
`experiments/deployment/`. `experiments/deployment/provenance/` preserves source
bytes authenticated by the acquisition manifest. Historical reports describe
earlier campaigns and retain their original names and conclusions:
[Completion analysis](experiments/deployment/REPORT.md),
[Objective campaign](experiments/deployment/control-objective-comparison-v1/REPORT.md),
and [Approval and final test](experiments/deployment/control-objective-comparison-gate-v1/REPORT.md).
Use the results above and `policy-surgery reproduce` for the current account.

### Retained article artifacts

[`experiments/deployment/article-assets/`](experiments/deployment/article-assets/)
preserves the editable
[completion-effects](experiments/deployment/article-assets/completion-effects.svg) and
[paired-outcomes](experiments/deployment/article-assets/paired-outcomes.svg) figures, plus the
[Reversal replay](experiments/deployment/article-assets/reversal-llm.json) used by the
website's two-policy demo. These exact exports were moved from the website on
10 November 2026. The JSON records both actor hashes and episode traces; it is
an illustrative replay, separate from the 256-start evaluation. Regenerated
figures and videos still go to `output/`. The website retains only embedded
images, videos, and posters.

</details>

## Development

```sh
uv sync --frozen --group dev
uv run pytest -q
uv run ruff check src tests
uv run ruff format --check src tests
```

`src/policy_surgery/` holds the code, `tests/` the checks, and `experiments/` the
retained evidence. Generated outputs, weights, new runs, and author tooling stay
ignored.

Code: MIT. Author-created records and media: CC BY 4.0. See [NOTICE.md](NOTICE.md)
and [CITATION.cff](CITATION.cff).

## Citation

<!-- BEGIN generated citations -->

```bibtex
@misc{bodadearticlepolicysurgery,
  author = {Bodade, Ayush},
  title = {{You Don’t Need Astra to Edit a Model’s Weights}},
  year = {2026},
  month = {11},
  day = {03},
  date = {2026-11-03},
  howpublished = {Latent Paths},
  url = {https://www.latentpaths.com/writings/policy-surgery},
  note = {Blog post}
}
```

<!-- END generated citations -->

</details>
