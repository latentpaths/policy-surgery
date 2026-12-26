# Policy Surgery with N0.5 Flash

## Interactive search

I replayed the original GPT-OSS success-guided editor inputs for search seed 0 with N0.5 Flash. Each condition had one search with up to 28 tool turns, 12 candidates and 8,192 output tokens per call. The API received no random seed. Flash could inspect tensors, set weights and evaluate the original actor with proposed edits. Only development feedback went back to the editor. Invalid JSON consumed a turn. All three searches evaluated 12 candidates.

| Condition | Selection landings | Approval landings | Decision |
| --- | --- | --- | --- |
| Reduced thrust | 50 → 58 | 213 → 227 | Gain lower bound below zero |
| Crosswind | 3 → 10 | 12 → 35 | Nominal lower bound below −5 pp |
| Combined | No eligible improvement of 5 pp | — | No selection |

Selection used 64 paired starts and approval used 256. The same rules and seed ranges below apply to both interfaces. All three interactive runs reverted to the original actor for the final test. The two interfaces differ in feedback frequency and access to weights. Their results cannot isolate either factor.

[Model responses and evaluation records](records/interactive/) · [Original prompts and development inputs](../deployment/control-objective-comparison-v1/search/)

One edit attempted to prevent side-engine firing during leg contact. It landed on 57 of 64 development starts, up from 51. A [replay](../../src/policy_surgery/experiments/flash_interface/contact.py) counted 445 side-engine actions in 3,132 contact steps across 61 episodes. The editor modified unit 63 in two distinct hidden layers without changing the matrix connecting them.

From the repository root, prepare the base actor per the main README. These commands use the saved responses offline in a fresh directory. Appending `--live` to the first command spends API credits on a new search with `NAIVEAI_API_KEY` set. The contact check applies only to the retained proposal.

```sh
uv run policy-surgery flash interactive output/interactive-check
uv run policy-surgery flash contact output/interactive-check
for stage in selection approval final; do
  cmp experiments/flash-interface/records/interactive/$stage.json output/interactive-check/$stage.json
done
```

## Batched search

The batched experiment uses the same actor, simulator, completion metric and approval functions, with one batched search and a narrower interface. Flash could rescale or offset inputs and outputs and permute action rows. It saw the fault descriptions and aggregate development counts. It did not see tensors or choose the approval criteria.

[First proposals](records/round1.json) · [Development feedback](records/feedback.json) · [Revision](records/round2.json) · [Selection](records/selection.json) · [Approval](records/approval.json) · [Final](records/final.json)

The editor submitted one reversal and two batches of six candidates per other condition. Development used seeds 50000–50063, selection 60000–60063, approval 61000–61255 and final evaluation 62000–62255. Each bit in a record is a success indicator in ascending seed order. Every edit starts from the same base. Approval retains the original conservative alpha of 0.05/72. Failed selection or approval restores the base. Reversal is context-specific and exempt from nominal retention.

| Condition | Base | Deployed | Decision |
| --- | ---: | ---: | --- |
| Reversed thrusters | 0 | 211 | Approved |
| Reduced thrust | 207 | 207 | No selection |
| Crosswind | 25 | 36 | Approved |
| Combined changes | 6 | 6 | No selection |

All counts are out of 256. The reversal tensor digest and [all 226 successes on the earlier panel](records/original-panel.json) match the original 22000–22255 demonstration exactly. The crosswind gain is 4.30 percentage points (paired 95% interval −0.39 to 9.38). These runs do not rank language models.

### Crosswind ablation

After the final test, I separated the two operations of the approved crosswind edit on 1,024 further starts, seeds 73000–74023. The policy remained frozen. The table gives successes under wind and normal conditions. [Paired records](records/factorial.json) include 20,000-resample percentile intervals.

| Operations | Wind | Normal |
| --- | ---: | ---: |
| Neither | 65 | 887 |
| Inputs | 139 | 897 |
| Outputs | 74 | 936 |
| Both | 171 | 944 |

![Paired gains and losses](crosswind.png)

## Replay the batched experiment

Prepare the original actor with the main README's `weights` command. No API key is needed to replay saved proposals. For a new search, use a fresh directory, set `NAIVEAI_API_KEY` privately and replace each copy command with `uv run policy-surgery flash propose output/flash N` for the corresponding round. Live calls spend credits. The secondary comparison checks the specific retained operations.

```sh
mkdir -p output/flash
cp experiments/flash-interface/records/round1.json output/flash/
uv run policy-surgery flash batched output/flash develop
cp experiments/flash-interface/records/round2.json output/flash/
uv run policy-surgery flash batched output/flash final
uv run policy-surgery flash ablate output/flash
for record in experiments/flash-interface/records/*.json; do cmp "$record" "output/flash/${record##*/}"; done
```

NaiveAI provided API credits for N0.5 Flash.
