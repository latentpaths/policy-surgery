# Policy Surgery with N0.5 Flash

The original campaign remains frozen. This follow-up uses the same actor, simulator, completion metric and approval functions, with one batched search and a narrower interface. Flash could rescale or offset inputs and outputs and permute action rows. It saw the fault descriptions and aggregate development counts. It did not see tensors or choose the approval criteria.

[First proposals](records/round1.json) · [Development feedback](records/feedback.json) · [Revision](records/round2.json) · [Selection](records/selection.json) · [Approval](records/approval.json) · [Final](records/final.json)

The editor submitted one reversal and two batches of six candidates per other condition. Development used seeds 50000–50063, selection 60000–60063, approval 61000–61255 and final evaluation 62000–62255. Each bit in a record is a success indicator in ascending seed order. Every edit starts from the same base. Approval retains the original conservative alpha of 0.05/72. Failed selection or approval restores the base. Reversal is context-specific and exempt from nominal retention.

| Condition | Base | Deployed | Decision |
| --- | ---: | ---: | --- |
| Reversed thrusters | 0 | 211 | Approved |
| Reduced thrust | 207 | 207 | No selection |
| Crosswind | 25 | 36 | Approved |
| Combined changes | 6 | 6 | No selection |

All counts are out of 256. The reversal tensor digest and [all 226 successes on the earlier panel](records/original-panel.json) match the original 22000–22255 demonstration exactly. The crosswind gain is 4.30 percentage points (paired 95% interval −0.39 to 9.38). These runs do not rank language models.

## Secondary comparison

After the final test, I separated the two operations of the approved crosswind edit on 1,024 further starts, seeds 73000–74023. The policy remained frozen. The table gives successes under wind and normal conditions. [Paired records](records/factorial.json) include 20,000-resample percentile intervals.

| Operations | Wind | Normal |
| --- | ---: | ---: |
| Neither | 65 | 887 |
| Inputs | 139 | 897 |
| Outputs | 74 | 936 |
| Both | 171 | 944 |

![Paired gains and losses](crosswind.png)

## Replay from the repository root

Prepare the original actor with the main README's weights command. No API key is needed to replay saved proposals. For a new search, use a fresh directory, set NAIVEAI_API_KEY privately and replace each copy command with `uv run python -m flash.propose output/flash N` for the corresponding round. Live calls spend credits. The secondary comparison checks the specific retained operations.

```sh
mkdir -p output/flash
cp flash/records/round1.json output/flash/
uv run python -m flash.run output/flash develop
cp flash/records/round2.json output/flash/
uv run python -m flash.run output/flash final
uv run python -m flash.ablate output/flash
diff -r flash/records output/flash
```

Rebuild the figure with a local sibling website build and `uv run --no-project --with pillow --with fonttools --with brotli --with numpy python flash/figure.py`.

Paid collaboration with NaiveAI, which provided API credits.
