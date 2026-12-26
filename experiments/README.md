# Policy Surgery Experiments

All retained protocols, model proposals, frozen selections, and episode measurements live here, organized by research question. Source code lives under [`src/policy_surgery/`](../src/policy_surgery/); generated replays, weights, figures, and videos go to the ignored `output/` directory.

| Directory | Question | Runner package | CLI group |
| --- | --- | --- | --- |
| [`feedback-control/`](feedback-control/README.md) | Does seeing earlier rollout scores help 4 editors across 36 matched pairs (1,024 unseen seeds)? | `policy_surgery.experiments.feedback_control` | `policy-surgery feedback` |
| [`search-comparison/`](search-comparison/PROTOCOL.md) | How much do 11 more interactive proposals buy GPT-OSS-120B and N0.5 Flash (1,024 unseen seeds)? | `policy_surgery.experiments.search_comparison` | `policy-surgery comparison` |
| [`flash-interface/`](flash-interface/README.md) | How does N0.5 Flash behave under interactive vs. batched editing, plus the crosswind ablation and leg-contact audit? | `policy_surgery.experiments.flash_interface` | `policy-surgery flash` |
| [`deployment/`](deployment/REPORT.md) | Original 36-run objective-comparison campaign, completion-gated approval, reversal replay, and retained provenance archive | `policy_surgery.experiments.deployment` | `policy-surgery verify` / `reproduce` / `run` |
