i gave two language models 12 tries each to fix the same LunarLander policy.

in crosswind, GPT-OSS found its best edit on try 1. N0.5 Flash found its best on try 9.

how much were the other 11 tries worth?

paid collaboration with NaiveAI

---

both models could inspect weights, propose an edit, run the simulator and read the rollout traces. no gradients. the edited PPO actor flew alone.

i froze the policy we’d have kept after each try, then flew them on 1,024 new starts.

---

crosswind landings, one try → twelve

GPT-OSS 129 → 129
Flash 57 → 104
original 63

with weaker thrust, both improved
GPT-OSS 805 → 875
Flash 804 → 853
original 810

combine wind, gravity and weaker thrust and neither beat the original.

---

my favorite edit came from Flash. it tried to disable the side engines after touchdown.

the policy landed more often. then i checked the actions. it still fired a side engine during ground contact in 61 of 64 development episodes.

---

one search per model per condition. enough to see what changed during these searches, too few to rank the models.

you can scrub through all twelve attempts here

https://www.latentpaths.com/writings/policy-surgery
