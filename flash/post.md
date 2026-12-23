i gave N0.5 Flash twelve tries to fix a LunarLander policy. in crosswind, its ninth edit landed 47 more times than its first on 1,024 new starts.

was it learning from the rollouts, or just getting more chances?

paid collaboration with NaiveAI

---

i ran a control with GPT-OSS, N0.5 Flash, DeepSeek V4 Flash and MiniMax M2.5.

each model proposed four edits. i forked the search there.

both copies got eight more tries. only one saw how its edits scored.

---

36 paired searches, three changes in physics. the branch with feedback won 12, lost 13 and tied 11.

blind 32.80%
feedback 32.14%

Flash averaged +0.54 percentage points with feedback. its three crosswind runs tell you why i’d be careful with that number.

---

extra landings with feedback, out of 1,024

run 1  −18
run 2  +50
run 3  −24

i'd have told a very different story if i'd only run the second one.

https://www.latentpaths.com/writings/policy-surgery
