"""Check the proposed side-thruster contact veto on actual development trajectories."""

import json
import sys
from pathlib import Path

from policy_surgery.evaluation import BASE_WEIGHTS
from policy_surgery.io import read_json, read_protocol
from policy_surgery.policy import Policy, apply_ops
from policy_surgery.world import CONDITIONS, episode


class ContactCounter:
    def __init__(self, actor):
        self.actor = actor
        self.contacts = self.firings = 0

    def act(self, obs):
        action = self.actor.act(obs)
        if obs[6] or obs[7]:
            self.contacts += 1
            self.firings += int(action in (1, 3))
        return action


def check(root: Path):
    root = Path(root)
    seeds = read_protocol(root)["development_seeds"]
    rows = read_json(root / "search/weak_main-llm-completion-seed0/candidates.json")
    row = next(r for r in rows if r["name"] == "contact_side_gate")
    actor = apply_ops(Policy.load(BASE_WEIGHTS), row["ops"])
    assert actor.digest() == row["actor_sha256"]
    policy = ContactCounter(actor)
    flights = successes = 0
    for seed in seeds:
        before = policy.firings
        result = episode(policy, CONDITIONS["weak_main"], seed)
        successes += int(result["goal_success"])
        flights += int(policy.firings > before)
    assert successes == len(seeds) * row["development"]["goal_success_rate"]
    return {
        "landings": successes,
        "episodes": len(seeds),
        "contact_steps": policy.contacts,
        "side_firings": policy.firings,
        "episodes_with_side_firing_on_contact": flights,
    }


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1])), indent=2))
