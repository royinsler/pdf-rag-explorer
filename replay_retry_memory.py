"""Replay logged eval runs through RetryMemory: how many retries would it have skipped?

Offline, no model calls. Reads the JSON that eval_agent.py writes and feeds each loop run, in file
order and in 200 shuffled orders, to a fresh in-memory RetryMemory with its default thresholds.

    python3 replay_retry_memory.py out4.json out5.json

Approximations, so read the numbers as an estimate:
  * a retry counts as "fixed" only when the run ended `verified` (a `degraded` run is assumed to
    keep the kinds it started with);
  * a skipped run's saving is its cost minus one average attempt (cost / attempts);
  * every question shares one memory scope.
`skipped_fixed` counts skipped runs whose retry ended `verified`, i.e. possible lost fixes. It does
not score answer quality: read those runs before concluding anything.
"""
import json
import random
import sys

from agent_memory import RetryMemory


def load(path):
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    return [row for rows in data.values() if isinstance(rows, list) for row in rows]


def replay(rows):
    memory = RetryMemory(":memory:")
    out = {"runs": 0, "retried": 0, "skipped": 0, "skipped_fixed": 0, "cost": 0.0, "saved": 0.0}
    for row in rows:
        loop = row["loop"]
        kinds = [finding.split(":")[0] for finding in loop["first_findings"]]
        if not kinds:  # a clean first attempt gives the memory nothing to decide
            continue
        attempts = loop["attempts"]
        out["runs"] += 1
        out["retried"] += attempts > 1
        out["cost"] += loop["cost"]
        hopeless = memory.judged_hopeless(kinds)
        if attempts > 1 and not memory.worth_retrying(kinds):
            out["skipped"] += 1
            out["skipped_fixed"] += loop["status"] == "verified"
            out["saved"] += loop["cost"] - loop["cost"] / attempts
            memory.record(kinds, kinds, retried=False, hopeless=hopeless)
        else:
            final = [] if loop["status"] == "verified" else kinds
            memory.record(kinds, final, retried=attempts > 1, hopeless=hopeless)
    return out, memory.stats()


def main(paths):
    for path in paths:
        rows = load(path)
        first, stats = replay(rows)
        print(path, {k: round(v, 5) if isinstance(v, float) else v for k, v in first.items()})
        print("  memory at the end:", stats)
        shuffled = []
        for seed in range(200):
            random.Random(seed).shuffle(rows)
            shuffled.append(replay(rows)[0])
        for key in ("skipped", "skipped_fixed"):
            values = [run[key] for run in shuffled]
            print(f"  {key} over 200 orders: min {min(values)}, mean {sum(values) / 200:.2f}, max {max(values)}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
