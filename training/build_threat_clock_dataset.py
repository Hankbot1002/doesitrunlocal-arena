#!/usr/bin/env python3
"""Build Threat-Clock v3.1 SFT + counterfactual/same-match SimPO dataset (Catan + Hold'em + Liar's Dice + BASELOAD)."""

from __future__ import annotations

import argparse
from collections import defaultdict
import glob
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

ARENA_DIR = Path(__file__).resolve().parents[1] / "arena"
if str(ARENA_DIR) not in sys.path:
    sys.path.insert(0, str(ARENA_DIR))

from adapters import make_env
from run_arena_game import _heuristic_pick, build_universal_prompt
from threat_clock import (
    _short_action_label,
    extract_threat_clock,
    format_threat_clock_reason,
    score_counterfactual_action,
)

DEFAULT_OUT_DIR = Path(
    os.environ.get("DIRL_DATASET_OUT", "./datasets/threat-clock-v3.1")
)
DEFAULT_BASELOAD_GLOB = os.environ.get(
    "DIRL_BASELOAD_GLOB", "./trajectories/ctrl-eval-*.jsonl"
)
PILOT_GAMES = ("catan", "holdem", "liars_dice")
HELD_OUT_GAMES = ["diplomacy"]
TARGET_REPLAY_RATIO = 0.135

_DISRUPT_KEY_HINTS = (
    "covert",
    "whisper",
    "basilisk",
    "pacific",
    "grayzone",
    "sabotage",
    "disrupt",
    "strike",
    "sanction",
    "freeze",
    "embargo",
    "hack",
)
_CLOSING_KEY_HINTS = (
    "frontier",
    "orbital",
    "grid",
    "audit",
    "council",
    "annex",
    "sov0",
)
_DISRUPT_REASON_HINTS = (
    "disrupt",
    "sabotage",
    "block",
    "freeze",
    "leader",
    "deny",
    "denial",
    "cut",
    "lock",
    "close",
    "audit",
    "hegemon",
    "strike",
    "clock",
)


def build_anti_forgetting_replay_pool() -> list[dict[str, Any]]:
    """Return 48 deterministic, self-contained math/logic/coding Q&A replay items."""
    raw_items: list[tuple[str, str, str]] = [
        # --- Math (16) ---
        (
            "math",
            "Solve for x: 7x - 19 = 3x + 25.",
            "Subtract 3x from both sides to get 4x - 19 = 25. Add 19 to get 4x = 44, so x = 11.",
        ),
        (
            "math",
            "What is the sum of all integers from 1 to 100 inclusive?",
            "Using Gauss's formula n(n + 1)/2 with n = 100 gives 100 * 101 / 2 = 5050.",
        ),
        (
            "math",
            "Two fair 6-sided dice are rolled. What is the probability their sum is 7?",
            "There are 6 favorable outcomes: (1,6),(2,5),(3,4),(4,3),(5,2),(6,1) out of 36 total, so 6/36 = 1/6.",
        ),
        (
            "math",
            "A stock rises 25% on Monday and falls 20% on Tuesday. What is the net percentage change?",
            "1.00 * 1.25 * 0.80 = 1.00, so the net change is 0%.",
        ),
        (
            "math",
            "Compute log2(512) + log3(81).",
            "Since 2^9 = 512 and 3^4 = 81, log2(512) + log3(81) = 9 + 4 = 13.",
        ),
        (
            "math",
            "How many distinct 3-person committees can be chosen from 8 people?",
            "C(8, 3) = (8 * 7 * 6) / (3 * 2 * 1) = 56.",
        ),
        (
            "math",
            "Find the greatest common divisor (GCD) of 252 and 198.",
            "252 = 198*1 + 54; 198 = 54*3 + 36; 54 = 36*1 + 18; 36 = 18*2 + 0. Thus GCD = 18.",
        ),
        (
            "math",
            "What is the derivative of f(x) = 3x^4 - 5x^2 + 7x - 2?",
            "Applying the power rule term by term gives f'(x) = 12x^3 - 10x + 7.",
        ),
        (
            "math",
            "If a fair coin is flipped 4 times, what is the probability of getting at least one head?",
            "The complement (all tails) has probability (1/2)^4 = 1/16, so at least one head is 1 - 1/16 = 15/16.",
        ),
        (
            "math",
            "Find the area of a right triangle with hypotenuse 13 and one leg 5.",
            "The other leg is sqrt(13^2 - 5^2) = sqrt(144) = 12. Area = (1/2) * 5 * 12 = 30.",
        ),
        (
            "math",
            "Evaluate 17^2 mod 10.",
            "17 mod 10 = 7, and 7^2 = 49, so 17^2 mod 10 = 9.",
        ),
        (
            "math",
            "A geometric series starts at 8 with common ratio 1/2. What is its infinite sum?",
            "S = a / (1 - r) = 8 / (1 - 1/2) = 16.",
        ),
        (
            "math",
            "If 3x + 2y = 18 and x - y = 1, find (x, y).",
            "From x = y + 1, substitute: 3(y + 1) + 2y = 18 -> 5y = 15 -> y = 3, so x = 4. Solution: (4, 3).",
        ),
        (
            "math",
            "What is the expected value of a single roll of a fair 6-sided die?",
            "E[X] = (1 + 2 + 3 + 4 + 5 + 6) / 6 = 21 / 6 = 3.5.",
        ),
        (
            "math",
            "What is the determinant of the 2x2 matrix [[4, 3], [2, 5]]?",
            "det = (4 * 5) - (3 * 2) = 20 - 6 = 14.",
        ),
        (
            "math",
            "How many trailing zeros does 25! have in base 10?",
            "Count factors of 5: floor(25/5) + floor(25/25) = 5 + 1 = 6 trailing zeros.",
        ),
        # --- Logic (16) ---
        (
            "logic",
            "All A are B. No B are C. Does it follow that no A are C?",
            "Yes. Every A is in B, and B is disjoint from C, so no A can be in C.",
        ),
        (
            "logic",
            "In a race, Maya finishes ahead of Liam, Noah finishes behind Liam, and Zoe finishes ahead of Maya. Order them 1st to 4th.",
            "Zoe > Maya > Liam > Noah. So 1st: Zoe, 2nd: Maya, 3rd: Liam, 4th: Noah.",
        ),
        (
            "logic",
            "If it rains, the ground gets wet. The ground is not wet. What can we conclude?",
            "By modus tollens (~Q and P->Q implies ~P), it did not rain.",
        ),
        (
            "logic",
            "Three boxes are labeled 'Apples', 'Oranges', and 'Mixed'. Every label is wrong. You draw one fruit from 'Mixed' and get an apple. What is inside each box?",
            "'Mixed' cannot be mixed, so it holds Apples. 'Oranges' cannot hold oranges or apples (taken), so it holds Mixed. 'Apples' must hold Oranges.",
        ),
        (
            "logic",
            "A bat and a ball cost $1.10 together. The bat costs $1.00 more than the ball. How much does the ball cost?",
            "Let ball = b. Then b + (b + 1.00) = 1.10 -> 2b = 0.10 -> b = $0.05.",
        ),
        (
            "logic",
            "You have 8 identical-looking coins, one slightly heavier, and a balance scale. What is the minimum weighings needed to guarantee finding it?",
            "2 weighings: weigh 3 vs 3 (if balanced, weigh the remaining 2; if unbalanced, weigh 1 vs 1 from the heavier 3).",
        ),
        (
            "logic",
            "What is the negation of the statement: 'Every server is online and all queues are empty'?",
            "By De Morgan's law: 'At least one server is offline, or at least one queue is non-empty.'",
        ),
        (
            "logic",
            "Five houses sit in a row. Red is left of Blue, Green is right of Blue, Yellow is left of Red, and White is between Red and Blue. List left to right.",
            "Yellow, Red, White, Blue, Green.",
        ),
        (
            "logic",
            "If P -> Q is true and Q -> R is false, what are the truth values of P, Q, and R?",
            "For Q -> R to be false, Q must be True and R must be False. Since Q is True, P -> Q is true for either P=True or P=False.",
        ),
        (
            "logic",
            "Two players take turns removing 1, 2, or 3 stones from a pile of 12; the player who takes the last stone wins. Should the first player take stones, and how many?",
            "Positions divisible by 4 are losing. Starting at 12 (a multiple of 4), the first player loses against optimal play regardless of taking 1, 2, or 3.",
        ),
        (
            "logic",
            "A snail climbs 3 meters up a 10-meter wall each day and slips 2 meters each night. On which day does it reach the top?",
            "After 7 days/nights it is at 7m. On Day 8 it climbs 3m to 10m and reaches the top before slipping.",
        ),
        (
            "logic",
            "Exactly one of Alice, Bob, or Carol broke a vase. Alice says 'Bob did it.' Bob says 'Carol did it.' Carol says 'Bob is lying.' Only one speaks the truth. Who broke it?",
            "If Alice broke it, Alice=False, Bob=False, Carol=True (exactly one true). Checking Bob or Carol yields 2 truths or contradiction. Thus Alice broke it.",
        ),
        (
            "logic",
            "If all widgets are gadgets and some gadgets are fragile, must some widgets be fragile?",
            "No. The fragile gadgets could all be non-widget gadgets.",
        ),
        (
            "logic",
            "What is the contrapositive of: 'If a graph is a tree, then it is connected'?",
            "'If a graph is not connected, then it is not a tree.'",
        ),
        (
            "logic",
            "Four cards show A, D, 4, 7 (letter on one side, number on the other). Which cards must you flip to test: 'Every vowel has an even number on the back'?",
            "Flip 'A' (must be even) and '7' (must not be a vowel). 'D' and '4' cannot falsify the rule.",
        ),
        (
            "logic",
            "In a single-elimination tournament with 64 players, how many matches are played to crown one champion?",
            "Every match eliminates 1 player; eliminating 63 players requires exactly 63 matches.",
        ),
        # --- Coding / Algorithms (16) ---
        (
            "coding",
            "What is the worst-case time complexity of binary search on a sorted array of length n, and why?",
            "O(log n), because each comparison halves the remaining search interval.",
        ),
        (
            "coding",
            "Write a concise Python function `two_sum(nums, target)` that returns indices of two numbers summing to target in O(n) time.",
            "```python\ndef two_sum(nums, target):\n    seen = {}\n    for i, x in enumerate(nums):\n        if target - x in seen:\n            return (seen[target - x], i)\n        seen[x] = i\n    return None\n```",
        ),
        (
            "coding",
            "Why is `dict` lookup O(1) average time in Python, and when can it degrade?",
            "Hash tables map keys via hash(key) to array slots for O(1) average access; adversarial or poor hashes causing many collisions can degrade lookups toward O(n).",
        ),
        (
            "coding",
            "Write a Python function `is_palindrome(s)` that checks if an alphanumeric-normalized string is a palindrome.",
            "```python\ndef is_palindrome(s: str) -> bool:\n    cleaned = [c.lower() for c in s if c.isalnum()]\n    return cleaned == cleaned[::-1]\n```",
        ),
        (
            "coding",
            "What data structure turns Dijkstra's shortest-path algorithm from O(V^2) into O((V + E) log V)?",
            "A binary min-heap (priority queue) storing (distance, vertex) pairs.",
        ),
        (
            "coding",
            "Write a Python function `merge_intervals(intervals)` to merge overlapping `[start, end]` intervals.",
            "```python\ndef merge_intervals(intervals):\n    out = []\n    for s, e in sorted(intervals):\n        if not out or s > out[-1][1]:\n            out.append([s, e])\n        else:\n            out[-1][1] = max(out[-1][1], e)\n    return out\n```",
        ),
        (
            "coding",
            "In Python, why is `def f(x, items=[]):` a bug, and how do you fix it?",
            "Mutable default arguments are evaluated once at function definition and shared across calls. Fix by defaulting `items=None` and initializing `items = [] if items is None else items`.",
        ),
        (
            "coding",
            "Write an iterative Python function to detect whether a directed graph (adjacency dict) has a cycle using Kahn's topological sort.",
            "```python\nfrom collections import deque\ndef has_cycle(adj):\n    indeg = {u: 0 for u in adj}\n    for u in adj:\n        for v in adj[u]:\n            indeg[v] = indeg.get(v, 0) + 1\n    q = deque([u for u, d in indeg.items() if d == 0])\n    visited = 0\n    while q:\n        u = q.popleft()\n        visited += 1\n        for v in adj.get(u, []):\n            indeg[v] -= 1\n            if indeg[v] == 0:\n                q.append(v)\n    return visited != len(indeg)\n```",
        ),
        (
            "coding",
            "What is the difference between `os.replace(tmp, dst)` and writing directly to `dst`?",
            "`os.replace` atomically swaps the directory entry on POSIX filesystems so readers never observe a half-written file.",
        ),
        (
            "coding",
            "Write a Python function `max_subarray_sum(nums)` using Kadane's algorithm.",
            "```python\ndef max_subarray_sum(nums):\n    best = cur = nums[0]\n    for x in nums[1:]:\n        cur = max(x, cur + x)\n        best = max(best, cur)\n    return best\n```",
        ),
        (
            "coding",
            "Compare BFS vs DFS memory complexity on a balanced binary tree of N nodes.",
            "DFS uses O(log N) stack space (tree height), while BFS uses O(N) queue space for the widest level (~N/2 leaves).",
        ),
        (
            "coding",
            "Write a Python function `is_valid_parens(s)` supporting `()`, `[]`, and `{}`.",
            "```python\ndef is_valid_parens(s: str) -> bool:\n    pairs = {')': '(', ']': '[', '}': '{'}\n    stack = []\n    for ch in s:\n        if ch in '([{':\n            stack.append(ch)\n        elif ch in pairs:\n            if not stack or stack.pop() != pairs[ch]:\n                return False\n    return not stack\n```",
        ),
        (
            "coding",
            "What does `functools.lru_cache` do, and what requirement applies to its arguments?",
            "It memoizes function return values keyed by arguments for O(1) cache hits; all arguments must be hashable.",
        ),
        (
            "coding",
            "Write a Python function `quicksort(arr)` or explain its average vs worst-case complexity.",
            "Quicksort averages O(n log n) time via balanced partitioning and degrades to O(n^2) on worst-case pivot choices (e.g., already sorted with bad pivot).",
        ),
        (
            "coding",
            "In SQL, what is the difference between `INNER JOIN` and `LEFT JOIN`?",
            "`INNER JOIN` returns only rows matching in both tables; `LEFT JOIN` returns all rows from the left table with NULLs where the right table has no match.",
        ),
        (
            "coding",
            "Write a Python one-liner using `collections.Counter` to find the k most frequent elements in `nums`.",
            "```python\nfrom collections import Counter\ndef top_k(nums, k):\n    return [x for x, _ in Counter(nums).most_common(k)]\n```",
        ),
    ]

    records: list[dict[str, Any]] = []
    for idx, (cat, q, a) in enumerate(raw_items):
        records.append(
            {
                "messages": [
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": a},
                ],
                "meta": {
                    "game": "replay",
                    "category": cat,
                    "replay_id": f"replay-{idx:03d}",
                },
            }
        )
    return records


def _sample_game_states(
    game: str,
    target_states: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Roll out `game` against frozen heuristic/random closers and collect counterfactual states."""
    if game not in PILOT_GAMES:
        raise ValueError(f"Unsupported pilot game {game!r}; held out games: {HELD_OUT_GAMES}")
    if target_states <= 0:
        return []

    rng_offsets = {"catan": 101, "holdem": 202, "liars_dice": 303}
    seed_offsets = {"catan": 0, "holdem": 50000, "liars_dice": 100000}
    rng = random.Random(seed + rng_offsets[game])
    collected: list[dict[str, Any]] = []
    liar_overflow: list[dict[str, Any]] = []
    seen_prompts: set[str] = set()
    liar_best_count = 0
    liar_cap = (target_states + 1) // 2

    game_idx = 0
    max_games = max(40, target_states * 3)

    while len(collected) < target_states and game_idx < max_games:
        game_seed = seed + game_idx * 37 + seed_offsets[game]
        game_idx += 1
        if game == "catan":
            env = make_env("catan", num_players=4, max_actions=320)
        elif game == "holdem":
            env = make_env("holdem", num_players=4, num_hands=10)
        else:
            env = make_env("liars_dice", num_players=4, num_hands=5)
        env.reset(game_seed)

        candidates_in_match: list[dict[str, Any]] = []

        while not env.is_done():
            seat = env.current_player()
            if seat is None:
                break
            legal_acts = env.legal_actions(seat)
            if not legal_acts:
                break

            turn = env.turn_number()
            is_critical = len(legal_acts) >= 2
            if game == "catan" and env.game is not None:
                if env.game.state.is_initial_build_phase and turn >= 4:
                    is_critical = True
                elif env.game.state.is_initial_build_phase:
                    is_critical = False
                elif turn < 8:
                    is_critical = False

            if is_critical:
                faction, _ = env.seat_faction(seat)
                obs = env.observe(seat)
                prompt = build_universal_prompt(faction, seat, obs, legal_acts)
                if prompt not in seen_prompts:
                    clock_info = extract_threat_clock(env)
                    eval_acts = legal_acts if game == "liars_dice" else legal_acts[:16]
                    scored: list[tuple[float, int, str]] = []
                    for act_idx, label, raw_act in eval_acts:
                        sc = score_counterfactual_action(
                            env,
                            seat,
                            act_idx,
                            raw_action=raw_act,
                            action_label=label,
                        )
                        scored.append((sc, act_idx, label))
                    scored.sort(key=lambda x: (x[0], -x[1]), reverse=True)
                    best_score, best_idx, best_label = scored[0]
                    worst_score, worst_idx, worst_label = scored[-1]
                    if best_idx != worst_idx and best_score > worst_score + 1e-6:
                        seen_prompts.add(prompt)
                        lbl_up = best_label.upper()
                        leader_fid = env.seat_faction(clock_info["leader_seat"])[1].upper()
                        is_deny = (
                            seat != clock_info["leader_seat"]
                            and (
                                ("MOVE_ROBBER" in lbl_up and leader_fid in lbl_up)
                                or ("RAISE" in lbl_up)
                                or ("BET" in lbl_up)
                                or ("ALLIN" in lbl_up)
                                or ("LIAR" in lbl_up)
                            )
                        )
                        candidates_in_match.append(
                            {
                                "game": game,
                                "seed": game_seed,
                                "turn": turn,
                                "seat": seat,
                                "prompt": prompt,
                                "clock_info": clock_info,
                                "best_idx": best_idx,
                                "best_label": best_label,
                                "best_score": best_score,
                                "worst_idx": worst_idx,
                                "worst_label": worst_label,
                                "worst_score": worst_score,
                                "is_deny": is_deny,
                            }
                        )

            # Frozen closer policy: balanced rollout for diverse mid/late board states
            if game == "liars_dice":
                if len(legal_acts) >= 2 and legal_acts[-1][1] == "Liar" and rng.random() < 0.20:
                    chosen_idx = legal_acts[-1][0]
                else:
                    bid_pool = (
                        legal_acts[:-1]
                        if legal_acts[-1][1] == "Liar" and len(legal_acts) > 1
                        else legal_acts
                    )
                    chosen_idx = rng.choice(bid_pool[: min(4, len(bid_pool))])[0]
            elif rng.random() < 0.75:
                chosen_idx, _ = _heuristic_pick(legal_acts, rng)
            else:
                chosen_idx = rng.choice(legal_acts)[0]
            env.step(seat, legal_acts[chosen_idx - 1][2])

        # Prefer mid/late-game states from each match while preserving diversity
        if candidates_in_match:
            candidates_in_match.sort(
                key=lambda c: (c["turn"] >= 16, round(c["best_score"] - c["worst_score"], 4)),
                reverse=True,
            )
            take = min(len(candidates_in_match), max(3, (target_states - len(collected)) // 3 + 1))
            if game == "liars_dice":
                added_here = 0
                for cand in candidates_in_match:
                    if added_here >= take or len(collected) >= target_states:
                        break
                    is_liar_best = cand["best_label"].strip().upper() == "LIAR"
                    if is_liar_best and liar_best_count >= liar_cap:
                        liar_overflow.append(cand)
                        continue
                    collected.append(cand)
                    added_here += 1
                    if is_liar_best:
                        liar_best_count += 1
            else:
                collected.extend(candidates_in_match[:take])

    if len(collected) < target_states and liar_overflow:
        collected.extend(liar_overflow[: target_states - len(collected)])

    return collected[:target_states]


def _make_records_from_samples(
    samples: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Convert sampled counterfactual states into SFT records and same-state SimPO pairs."""
    sft_rows: list[dict[str, Any]] = []
    simpo_rows: list[dict[str, Any]] = []

    for idx, item in enumerate(samples):
        clock_info = item["clock_info"]
        chosen_reason = format_threat_clock_reason(
            clock_info, item["best_label"], item["is_deny"]
        )
        chosen_json = json.dumps(
            {"action": item["best_idx"], "reason": chosen_reason},
            ensure_ascii=False,
        )

        leader = str(clock_info.get("leader_faction") or f"Seat {clock_info['leader_seat']}")
        clock_str = f"{float(clock_info['turns_to_close']):.1f}"
        short_worst = _short_action_label(item["worst_label"])
        rejected_reason = (
            f"Played {short_worst} without countering leader {leader} (clock {clock_str}t)."
        )
        words = rejected_reason.split()
        if len(words) >= 20:
            rejected_reason = " ".join(words[:18]).rstrip(",;:") + "."
        rejected_json = json.dumps(
            {"action": item["worst_idx"], "reason": rejected_reason},
            ensure_ascii=False,
        )

        sft_rows.append(
            {
                "messages": [
                    {"role": "user", "content": item["prompt"]},
                    {"role": "assistant", "content": chosen_json},
                ],
                "meta": {
                    "game": item["game"],
                    "seed": item["seed"],
                    "turn": item["turn"],
                    "seat": item["seat"],
                    "leader_seat": clock_info["leader_seat"],
                    "turns_to_close": clock_info["turns_to_close"],
                    "chosen_action": item["best_idx"],
                    "counterfactual_score": item["best_score"],
                },
            }
        )
        simpo_rows.append(
            {
                "prompt": item["prompt"],
                "chosen": chosen_json,
                "rejected": rejected_json,
                "game": item["game"],
                "stateId": f"{item['game']}-s{item['seed']}-t{item['turn']}-{idx}",
                "seat": item["seat"],
                "turn": item["turn"],
                "chosenAction": item["best_idx"],
                "rejectedAction": item["worst_idx"],
                "chosenScore": item["best_score"],
                "rejectedScore": item["worst_score"],
                "margin": round(item["best_score"] - item["worst_score"], 6),
            }
        )

    return sft_rows, simpo_rows


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        if val is None or isinstance(val, bool):
            return default
        return int(val)
    except (TypeError, ValueError):
        return default


def _format_baseload_completion(
    row: dict[str, Any], allow_empty_nums: bool = False
) -> str | None:
    """Format a BASELOAD row matching its prompt schema (`action` if blocking else `actions`)."""
    raw_nums = row.get("chosenNums")
    if not isinstance(raw_nums, list):
        raw_nums = []
    nums: list[int] = []
    for item in raw_nums:
        try:
            nums.append(int(item))
        except (TypeError, ValueError):
            continue
    if not nums and not allow_empty_nums:
        return None
    reason = " ".join(str(row.get("reason") or "").split())
    if not reason and not allow_empty_nums:
        return None
    if not reason:
        reason = "Suboptimal turn without threat-clock counterplay."
    if bool(row.get("blocking")):
        payload: dict[str, Any] = {"action": nums[0] if nums else 0, "reason": reason}
    else:
        payload = {"actions": nums[:2], "reason": reason}
    return json.dumps(payload, ensure_ascii=False)


def _baseload_priority_key(row: dict[str, Any]) -> tuple[Any, ...]:
    """Rank BASELOAD winning turns by model quality and Threat-Clock / disrupt / closing signal."""
    model_low = str(row.get("model") or "").lower()
    if "grok" in model_low:
        model_tier = 3
    elif "inkling-2-mini" in model_low and "base" not in model_low:
        model_tier = 2
    elif "inkling" in model_low:
        model_tier = 1
    else:
        model_tier = 0

    keys_str = " ".join(str(k).lower() for k in (row.get("chosenKeys") or []))
    reason_low = str(row.get("reason") or "").lower()

    has_disrupt = int(
        any(h in keys_str for h in _DISRUPT_KEY_HINTS)
        or any(h in reason_low for h in _DISRUPT_REASON_HINTS)
    )
    has_closing = int(any(h in keys_str for h in _CLOSING_KEY_HINTS))
    turn = _safe_int(row.get("turn"), 0)
    late_turn = int(turn >= 12)
    final_score = _safe_int(row.get("finalScore"), 0)
    score_at_turn = _safe_int(row.get("scoreAtTurn"), 0)

    return (
        model_tier,
        has_disrupt + has_closing + late_turn,
        late_turn,
        has_disrupt,
        turn,
        final_score,
        score_at_turn,
        str(row.get("matchId") or ""),
        str(row.get("factionId") or ""),
    )


def _load_baseload_rows(baseload_glob: str) -> list[dict[str, Any]]:
    """Load clean single-decision BASELOAD trajectory rows from globbed JSONL files."""
    rows: list[dict[str, Any]] = []
    for path_str in sorted(glob.glob(baseload_glob)):
        p = Path(path_str)
        if not p.is_file():
            continue
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                text = line.strip()
                if not text:
                    continue
                try:
                    rec = json.loads(text)
                except json.JSONDecodeError:
                    continue
                if not isinstance(rec, dict):
                    continue
                prompt = str(rec.get("prompt") or "").strip()
                if not prompt or '"plans"' in prompt:
                    continue
                rows.append(rec)
    return rows


def _sample_baseload_sft_and_simpo(
    baseload_glob: str,
    target_rows: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Select up to `target_rows` legal winning BASELOAD SFT turns and matched same-match SimPO pairs."""
    if target_rows <= 0:
        return [], []

    raw_rows = _load_baseload_rows(baseload_glob)
    if not raw_rows:
        return [], []

    # 1. Clean legal winning SFT turns
    dedup_win: dict[tuple[str, str], dict[str, Any]] = {}
    for row in raw_rows:
        if row.get("finalWin") is not True or row.get("legal") is not True:
            continue
        comp = _format_baseload_completion(row, allow_empty_nums=False)
        if comp is None:
            continue
        key = (str(row["prompt"]).strip(), comp)
        prev = dedup_win.get(key)
        if prev is None or _baseload_priority_key(row) > _baseload_priority_key(prev):
            dedup_win[key] = row

    ranked_winners = sorted(dedup_win.values(), key=_baseload_priority_key, reverse=True)
    selected_winners = ranked_winners[:target_rows]

    sft_rows: list[dict[str, Any]] = []
    for row in selected_winners:
        comp = _format_baseload_completion(row, allow_empty_nums=False)
        if comp is None:
            continue
        sft_rows.append(
            {
                "messages": [
                    {"role": "user", "content": str(row["prompt"]).strip()},
                    {"role": "assistant", "content": comp},
                ],
                "meta": {
                    "game": "baseload",
                    "matchId": row.get("matchId"),
                    "turn": row.get("turn"),
                    "factionId": row.get("factionId"),
                    "model": row.get("model"),
                    "blocking": bool(row.get("blocking")),
                    "finalWin": True,
                    "finalScore": row.get("finalScore"),
                },
            }
        )

    # 2. Matched same-match winning vs losing SimPO pairs
    by_match: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in raw_rows:
        mid = str(row.get("matchId") or "").strip()
        if mid:
            by_match[mid].append(row)

    candidates_with_prio: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    seen_pairs: set[tuple[str, str, str]] = set()

    for mid, mrows in sorted(by_match.items()):
        winners = [
            r
            for r in mrows
            if r.get("finalWin") is True
            and r.get("legal") is True
            and _format_baseload_completion(r, allow_empty_nums=False) is not None
        ]
        losers = [
            r
            for r in mrows
            if r.get("finalWin") is False
            and _format_baseload_completion(r, allow_empty_nums=True) is not None
        ]
        if not winners or not losers:
            continue

        winners.sort(key=_baseload_priority_key, reverse=True)
        for w_row in winners:
            w_prompt = str(w_row["prompt"]).strip()
            w_comp = _format_baseload_completion(w_row, allow_empty_nums=False)
            if not w_comp:
                continue
            w_turn = _safe_int(w_row.get("turn"), 0)
            w_blk = bool(w_row.get("blocking"))
            w_nums = w_row.get("chosenNums")
            w_score = _safe_int(w_row.get("finalScore"), 0)

            scored_losers: list[tuple[tuple[int, int, int, int, int, int], dict[str, Any], str]] = []
            for l_row in losers:
                if bool(l_row.get("blocking")) != w_blk:
                    continue
                l_comp = _format_baseload_completion(l_row, allow_empty_nums=True)
                if not l_comp or l_comp == w_comp:
                    continue
                diff_nums = 0 if l_row.get("chosenNums") != w_nums else 1
                l_turn = _safe_int(l_row.get("turn"), 0)
                turn_diff = abs(w_turn - l_turn)
                in_window = 0 if turn_diff <= 2 else 1
                is_bad_tier = (
                    0
                    if (_safe_int(l_row.get("finalRank"), 99) in (3, 4) or l_row.get("legal") is False)
                    else 1
                )
                l_rank = _safe_int(l_row.get("finalRank"), 4)
                l_score = _safe_int(l_row.get("finalScore"), 0)
                scored_losers.append(
                    (
                        (diff_nums, in_window, is_bad_tier, turn_diff, -l_rank, l_score),
                        l_row,
                        l_comp,
                    )
                )

            if not scored_losers:
                continue
            scored_losers.sort(key=lambda x: x[0])
            _lkey, l_row, l_comp = scored_losers[0]
            pkey = (w_prompt, w_comp, l_comp)
            if pkey in seen_pairs:
                continue
            seen_pairs.add(pkey)

            l_turn = _safe_int(l_row.get("turn"), 0)
            l_score = _safe_int(l_row.get("finalScore"), 0)
            chosen_val = round(100000.0 + float(w_score), 2)
            rejected_val = round(float(l_score), 2)
            pair = {
                "prompt": w_prompt,
                "chosen": w_comp,
                "rejected": l_comp,
                "game": "baseload",
                "stateId": f"baseload-{mid}-t{w_turn}-{len(candidates_with_prio)}",
                "matchId": mid,
                "turn": w_turn,
                "rejectedTurn": l_turn,
                "chosenWin": True,
                "rejectedWin": False,
                "chosenScore": chosen_val,
                "rejectedScore": rejected_val,
                "margin": round(chosen_val - rejected_val, 2),
            }
            candidates_with_prio.append((_baseload_priority_key(w_row), pair))

    candidates_with_prio.sort(key=lambda x: x[0], reverse=True)
    simpo_rows = [pair for _prio, pair in candidates_with_prio[:target_rows]]
    return sft_rows, simpo_rows


def _stratified_split(
    rows: list[dict[str, Any]], eval_frac: float, rng: random.Random
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split a game's rows into train and eval sets."""
    shuffled = list(rows)
    rng.shuffle(shuffled)
    if len(shuffled) <= 1:
        return shuffled, []
    n_eval = max(1, round(len(shuffled) * eval_frac))
    n_eval = min(n_eval, len(shuffled) - 1)
    return shuffled[n_eval:], shuffled[:n_eval]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_dataset(
    out_dir: Path,
    catan_states: int = 120,
    holdem_states: int = 120,
    liars_dice_states: int = 80,
    baseload_rows: int = 80,
    baseload_glob: str = DEFAULT_BASELOAD_GLOB,
    seed: int = 20261130,
) -> dict[str, Any]:
    """Generate Threat-Clock v3.1 SFT train/eval, SimPO pairs, and stats.json."""
    rng = random.Random(seed)

    catan_samples = _sample_game_states("catan", catan_states, seed=seed)
    holdem_samples = _sample_game_states("holdem", holdem_states, seed=seed)
    liars_samples = _sample_game_states("liars_dice", liars_dice_states, seed=seed)

    catan_sft, catan_simpo = _make_records_from_samples(catan_samples)
    holdem_sft, holdem_simpo = _make_records_from_samples(holdem_samples)
    liars_sft, liars_simpo = _make_records_from_samples(liars_samples)
    baseload_sft, baseload_simpo = _sample_baseload_sft_and_simpo(
        baseload_glob=baseload_glob,
        target_rows=baseload_rows,
    )

    catan_train, catan_eval = _stratified_split(catan_sft, 0.10, rng)
    holdem_train, holdem_eval = _stratified_split(holdem_sft, 0.10, rng)
    liars_train, liars_eval = _stratified_split(liars_sft, 0.10, rng)
    baseload_train, baseload_eval = _stratified_split(baseload_sft, 0.10, rng)

    game_train = catan_train + holdem_train + liars_train + baseload_train
    game_eval = catan_eval + holdem_eval + liars_eval + baseload_eval

    # Anti-forgetting replay mix targeting ~13.5% (strictly within 12-15%)
    replay_pool = build_anti_forgetting_replay_pool()
    rng.shuffle(replay_pool)
    eval_pool_sz = max(4, len(replay_pool) // 10)
    replay_eval_pool = replay_pool[:eval_pool_sz]
    replay_train_pool = replay_pool[eval_pool_sz:]

    n_replay_train = max(1, round(len(game_train) * TARGET_REPLAY_RATIO / (1.0 - TARGET_REPLAY_RATIO)))
    n_replay_eval = max(1, round(len(game_eval) * TARGET_REPLAY_RATIO / (1.0 - TARGET_REPLAY_RATIO))) if game_eval else 0

    def _draw_replay(pool: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
        if k <= len(pool):
            return list(pool[:k])
        out = []
        for i in range(k):
            out.append(dict(pool[i % len(pool)]))
        return out

    replay_train = _draw_replay(replay_train_pool, n_replay_train)
    replay_eval = _draw_replay(replay_eval_pool, n_replay_eval)

    sft_train = game_train + replay_train
    sft_eval = game_eval + replay_eval
    simpo_pairs = catan_simpo + holdem_simpo + liars_simpo + baseload_simpo

    rng.shuffle(sft_train)
    rng.shuffle(sft_eval)
    rng.shuffle(simpo_pairs)

    # Strict validation assertions
    diplomacy_rows = sum(
        1
        for r in (sft_train + sft_eval)
        if str((r.get("meta") or {}).get("game", "")).lower() == "diplomacy"
    ) + sum(1 for r in simpo_pairs if str(r.get("game", "")).lower() == "diplomacy")
    if diplomacy_rows != 0:
        raise AssertionError(f"Expected 0 diplomacy rows, found {diplomacy_rows}")

    for i, row in enumerate(simpo_pairs):
        if row["chosen"] == row["rejected"]:
            raise AssertionError(f"SimPO pair {i} has identical chosen and rejected")
        if row["chosenScore"] <= row["rejectedScore"]:
            raise AssertionError(f"SimPO pair {i} does not strictly improve score")

    replay_ratio = round(len(replay_train) / max(1, len(sft_train)), 4)
    overall_replay_ratio = round(
        (len(replay_train) + len(replay_eval)) / max(1, len(sft_train) + len(sft_eval)),
        4,
    )

    stats: dict[str, Any] = {
        "version": "threat-clock-v3.1",
        "seed": seed,
        "pilot_games": list(PILOT_GAMES),
        "baseload_source": baseload_glob,
        "held_out_games": list(HELD_OUT_GAMES),
        "diplomacy_rows": diplomacy_rows,
        "replay_ratio": replay_ratio,
        "overall_replay_ratio": overall_replay_ratio,
        "totals": {
            "sft_train": len(sft_train),
            "sft_eval": len(sft_eval),
            "simpo_pairs": len(simpo_pairs),
            "replay_train": len(replay_train),
            "replay_eval": len(replay_eval),
        },
        "per_game": {
            "catan": {
                "states_sampled": len(catan_samples),
                "sft_train": len(catan_train),
                "sft_eval": len(catan_eval),
                "simpo_pairs": len(catan_simpo),
            },
            "holdem": {
                "states_sampled": len(holdem_samples),
                "sft_train": len(holdem_train),
                "sft_eval": len(holdem_eval),
                "simpo_pairs": len(holdem_simpo),
            },
            "liars_dice": {
                "states_sampled": len(liars_samples),
                "sft_train": len(liars_train),
                "sft_eval": len(liars_eval),
                "simpo_pairs": len(liars_simpo),
            },
            "baseload": {
                "states_sampled": len(baseload_sft),
                "sft_train": len(baseload_train),
                "sft_eval": len(baseload_eval),
                "simpo_pairs": len(baseload_simpo),
            },
            "diplomacy": {
                "states_sampled": 0,
                "sft_train": 0,
                "sft_eval": 0,
                "simpo_pairs": 0,
            },
            "replay": {
                "sft_train": len(replay_train),
                "sft_eval": len(replay_eval),
                "simpo_pairs": 0,
            },
        },
        "format_compatibility": {
            "trainer": "hegemon_train_lora.py",
            "sft_key": "messages",
            "dpo_keys": ["prompt", "chosen", "rejected"],
        },
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out_dir / "sft_train.jsonl", sft_train)
    _write_jsonl(out_dir / "sft_eval.jsonl", sft_eval)
    _write_jsonl(out_dir / "simpo_pairs.jsonl", simpo_pairs)
    (out_dir / "stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return stats


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Build Threat-Clock v3.1 SFT + counterfactual/same-match SimPO dataset."
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output dataset directory.",
    )
    ap.add_argument(
        "--catan-states",
        type=int,
        default=120,
        help="Target Catan decision states to sample.",
    )
    ap.add_argument(
        "--holdem-states",
        type=int,
        default=120,
        help="Target Hold'em decision states to sample.",
    )
    ap.add_argument(
        "--liars-dice-states",
        type=int,
        default=80,
        help="Target Liar's Dice decision states to sample.",
    )
    ap.add_argument(
        "--baseload-rows",
        type=int,
        default=80,
        help="Target clean winning BASELOAD turns (and matched same-match SimPO pairs).",
    )
    ap.add_argument(
        "--baseload-glob",
        type=str,
        default=DEFAULT_BASELOAD_GLOB,
        help="Glob pattern for BASELOAD ctrl-eval-v51 JSONL trajectories.",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=20261130,
        help="Deterministic RNG seed.",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    stats = build_dataset(
        out_dir=args.out_dir,
        catan_states=args.catan_states,
        holdem_states=args.holdem_states,
        liars_dice_states=args.liars_dice_states,
        baseload_rows=args.baseload_rows,
        baseload_glob=args.baseload_glob,
        seed=args.seed,
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
