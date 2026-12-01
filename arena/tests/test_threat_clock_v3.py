"""Unit tests for Threat-Clock v3 pipeline (threat_clock, dataset builder, bestOf=3)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ARENA_DIR = Path(__file__).resolve().parents[1]
TRAINING_DIR = Path(__file__).resolve().parents[2] / "training"
for _p in (ARENA_DIR, TRAINING_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from adapters import make_env  # noqa: E402
from build_threat_clock_dataset import main as build_dataset_main  # noqa: E402
from run_arena_game import SeatAgent  # noqa: E402
from threat_clock import (  # noqa: E402
    extract_threat_clock,
    format_threat_clock_reason,
    score_counterfactual_action,
)


class ThreatClockV3Tests(unittest.TestCase):
    """Verify Threat Clock extraction, non-mutation, dataset builder, and bestOf=3 voting."""

    def test_extract_threat_clock_all_four_engines(self) -> None:
        required_keys = {
            "leader_seat",
            "leader_faction",
            "leader_path",
            "turns_to_close",
            "seat_clocks",
        }
        for game in ("catan", "holdem", "liars_dice", "diplomacy"):
            env = make_env(game)
            env.reset(42)
            for _ in range(10):
                if env.is_done():
                    break
                seat = env.current_player()
                if seat is None:
                    break
                acts = env.legal_actions(seat)
                env.step(seat, acts[0][2])

            clock = extract_threat_clock(env)
            self.assertTrue(
                required_keys.issubset(clock.keys()),
                f"{game}: missing keys in {clock.keys()}",
            )
            self.assertIsInstance(clock["leader_seat"], int)
            self.assertIsInstance(clock["leader_faction"], str)
            self.assertTrue(len(clock["leader_faction"]) > 0)
            self.assertIsInstance(clock["leader_path"], str)
            self.assertTrue(len(clock["leader_path"]) > 0)
            self.assertIsInstance(clock["turns_to_close"], float)
            self.assertGreaterEqual(clock["turns_to_close"], 0.0)
            self.assertEqual(set(clock["seat_clocks"].keys()), set(range(env.num_seats)))
            for seat_id, val in clock["seat_clocks"].items():
                self.assertIsInstance(seat_id, int)
                self.assertIsInstance(val, float)
                self.assertGreaterEqual(val, 0.0)

            reason = format_threat_clock_reason(clock, "TEST_ACTION", is_deny=True)
            self.assertLess(len(reason.split()), 20)
            self.assertIn(clock["leader_faction"], reason)
            self.assertIn("clock", reason.lower())

    def test_score_counterfactual_does_not_mutate_live_env(self) -> None:
        for game in ("catan", "holdem", "liars_dice", "diplomacy"):
            env = make_env(game)
            env.reset(77)
            for _ in range(12):
                if env.is_done():
                    break
                s = env.current_player()
                if s is None:
                    break
                acts = env.legal_actions(s)
                env.step(s, acts[0][2])

            if env.is_done():
                continue
            seat = env.current_player()
            assert seat is not None

            turn_before = env.turn_number()
            standings_before = env.standings()
            board_before = env.board_summary()
            obs_before = env.observe(seat)

            acts_for_raw = env.legal_actions(seat) if game != "diplomacy" else None
            num_check = len(acts_for_raw) if acts_for_raw is not None else 2
            for idx in range(1, min(4, num_check) + 1):
                score = score_counterfactual_action(env, seat, idx)
                self.assertIsInstance(score, float)

            self.assertEqual(env.turn_number(), turn_before)
            self.assertEqual(env.current_player(), seat)
            self.assertEqual(env.standings(), standings_before)
            self.assertEqual(env.board_summary(), board_before)
            self.assertEqual(env.observe(seat), obs_before)

    def test_build_threat_clock_dataset_e2e_small(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            baseload_path = tmp_path / "baseload_fixture.jsonl"
            fixture_rows = []
            for i in range(12):
                mid = f"sim-baseload-{i}"
                prompt = f"Synthetic multi-seat strategy turn {i}: choose action 1 or 2."
                fixture_rows.append(
                    {
                        "matchId": mid,
                        "turn": 14 + (i % 4),
                        "factionId": "faction_a",
                        "model": "local-strategist",
                        "blocking": True,
                        "prompt": prompt,
                        "chosenNums": [1],
                        "chosenKeys": ["disrupt_leader"],
                        "reason": "Deny leader (clock 2.0t); advance closing line.",
                        "legal": True,
                        "finalWin": True,
                        "finalRank": 1,
                        "finalScore": 120 + i,
                        "scoreAtTurn": 70 + i,
                    }
                )
                fixture_rows.append(
                    {
                        "matchId": mid,
                        "turn": 14 + (i % 4),
                        "factionId": "faction_b",
                        "model": "baseline-bot",
                        "blocking": True,
                        "prompt": prompt,
                        "chosenNums": [2],
                        "chosenKeys": ["pass_turn"],
                        "reason": "Passive hold without countering leader.",
                        "legal": True,
                        "finalWin": False,
                        "finalRank": 4,
                        "finalScore": 35 + i,
                        "scoreAtTurn": 25 + i,
                    }
                )
            baseload_path.write_text(
                "\n".join(json.dumps(r) for r in fixture_rows) + "\n",
                encoding="utf-8",
            )

            out_dir = tmp_path / "threat-clock-v31-test"
            rc = build_dataset_main(
                [
                    "--out-dir",
                    str(out_dir),
                    "--catan-states",
                    "12",
                    "--holdem-states",
                    "12",
                    "--liars-dice-states",
                    "10",
                    "--baseload-rows",
                    "10",
                    "--baseload-glob",
                    str(baseload_path),
                    "--seed",
                    "20261130",
                ]
            )
            self.assertEqual(rc, 0)

            sft_train_path = out_dir / "sft_train.jsonl"
            sft_eval_path = out_dir / "sft_eval.jsonl"
            simpo_path = out_dir / "simpo_pairs.jsonl"
            stats_path = out_dir / "stats.json"

            for p in (sft_train_path, sft_eval_path, simpo_path, stats_path):
                self.assertTrue(p.exists(), f"Missing output file: {p}")

            stats = json.loads(stats_path.read_text(encoding="utf-8"))
            self.assertEqual(stats["diplomacy_rows"], 0)
            self.assertEqual(stats["held_out_games"], ["diplomacy"])
            self.assertEqual(stats["pilot_games"], ["catan", "holdem", "liars_dice"])
            self.assertGreaterEqual(stats["replay_ratio"], 0.12)
            self.assertLessEqual(stats["replay_ratio"], 0.15)

            sft_train = [
                json.loads(line)
                for line in sft_train_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            sft_eval = [
                json.loads(line)
                for line in sft_eval_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            simpo_pairs = [
                json.loads(line)
                for line in simpo_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]

            self.assertGreater(len(sft_train), 35)
            self.assertGreater(len(sft_eval), 0)
            self.assertEqual(len(simpo_pairs), 44)

            replay_count = 0
            seen_games = set()
            for row in sft_train + sft_eval:
                msgs = row.get("messages")
                self.assertIsInstance(msgs, list)
                self.assertEqual(len(msgs), 2)
                self.assertEqual(msgs[0]["role"], "user")
                self.assertEqual(msgs[1]["role"], "assistant")
                self.assertTrue(msgs[0]["content"])
                self.assertTrue(msgs[1]["content"])
                game = (row.get("meta") or {}).get("game")
                self.assertNotEqual(game, "diplomacy")
                self.assertIn(game, ("catan", "holdem", "liars_dice", "baseload", "replay"))
                seen_games.add(game)
                if game == "replay" and row in sft_train:
                    replay_count += 1
                elif game in ("catan", "holdem", "liars_dice"):
                    parsed = json.loads(msgs[1]["content"])
                    self.assertIn("action", parsed)
                    self.assertIn("reason", parsed)
                    self.assertLess(len(parsed["reason"].split()), 20)
                elif game == "baseload":
                    parsed = json.loads(msgs[1]["content"])
                    self.assertTrue("action" in parsed or "actions" in parsed)
                    self.assertIn("reason", parsed)
                    self.assertTrue((row.get("meta") or {}).get("finalWin"))

            self.assertEqual(
                seen_games,
                {"catan", "holdem", "liars_dice", "baseload", "replay"},
            )
            self.assertAlmostEqual(replay_count / len(sft_train), stats["replay_ratio"], places=4)

            simpo_games = set()
            for pair in simpo_pairs:
                self.assertTrue(pair["prompt"])
                self.assertTrue(pair["chosen"])
                self.assertTrue(pair["rejected"])
                self.assertNotEqual(pair["chosen"], pair["rejected"])
                self.assertNotEqual(pair["game"], "diplomacy")
                self.assertIn(pair["game"], ("catan", "holdem", "liars_dice", "baseload"))
                simpo_games.add(pair["game"])
                c_obj = json.loads(pair["chosen"])
                r_obj = json.loads(pair["rejected"])
                if pair["game"] == "baseload":
                    self.assertTrue("action" in c_obj or "actions" in c_obj)
                    self.assertTrue("action" in r_obj or "actions" in r_obj)
                    self.assertTrue(pair.get("chosenWin"))
                    self.assertFalse(pair.get("rejectedWin"))
                else:
                    self.assertNotEqual(c_obj["action"], r_obj["action"])
                self.assertGreater(pair["chosenScore"], pair["rejectedScore"])
            self.assertEqual(simpo_games, {"catan", "holdem", "liars_dice", "baseload"})

    def test_seat_agent_best_of_3_consensus_and_tie_break(self) -> None:
        legal_actions = [
            (1, "ROLL", "roll"),
            (2, "BUILD_CITY (1,2)", "city"),
            (3, "END_TURN", "end"),
        ]

        # 1. Majority vote (2 votes for action 2 vs 1 vote for action 3)
        agent = SeatAgent(
            seat=0,
            cfg={
                "kind": "openai",
                "model": "inkling-2-mini",
                "endpoint": "http://127.0.0.1:8000/v1",
                "temperature": 0.2,
                "bestOf": 3,
            },
            seed=123,
        )
        seen_temps: list[float] = []
        responses = iter(
            [
                ('{"action": 3, "reason": "Pass turn."}', 100.0, 40.0),
                ('{"action": 2, "reason": "Leader Blue (clock 3.0t); advance via BUILD_CITY."}', 120.0, 42.0),
                ('{"action": 2, "reason": "Build city now."}', 110.0, 38.0),
            ]
        )

        def fake_openai(prompt: str) -> tuple[str, float, float]:
            seen_temps.append(agent.temperature)
            return next(responses)

        with patch.object(agent, "_call_openai", side_effect=fake_openai):
            idx, _raw, reason, is_legal = agent.decide("prompt", legal_actions)

        self.assertTrue(is_legal)
        self.assertEqual(idx, 2)
        self.assertIn("Leader Blue", reason)
        self.assertEqual(agent.temperature, 0.2)
        self.assertTrue(all(t >= 0.4 for t in seen_temps))
        self.assertEqual(len(seen_temps), 3)

        # 2. Tie-break when all 3 actions get 1 vote: pick the one mentioning leader/clock
        agent_tie = SeatAgent(
            seat=1,
            cfg={
                "kind": "openai",
                "model": "inkling-2-mini",
                "endpoint": "http://127.0.0.1:8000/v1",
                "temperature": 0.5,
                "bestOf": 3,
            },
            seed=456,
        )
        tie_responses = iter(
            [
                ('{"action": 1, "reason": "Roll dice."}', 90.0, 35.0),
                ('{"action": 3, "reason": "Deny leader Red (clock 1.5t); block close."}', 95.0, 36.0),
                ('{"action": 2, "reason": "Build a city."}', 85.0, 34.0),
            ]
        )
        with patch.object(agent_tie, "_call_openai", side_effect=lambda p: next(tie_responses)):
            idx_tie, _raw_tie, reason_tie, is_legal_tie = agent_tie.decide("prompt", legal_actions)

        self.assertTrue(is_legal_tie)
        self.assertEqual(idx_tie, 3)
        self.assertIn("leader Red", reason_tie)


if __name__ == "__main__":
    unittest.main(verbosity=2)
