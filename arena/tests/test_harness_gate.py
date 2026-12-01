"""Harness gate tests for run_arena_game.py / adapters.py.

Standard-library unittest only. Exercises retry/repair, invalid gating,
fallback-assisted Elo eligibility, auto-forced single-action turns, and
one-based action indexing across adapters.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ARENA_DIR = Path(__file__).resolve().parents[1]
if str(ARENA_DIR) not in sys.path:
    sys.path.insert(0, str(ARENA_DIR))

import adapters
import run_arena_game
from adapters import ArenaEnv, make_env
from run_arena_game import (
    SeatAgent,
    _build_snapshot,
    build_universal_prompt,
    parse_action_json,
    run_match,
)


class _FakeEnv(ArenaEnv):
    """Minimal ArenaEnv implementation for harness tests."""

    game_id = "fake"
    replay_game = "fake"
    replay_subgame = None
    score_label = "Score"
    num_seats = 2

    def __init__(self, script=None):
        # script: list of per-turn legal action lists; None => default 2-action turns
        self._script = script
        self._turn = 0
        self._done = False
        self._seed = 0

    def reset(self, seed):
        self._seed = seed
        self._turn = 0
        self._done = False

    def current_player(self):
        if self._done:
            return None
        return self._turn % self.num_seats

    def observe(self, seat):
        return "observation for seat %d" % seat

    def legal_actions(self, seat):
        if self._script is not None:
            if self._turn >= len(self._script):
                return []
            return list(self._script[self._turn])
        return [(1, "OPT_A", "a"), (2, "OPT_B", "b")]

    def step(self, seat, raw_action):
        self._turn += 1
        if self._script is not None and self._turn >= len(self._script):
            self._done = True
        elif self._script is None and self._turn >= 2:
            self._done = True
        return None

    def is_done(self):
        return self._done

    def standings(self):
        return [
            {
                "seat": 0,
                "faction": "Alpha",
                "factionId": "alpha",
                "score": 10,
                "win": True,
                "victory_type": "score",
                "summary": "Alpha wins",
            },
            {
                "seat": 1,
                "faction": "Beta",
                "factionId": "beta",
                "score": 5,
                "win": False,
                "victory_type": None,
                "summary": "Beta loses",
            },
        ]

    def turn_number(self):
        return self._turn

    def year_label(self):
        return "Year %d" % self._turn

    def seat_faction(self, seat):
        if seat == 0:
            return ("Alpha", "alpha")
        return ("Beta", "beta")

    def board_summary(self):
        return {"turn": self._turn}


class HarnessGateTests(unittest.TestCase):
    def _make_agent(self, seat=0):
        return SeatAgent(
            seat,
            {
                "kind": "openai",
                "model": "m%d" % seat,
                "endpoint": "http://127.0.0.1:8000/v1",
            },
            seed=1,
        )

    def test_retry_once_recovers_malformed_response(self):
        agent = self._make_agent()
        self.assertEqual(agent.max_retries, 1)
        legal = [(1, "A", "a"), (2, "B", "b"), (3, "C", "c")]
        with mock.patch.object(
            SeatAgent,
            "_call_openai",
            side_effect=[
                ("not json at all", 120.0, 40.0),
                ('{"action": 2, "reason": "Repair succeeded."}', 80.0, 50.0),
            ],
        ) as mocked:
            idx, raw, reason, is_legal = agent.decide("base prompt", legal)
        self.assertEqual(idx, 2)
        self.assertIs(is_legal, True)
        self.assertEqual(agent.invalid, 0)
        self.assertEqual(agent.moves, 1)
        self.assertEqual(mocked.call_count, 2)
        self.assertIn(
            "Invalid format. Choose 1 integer from 1 to 3",
            mocked.call_args_list[1].args[0],
        )

    def test_double_failure_marks_invalid(self):
        agent = self._make_agent()
        legal = [(1, "A", "a"), (2, "B", "b"), (3, "C", "c")]
        with mock.patch.object(
            SeatAgent,
            "_call_openai",
            side_effect=[
                ("garbage 1", 100.0, 30.0),
                ("garbage 2", 100.0, 30.0),
            ],
        ) as mocked:
            idx, raw, reason, is_legal = agent.decide("base prompt", legal)
        self.assertIs(is_legal, False)
        self.assertEqual(agent.invalid, 1)
        self.assertEqual(agent.moves, 1)
        self.assertEqual(mocked.call_count, 2)

    def test_invalid_gate_and_fallback_assisted_flags(self):
        env = _FakeEnv()
        env.reset(1)

        # Case A: winner has invalid rate 0.1 -> fallback assisted, not elo eligible.
        a0 = self._make_agent(0)
        a0.moves = 20
        a0.invalid = 2
        a1 = self._make_agent(1)
        a1.moves = 20
        a1.invalid = 0
        snap = _build_snapshot(
            env=env,
            agents=[a0, a1],
            match_id="m",
            status="finished",
            seq=1,
            started_at_ms=0,
            elapsed_sec=1,
            score_history=[],
            feed=[],
            board={},
            winner_row=env.standings()[0],
        )
        self.assertEqual(snap["invalidGateThreshold"], 0.05)
        self.assertIs(snap["winnerFallbackAssisted"], True)
        self.assertIs(snap["eloEligible"], False)
        seats_by_seat = {s["seat"]: s for s in snap["seats"]}
        winner = seats_by_seat[0]
        self.assertAlmostEqual(winner["invalidRate"], 0.1)
        self.assertIs(winner["fallbackAssisted"], True)
        self.assertIs(winner["eloEligible"], False)

        # Case B: winner invalid rate 0.05 (at gate) -> eligible; loser 0.2 -> assisted.
        b0 = self._make_agent(0)
        b0.moves = 20
        b0.invalid = 1
        b1 = self._make_agent(1)
        b1.moves = 20
        b1.invalid = 4
        snap = _build_snapshot(
            env=env,
            agents=[b0, b1],
            match_id="m",
            status="finished",
            seq=1,
            started_at_ms=0,
            elapsed_sec=1,
            score_history=[],
            feed=[],
            board={},
            winner_row=env.standings()[0],
        )
        self.assertIs(snap["winnerFallbackAssisted"], False)
        self.assertIs(snap["eloEligible"], True)
        seats_by_seat = {s["seat"]: s for s in snap["seats"]}
        winner = seats_by_seat[0]
        loser = seats_by_seat[1]
        self.assertAlmostEqual(winner["invalidRate"], 0.05)
        self.assertIs(winner["fallbackAssisted"], False)
        self.assertIs(winner["eloEligible"], True)
        self.assertIs(loser["fallbackAssisted"], True)
        self.assertIs(loser["eloEligible"], False)

    def test_auto_single_action_skips_llm_call(self):
        fake_env = _FakeEnv(
            script=[
                [(1, "ONLY_MOVE", "only")],
                [(1, "OPT_A", "a"), (2, "OPT_B", "b")],
            ]
        )
        config = {
            "tag": "auto-test",
            "seed": 1,
            "seats": [
                {
                    "kind": "openai",
                    "model": "m0",
                    "endpoint": "http://127.0.0.1:8000/v1",
                },
                {
                    "kind": "openai",
                    "model": "m1",
                    "endpoint": "http://127.0.0.1:8000/v1",
                },
            ],
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            replay_path = Path(tmpdir) / "replay.json"
            with mock.patch.object(
                run_arena_game, "make_env", return_value=fake_env
            ), mock.patch.object(
                SeatAgent,
                "_call_openai",
                return_value=('{"action": 1, "reason": "Pick A."}', 10.0, 5.0),
            ) as mocked:
                replay = run_match(
                    "fake",
                    config=config,
                    out_replay=replay_path,
                    live_path=None,
                )
        self.assertEqual(mocked.call_count, 1)
        self.assertIs(replay["feed"][0]["autoForced"], True)
        self.assertEqual(replay["feed"][0]["reason"], "Forced sole legal action.")
        self.assertIs(replay["feed"][1]["autoForced"], False)
        seats_by_seat = {s["seat"]: s for s in replay["seats"]}
        seat0 = seats_by_seat[0]
        self.assertEqual(seat0["moves"], 0)
        self.assertEqual(seat0["invalid"], 0)
        self.assertEqual(seat0["invalidRate"], 0.0)

    def test_one_based_indexing_all_adapters(self):
        for game in ("diplomacy", "catan", "liars_dice", "holdem"):
            with self.subTest(game=game):
                env = make_env(game)
                env.reset(42)
                seat = env.current_player()
                self.assertIsNotNone(seat)
                acts = env.legal_actions(seat)
                self.assertTrue(acts)
                self.assertEqual(
                    [a[0] for a in acts], list(range(1, len(acts) + 1))
                )
                prompt = build_universal_prompt(
                    "Test", seat, env.observe(seat), acts
                )
                for idx, label, _payload in acts:
                    self.assertIn("  %d. %s" % (idx, label), prompt)

                n = len(acts)
                last_chosen = None
                for idx_val, expect_valid in (
                    (1, True),
                    (n, True),
                    (0, False),
                    (n + 1, False),
                ):
                    raw = '{"action": %d, "reason": "ok"}' % idx_val
                    chosen_idx, _reason, is_valid = parse_action_json(raw, n)
                    self.assertIs(is_valid, expect_valid)
                    if expect_valid:
                        self.assertEqual(chosen_idx, idx_val)
                        self.assertEqual(acts[chosen_idx - 1][0], idx_val)
                        last_chosen = chosen_idx
                    else:
                        self.assertIsNone(chosen_idx)

                self.assertIsNotNone(last_chosen)
                result = env.step(seat, acts[last_chosen - 1][2])
                self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()
