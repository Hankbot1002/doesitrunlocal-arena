"""E2E engine tests for all 4 Multi-Game Strategy Arena adapters and CLI runner."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

ARENA_DIR = Path(__file__).resolve().parents[1]
if str(ARENA_DIR) not in sys.path:
    sys.path.insert(0, str(ARENA_DIR))

from run_arena_game import run_match  # noqa: E402


EXPECTED_GAME_META = {
    "diplomacy": ("diplomacy", None, "Supply Centers", 4),
    "catan": ("catan", None, "Victory Points", 4),
    "liars_dice": ("openspiel", "liars_dice", "Round Wins", 2),
    "holdem": ("openspiel", "holdem", "Net Chips", 4),
}

REQUIRED_WINNER_KEYS = {"model", "faction", "faction_id", "victory_type", "turn", "summary"}
REQUIRED_SEAT_KEYS = {
    "rank",
    "model",
    "vendor",
    "factionId",
    "score",
    "moves",
    "invalid",
    "avgLatency",
    "tokPerSec",
    "lastMove",
    "reasoning",
}
REQUIRED_TRAJ_KEYS = {
    "game",
    "matchId",
    "turn",
    "seat",
    "model",
    "prompt",
    "response",
    "actionIdx",
    "legal",
    "finalScore",
    "finalWin",
}


class ArenaEnginesE2ETest(unittest.TestCase):
    """Run full E2E matches in all 4 games using zero-cost random seats."""

    def _run_and_validate(
        self,
        cli_game: str,
        seed: int = 101,
        num_players: int | None = None,
        extra_params: dict | None = None,
    ) -> dict:
        expected_replay_game, expected_subgame, expected_score_label, default_n = EXPECTED_GAME_META[
            cli_game
        ]
        n = num_players or default_n
        cfg = {
            "tag": f"e2e-{cli_game}-{n}p",
            "seed": seed,
            "game_params": dict(extra_params or {}),
            "seats": [
                {"kind": "random", "model": f"random-seat-{i + 1}", "vendor": "baseline"}
                for i in range(n)
            ],
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            replay_path = tmp / f"arena-replay-{cli_game}-e2e.json"
            traj_path = tmp / f"{cli_game}-trajectories.jsonl"

            replay = run_match(
                game=cli_game,
                config=cfg,
                out_replay=replay_path,
                dump_trajectories=traj_path,
            )

            self.assertTrue(replay_path.exists(), f"{cli_game}: replay file missing")
            self.assertTrue(traj_path.exists(), f"{cli_game}: trajectories file missing")

            loaded = json.loads(replay_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded, replay)
            self.assertEqual(loaded["schema"], "dirl.arena-replay.v1")
            self.assertEqual(loaded["game"], expected_replay_game)
            self.assertEqual(loaded.get("subgame"), expected_subgame)
            self.assertEqual(loaded["score_label"], expected_score_label)
            self.assertEqual(loaded["ruleset"], "v1.0")
            self.assertEqual(loaded["matchId"], f"{cli_game}-{cfg['tag']}")
            self.assertEqual(loaded["status"], "finished")
            self.assertIsInstance(loaded["startedAt"], int)
            self.assertIsInstance(loaded["elapsed"], int)
            self.assertGreater(loaded["turn"], 0)
            self.assertTrue(isinstance(loaded["yearLabel"], str) and len(loaded["yearLabel"]) > 0)

            winner = loaded["winner"]
            self.assertTrue(REQUIRED_WINNER_KEYS.issubset(winner.keys()))
            self.assertTrue(winner["model"])

            seats = loaded["seats"]
            self.assertEqual(len(seats), n)
            self.assertEqual([s["rank"] for s in seats], list(range(1, n + 1)))
            for s in seats:
                self.assertTrue(REQUIRED_SEAT_KEYS.issubset(s.keys()))
                self.assertIsInstance(s["score"], int)
                self.assertEqual(s["invalid"], 0)
                self.assertLessEqual(len(s["reasoning"]), 280)
            self.assertEqual(seats[0]["model"], winner["model"])

            history = loaded["scoreHistory"]
            self.assertGreaterEqual(len(history), n)
            for h in history:
                self.assertTrue({"turn", "model", "score"}.issubset(h.keys()))

            traj_lines = [
                json.loads(line)
                for line in traj_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(traj_lines), loaded["turn"])
            for row in traj_lines:
                self.assertTrue(REQUIRED_TRAJ_KEYS.issubset(row.keys()))
                self.assertEqual(row["game"], cli_game)
                self.assertEqual(row["matchId"], loaded["matchId"])
                self.assertTrue(row["legal"])
                self.assertIn("Who is closest to winning and why?", row["prompt"])
                self.assertIn("Should you disrupt the leader or advance your own win path?", row["prompt"])

            print(
                f"[PASS] {cli_game:10s} ({n}p) | turns={loaded['turn']:3d} | "
                f"year={loaded['yearLabel']:14s} | winner={winner['model']} ({winner['faction']}) "
                f"score={seats[0]['score']} {expected_score_label} | trajs={len(traj_lines)}"
            )
            return loaded

    def test_diplomacy_e2e(self) -> None:
        self._run_and_validate("diplomacy", seed=11, num_players=4, extra_params={"max_seasons": 12})

    def test_catan_e2e(self) -> None:
        self._run_and_validate("catan", seed=22, num_players=4, extra_params={"max_actions": 480})

    def test_liars_dice_e2e(self) -> None:
        self._run_and_validate("liars_dice", seed=33, num_players=2, extra_params={"num_hands": 5})

    def test_holdem_e2e(self) -> None:
        self._run_and_validate("holdem", seed=44, num_players=4, extra_params={"num_hands": 10})


if __name__ == "__main__":
    unittest.main(verbosity=2)
