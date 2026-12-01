"""Unified CLI Runner for the Multi-Game Strategy Arena."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import re
import subprocess
import tempfile
import time
from typing import Any
import urllib.error
import urllib.request

from adapters import ArenaEnv, make_env

DEFAULT_GROK_BIN = os.environ.get("GROK_BIN", "grok")
REPLAY_SCHEMA = "dirl.arena-replay.v1"
RULESET_VERSION = "v1.0"
LIVE_TELEMETRY_PATH = Path(__file__).resolve().parent / "web" / "arena-live-multi.json"


def build_universal_prompt(
    faction: str,
    seat: int,
    observation: str,
    legal_actions: list[tuple[int, str, Any]],
) -> str:
    """Build the 100% game-agnostic Universal 3-Question Strategic Prompt."""
    action_lines = "\n".join(f"  {idx}. {label}" for idx, label, _ in legal_actions)
    return (
        f"You are playing a multi-agent strategy game as {faction} (Seat {seat}).\n\n"
        f"=== GAME STATE ===\n{observation}\n\n"
        f"=== LEGAL ACTIONS ===\n{action_lines}\n\n"
        "Analyze the state silently using these 3 universal strategic questions:\n"
        "1. Who is closest to winning and why?\n"
        "2. Should you disrupt the leader or advance your own win path?\n"
        "3. Which legal action best executes your strategy?\n\n"
        'Reply ONLY with a single raw JSON object (no markdown fences, no prose before or after) and keep "reason" to 1 concise sentence (<20 words): {"action": <1-based index>, "reason": "<leader/clock + why>"}\n'
    )


def parse_action_json(
    raw_text: str,
    num_actions: int,
) -> tuple[int | None, str, bool]:
    """Extract {"action": <1-based int>, "reason": <str>} from model output."""
    text = (raw_text or "").strip()
    candidates: list[str] = []
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence_match:
        candidates.append(fence_match.group(1))
    # Also scan balanced or regex JSON objects from end to start
    for m in reversed(list(re.finditer(r"\{[^{}]*\}", text, re.DOTALL))):
        candidates.append(m.group(0))
    if text.startswith("{") and text.endswith("}"):
        candidates.insert(0, text)

    for cand in candidates:
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict) or "action" not in obj:
            continue
        try:
            act_idx = int(obj["action"])
        except (TypeError, ValueError):
            continue
        if 1 <= act_idx <= num_actions:
            reason = str(obj.get("reason", "")).strip()
            return act_idx, reason, True

    return None, "", False


def _heuristic_pick(
    legal_actions: list[tuple[int, str, Any]],
    rng: random.Random,
) -> tuple[int, str]:
    """Game-agnostic lightweight heuristic over action labels."""
    positive_tokens = (
        "BUILD_CITY",
        "BUILD_SETTLEMENT",
        "BUY_DEVELOPMENT_CARD",
        "BUILD_ROAD",
        "ROLL",
        "ALLIN",
        "BET",
        "RAISE",
        " - ",
        " S ",
        " B",
    )
    passive_tokens = ("END_TURN", "FOLD", "WAIVE", "DISCARD", " H")

    scored: list[tuple[float, int]] = []
    for idx, label, _ in legal_actions:
        up = label.upper()
        score = 0.0
        for tok in positive_tokens:
            if tok.strip() in up or tok in label:
                score += 2.0
        for tok in passive_tokens:
            if up == tok.strip() or up.endswith(tok) or tok.strip() in up:
                score -= 1.5
        score += rng.random() * 0.25
        scored.append((score, idx))
    scored.sort(reverse=True)
    best_idx = scored[0][1]
    return best_idx, "Heuristic advance: prioritized constructive/active move over passive pass."


def _score_threat_clock_reason(reason: str) -> int:
    """Score how completely a reason names the leader, clock, and strategic intent."""
    low = (reason or "").lower().strip()
    if not low:
        return 0
    score = 0
    if any(tok in low for tok in ("leader", "leading", "threat", "ahead", "1st", "first", "seat ")):
        score += 2
    if any(tok in low for tok in ("clock", "turn", "turns", "close", "closing", "vp", "chip", "sc ", "away", "round")):
        score += 2
    if any(tok in low for tok in ("deny", "disrupt", "block", "slow", "stop", "advance", "win path", "press")):
        score += 1
    if len(low.split()) <= 20:
        score += 1
    return score


class SeatAgent:
    """Wrapper for a seat controller (openai | grok-bot | random | heuristic)."""

    def __init__(self, seat: int, cfg: dict[str, Any], seed: int) -> None:
        self.seat = seat
        self.kind = str(cfg.get("kind", "random")).lower()
        self.model = str(cfg.get("model") or f"{self.kind}-bot")
        self.api_model = str(cfg.get("apiModel") or cfg.get("api_model") or self.model)
        self.vendor = str(cfg.get("vendor") or self._default_vendor())
        self.endpoint = str(cfg.get("endpoint", "")).rstrip("/")
        self.api_key = str(cfg.get("apiKey", cfg.get("api_key", "EMPTY")))
        self.max_tokens = int(cfg.get("maxTokens", cfg.get("max_tokens", 512)))
        self.temperature = float(cfg.get("temperature", 0.3))
        self.best_of = max(1, int(cfg.get("bestOf", cfg.get("best_of", 1)) or 1))
        self.timeout_sec = float(cfg.get("timeoutSec", 60.0))
        self.extra_body = dict(cfg.get("extraBody", cfg.get("extra_body", {})) or {})
        self.grok_bin = str(cfg.get("grokBin", DEFAULT_GROK_BIN))
        self.reasoning_effort = str(
            cfg.get("reasoningEffort", cfg.get("reasoning_effort", "low")) or "low"
        )
        _default_retries = 1 if self.kind in ("openai", "grok-bot") else 0
        self.max_retries = int(
            cfg.get("maxRetries", cfg.get("max_retries", _default_retries))
        )
        self.rng = random.Random(seed + seat * 997)

        self.moves = 0
        self.invalid = 0
        self.latencies_ms: list[float] = []
        self.tok_per_sec_samples: list[float] = []
        self.last_move = ""
        self.last_reasoning = ""
        self.cost_usd = 0.0

    def _default_vendor(self) -> str:
        if self.kind == "openai":
            return "local"
        if self.kind == "grok-bot":
            return "xai"
        return "baseline"

    def _call_openai(self, prompt: str) -> tuple[str, float, float]:
        url = f"{self.endpoint}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.api_model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        if self.extra_body:
            payload.update(self.extra_body)
        data = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")

        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        dt = max(1e-6, time.perf_counter() - t0)

        content = ""
        choices = body.get("choices") or []
        if choices:
            msg = choices[0].get("message") or {}
            content = str(msg.get("content") or "")
        usage = body.get("usage") or {}
        comp_tokens = int(usage.get("completion_tokens") or max(1, len(content) // 4))
        tps = round(comp_tokens / dt, 2)
        return content, round(dt * 1000.0, 1), tps

    def _call_grok_bot(self, prompt: str) -> tuple[str, float, float]:
        cmd = [
            self.grok_bin,
            "-m",
            self.api_model if self.api_model != "grok-bot-bot" else "grok-4.7",
            "--disable-web-search",
            "--no-memory",
            "--no-subagents",
            "--tools",
            "",
            "--no-plan",
            "--reasoning-effort",
            self.reasoning_effort,
            "-p",
            prompt,
        ]
        t0 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=self.timeout_sec,
            check=False,
        )
        dt = max(1e-6, time.perf_counter() - t0)
        if proc.returncode != 0 and not proc.stdout.strip():
            raise RuntimeError(f"grok-bot exit {proc.returncode}: {proc.stderr.strip()[:200]}")
        content = proc.stdout.strip()
        est_tokens = max(1, len(content) // 4)
        return content, round(dt * 1000.0, 1), round(est_tokens / dt, 2)

    def _decide_openai_best_of(
        self, prompt: str, num_actions: int
    ) -> tuple[int | None, str, str, bool, float, float]:
        """Sample bestOf openai completions concurrently and pick consensus action."""
        orig_temp = self.temperature
        self.temperature = max(0.4, orig_temp)

        def _worker() -> tuple[str, float, float]:
            try:
                return self._call_openai(prompt)
            except (urllib.error.URLError, TimeoutError, subprocess.TimeoutExpired, Exception) as exc:
                return f"ERROR: {exc}", 0.0, 0.0

        try:
            with ThreadPoolExecutor(max_workers=self.best_of) as pool:
                futures = [pool.submit(_worker) for _ in range(self.best_of)]
                results = [fut.result() for fut in futures]
        finally:
            self.temperature = orig_temp

        latencies = [lat for _, lat, _ in results if lat > 0]
        tps_vals = [tps for _, _, tps in results if tps > 0]
        batch_lat = round(max(latencies), 1) if latencies else 0.0
        batch_tps = round(sum(tps_vals) / len(tps_vals), 2) if tps_vals else 0.0

        valid_samples: list[tuple[int, str, str, int]] = []
        last_raw = ""
        for raw_resp, _lat, _tps in results:
            last_raw = raw_resp
            act_idx, reason, ok = parse_action_json(raw_resp, num_actions)
            if ok and act_idx is not None:
                valid_samples.append(
                    (act_idx, reason, raw_resp, _score_threat_clock_reason(reason))
                )

        if not valid_samples:
            return None, last_raw, "", False, batch_lat, batch_tps

        votes = Counter(act_idx for act_idx, _, _, _ in valid_samples)
        best_score_by_act: dict[int, int] = {}
        for act_idx, _, _, tc_score in valid_samples:
            if tc_score > best_score_by_act.get(act_idx, -1):
                best_score_by_act[act_idx] = tc_score

        winning_act = max(
            votes.keys(),
            key=lambda a: (votes[a], best_score_by_act.get(a, 0), -a),
        )
        matching = [s for s in valid_samples if s[0] == winning_act]
        best_sample = max(matching, key=lambda s: (s[3], 1 if s[1] else 0))
        chosen_reason = best_sample[1] or f"Consensus legal action {winning_act}."
        return winning_act, best_sample[2], chosen_reason, True, batch_lat, batch_tps

    def decide(
        self,
        prompt: str,
        legal_actions: list[tuple[int, str, Any]],
    ) -> tuple[int, str, str, bool]:
        """Return (chosen_1based_idx, raw_response_str, reason_str, was_legal)."""
        n = len(legal_actions)
        if self.kind == "random":
            idx, label, _ = self.rng.choice(legal_actions)
            reason = f"Random baseline selected option {idx}."
            raw = json.dumps({"action": idx, "reason": reason})
            self.moves += 1
            self.latencies_ms.append(0.1)
            self.tok_per_sec_samples.append(0.0)
            self.last_move = label
            self.last_reasoning = reason[:280]
            return idx, raw, reason, True

        if self.kind == "heuristic":
            idx, reason = _heuristic_pick(legal_actions, self.rng)
            label = legal_actions[idx - 1][1]
            raw = json.dumps({"action": idx, "reason": reason})
            self.moves += 1
            self.latencies_ms.append(0.1)
            self.tok_per_sec_samples.append(0.0)
            self.last_move = label
            self.last_reasoning = reason[:280]
            return idx, raw, reason, True

        if self.kind == "openai" and self.best_of > 1:
            parsed_idx, raw_response, reason, is_legal, latency_ms, tps = (
                self._decide_openai_best_of(prompt, n)
            )
        else:
            raw_response = ""
            latency_ms = 0.0
            tps = 0.0
            try:
                if self.kind == "openai":
                    raw_response, latency_ms, tps = self._call_openai(prompt)
                elif self.kind == "grok-bot":
                    raw_response, latency_ms, tps = self._call_grok_bot(prompt)
                else:
                    raise ValueError(f"Unsupported seat kind: {self.kind!r}")
            except (urllib.error.URLError, TimeoutError, subprocess.TimeoutExpired, Exception) as exc:
                raw_response = f"ERROR: {exc}"

            parsed_idx, reason, is_legal = parse_action_json(raw_response, n)
        if (not is_legal or parsed_idx is None) and self.kind in ("openai", "grok-bot") and self.max_retries > 0:
            repair_prompt = (
                f'Invalid format. Choose 1 integer from 1 to {n} and reply ONLY with raw JSON: '
                f'{{"action": <int>, "reason": "<10 words>"}}'
            )
            for _attempt in range(self.max_retries):
                try:
                    if self.kind == "openai":
                        r_raw, r_lat, r_tps = self._call_openai(repair_prompt)
                    else:
                        r_raw, r_lat, r_tps = self._call_grok_bot(repair_prompt)
                except Exception:
                    break
                latency_ms = round(latency_ms + r_lat, 1)
                tps = r_tps or tps
                r_idx, r_reason, r_ok = parse_action_json(r_raw, n)
                if r_ok and r_idx is not None:
                    parsed_idx = r_idx
                    reason = r_reason
                    raw_response = r_raw
                    is_legal = True
                    break
        if not is_legal or parsed_idx is None:
            self.invalid += 1
            chosen_idx = self.rng.randint(1, n)
            reason = reason or f"Fallback after invalid/failed output: {raw_response[:120]}"
            is_legal = False
        else:
            chosen_idx = parsed_idx
            if not reason:
                reason = f"Selected legal action {chosen_idx}."

        label = legal_actions[chosen_idx - 1][1]
        self.moves += 1
        self.latencies_ms.append(latency_ms)
        self.tok_per_sec_samples.append(tps)
        self.last_move = label
        self.last_reasoning = reason[:280]
        return chosen_idx, raw_response, reason, is_legal


def _load_config(config_arg: str | None) -> dict[str, Any]:
    if not config_arg:
        return {}
    stripped = config_arg.strip()
    if stripped.startswith("{"):
        return json.loads(stripped)
    return json.loads(Path(config_arg).read_text(encoding="utf-8"))


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON to `path` via temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, separators=(",", ":"))
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _build_seats_payload(
    agents: list[SeatAgent],
    standings_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build ranked seat telemetry objects from standings and agent stats."""
    seats_payload: list[dict[str, Any]] = []
    for rank_idx, r in enumerate(standings_rows, start=1):
        ag = agents[r["seat"]]
        avg_lat = round(sum(ag.latencies_ms) / len(ag.latencies_ms), 1) if ag.latencies_ms else 0.0
        avg_tps = (
            round(sum(ag.tok_per_sec_samples) / len(ag.tok_per_sec_samples), 2)
            if ag.tok_per_sec_samples
            else 0.0
        )
        seats_payload.append(
            {
                "rank": rank_idx,
                "seat": r["seat"],
                "model": ag.model,
                "vendor": ag.vendor,
                "faction": r["faction"],
                "factionId": r["factionId"],
                "score": int(r["score"]),
                "moves": ag.moves,
                "invalid": ag.invalid,
                "invalidRate": round(ag.invalid / max(1, ag.moves), 4),
                "fallbackAssisted": (ag.invalid / max(1, ag.moves)) > 0.05,
                "eloEligible": (ag.invalid / max(1, ag.moves)) <= 0.05,
                "avgLatency": avg_lat,
                "tokPerSec": avg_tps,
                "lastMove": ag.last_move,
                "reasoning": ag.last_reasoning[:280],
            }
        )
    return seats_payload


def _build_snapshot(
    *,
    env: ArenaEnv,
    agents: list[SeatAgent],
    match_id: str,
    status: str,
    seq: int,
    started_at_ms: int,
    elapsed_sec: int,
    score_history: list[dict[str, Any]],
    feed: list[dict[str, Any]],
    board: dict[str, Any],
    winner_row: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble a dirl.arena-replay.v1 snapshot with live feed & board summary."""
    standings_rows = env.standings()
    seats_payload = _build_seats_payload(agents, standings_rows)
    cur_seat = env.current_player() if status == "live" else None
    thinking_fid = env.seat_faction(cur_seat)[1] if cur_seat is not None else None

    winner_obj: dict[str, Any] | None = None
    if winner_row is not None:
        win_agent = agents[winner_row["seat"]]
        winner_obj = {
            "model": win_agent.model,
            "faction": winner_row["faction"],
            "faction_id": winner_row["factionId"],
            "victory_type": winner_row["victory_type"],
            "turn": env.turn_number(),
            "summary": winner_row["summary"],
        }

    winner_fallback_assisted = False
    if winner_row is not None:
        win_agent = agents[winner_row["seat"]]
        winner_fallback_assisted = (win_agent.invalid / max(1, win_agent.moves)) > 0.05
    elo_eligible = (not winner_fallback_assisted) if winner_row is not None else False

    snap: dict[str, Any] = {
        "schema": REPLAY_SCHEMA,
        "game": env.replay_game,
        "score_label": env.score_label,
        "ruleset": RULESET_VERSION,
        "matchId": match_id,
        "status": status,
        "seq": seq,
        "startedAt": started_at_ms,
        "elapsed": elapsed_sec,
        "turn": env.turn_number(),
        "yearLabel": env.year_label(),
        "thinkingSeatId": thinking_fid,
        "winner": winner_obj,
        "seats": seats_payload,
        "scoreHistory": list(score_history),
        "feed": list(feed[-30:]),
        "board": board,
        "invalidGateThreshold": 0.05,
        "winnerFallbackAssisted": bool(winner_fallback_assisted),
        "eloEligible": bool(elo_eligible),
    }
    if env.replay_subgame is not None:
        snap["subgame"] = env.replay_subgame
    return snap


def run_match(
    game: str,
    config: dict[str, Any] | None = None,
    out_replay: str | Path | None = None,
    dump_trajectories: str | Path | None = None,
    seed_override: int | None = None,
    tag_override: str | None = None,
    live_path: str | Path | None = LIVE_TELEMETRY_PATH,
) -> dict[str, Any]:
    """Execute a full Arena match and write replay JSON (+ live telemetry & RL trajectories)."""
    cfg = dict(config or {})
    seed = int(seed_override if seed_override is not None else cfg.get("seed", 42))
    tag = str(tag_override if tag_override is not None else cfg.get("tag", f"s{seed}"))
    game_params = dict(cfg.get("game_params", {}) or {})
    seat_cfgs = list(cfg.get("seats", []) or [])
    auto_single_action = bool(
        cfg.get("autoSingleAction", cfg.get("auto_single_action", True))
    )

    num_players = len(seat_cfgs) if seat_cfgs else game_params.pop("num_players", None)
    env: ArenaEnv = make_env(game, num_players=num_players, **game_params)
    env.reset(seed)

    if not seat_cfgs:
        seat_cfgs = [{"kind": "random", "model": f"random-{i + 1}", "vendor": "baseline"} for i in range(env.num_seats)]
    elif len(seat_cfgs) < env.num_seats:
        for i in range(len(seat_cfgs), env.num_seats):
            seat_cfgs.append({"kind": "random", "model": f"random-{i + 1}", "vendor": "baseline"})

    agents = [SeatAgent(i, seat_cfgs[i], seed=seed) for i in range(env.num_seats)]
    match_id = f"{env.game_id}-{tag}"

    started_at_ms = int(time.time() * 1000)
    t_start = time.perf_counter()
    live_out = Path(live_path) if live_path is not None else None

    score_history: list[dict[str, Any]] = []
    last_scores: dict[int, int] = {}
    last_recorded_turn: int = -1
    feed_all: list[dict[str, Any]] = []
    frames: list[dict[str, Any]] = []
    seq = 0

    def record_scores(turn_val: int, force: bool = False) -> None:
        nonlocal last_recorded_turn
        if turn_val == last_recorded_turn:
            return
        current_rows = env.standings()
        cur_map = {r["seat"]: int(r["score"]) for r in current_rows}
        if not force and cur_map == last_scores:
            return
        last_scores.clear()
        last_scores.update(cur_map)
        last_recorded_turn = turn_val
        for r in sorted(current_rows, key=lambda x: x["seat"]):
            score_history.append(
                {
                    "turn": turn_val,
                    "model": agents[r["seat"]].model,
                    "factionId": r["factionId"],
                    "score": int(r["score"]),
                }
            )

    def emit_live(status: str, winner_row: dict[str, Any] | None = None) -> dict[str, Any]:
        nonlocal seq
        seq += 1
        elapsed_now = int(round(time.perf_counter() - t_start))
        board = env.board_summary()
        snap = _build_snapshot(
            env=env,
            agents=agents,
            match_id=match_id,
            status=status,
            seq=seq,
            started_at_ms=started_at_ms,
            elapsed_sec=elapsed_now,
            score_history=score_history,
            feed=feed_all,
            board=board,
            winner_row=winner_row,
        )
        if live_out is not None:
            _atomic_write_json(live_out, snap)
        return snap

    record_scores(0, force=True)
    init_snap = emit_live("live")
    frames.append(
        {
            "turn": init_snap["turn"],
            "yearLabel": init_snap["yearLabel"],
            "seats": init_snap["seats"],
            "board": init_snap["board"],
        }
    )
    trajectories: list[dict[str, Any]] = []

    while not env.is_done():
        seat = env.current_player()
        if seat is None:
            break
        faction, faction_id = env.seat_faction(seat)
        obs = env.observe(seat)
        legal_acts = env.legal_actions(seat)
        if not legal_acts:
            break

        prompt = build_universal_prompt(faction, seat, obs, legal_acts)
        auto_forced = False
        if auto_single_action and len(legal_acts) == 1:
            chosen_idx = legal_acts[0][0]
            reason_str = "Forced sole legal action."
            raw_resp = json.dumps({"action": chosen_idx, "reason": reason_str})
            is_legal = True
            auto_forced = True
            agents[seat].last_move = legal_acts[chosen_idx - 1][1]
            agents[seat].last_reasoning = reason_str[:280]
        else:
            chosen_idx, raw_resp, reason_str, is_legal = agents[seat].decide(prompt, legal_acts)
        move_label = legal_acts[chosen_idx - 1][1]
        raw_action = legal_acts[chosen_idx - 1][2]
        turn_idx = env.turn_number()

        env.step(seat, raw_action)
        post_turn = env.turn_number()
        record_scores(post_turn, force=False)

        feed_entry = {
            "turn": post_turn,
            "seat": seat,
            "faction": faction,
            "factionId": faction_id,
            "model": agents[seat].model,
            "move": move_label,
            "reason": reason_str[:280],
            "autoForced": auto_forced,
        }
        feed_all.append(feed_entry)
        turn_snap = emit_live("live")
        frames.append(
            {
                "turn": turn_snap["turn"],
                "yearLabel": turn_snap["yearLabel"],
                "seats": turn_snap["seats"],
                "board": turn_snap["board"],
                "event": feed_entry,
            }
        )

        trajectories.append(
            {
                "game": env.game_id,
                "matchId": match_id,
                "turn": turn_idx,
                "seat": seat,
                "model": agents[seat].model,
                "prompt": prompt,
                "response": raw_resp,
                "actionIdx": chosen_idx,
                "legal": is_legal,
                "autoForced": auto_forced,
                "finalScore": 0,
                "finalWin": False,
            }
        )

    record_scores(env.turn_number(), force=True)
    final_standings = env.standings()
    by_seat = {r["seat"]: r for r in final_standings}

    for row in trajectories:
        sr = by_seat[row["seat"]]
        row["finalScore"] = int(sr["score"])
        row["finalWin"] = bool(sr["win"])

    win_row = final_standings[0]
    replay = emit_live("finished", winner_row=win_row)
    replay["feed"] = feed_all[-200:]
    replay["frames"] = frames

    if out_replay is None:
        replay_path = Path(__file__).resolve().parent / "replays" / f"arena-replay-{match_id}.json"
    else:
        replay_path = Path(out_replay)
    replay_path.parent.mkdir(parents=True, exist_ok=True)
    replay_path.write_text(json.dumps(replay, indent=2), encoding="utf-8")

    if dump_trajectories is not None:
        traj_path = Path(dump_trajectories)
        traj_path.parent.mkdir(parents=True, exist_ok=True)
        with traj_path.open("w", encoding="utf-8") as fh:
            for item in trajectories:
                fh.write(json.dumps(item) + "\n")

    return replay


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified Multi-Game Strategy Arena Runner")
    parser.add_argument(
        "--game",
        required=True,
        choices=["diplomacy", "catan", "liars_dice", "holdem"],
        help="Strategy game adapter to run.",
    )
    parser.add_argument("--config", default=None, help="Path to match config JSON or inline JSON.")
    parser.add_argument("--out-replay", default=None, help="Output replay JSON path.")
    parser.add_argument("--dump-trajectories", default=None, help="Output GRPO/RL trajectory JSONL path.")
    parser.add_argument("--seed", type=int, default=None, help="Override RNG seed.")
    parser.add_argument("--tag", default=None, help="Override match tag.")
    args = parser.parse_args()

    cfg = _load_config(args.config)
    replay = run_match(
        game=args.game,
        config=cfg,
        out_replay=args.out_replay,
        dump_trajectories=args.dump_trajectories,
        seed_override=args.seed,
        tag_override=args.tag,
    )
    print(
        json.dumps(
            {
                "matchId": replay["matchId"],
                "game": replay["game"],
                "subgame": replay.get("subgame"),
                "turns": replay["turn"],
                "winner": replay["winner"],
            }
        )
    )


if __name__ == "__main__":
    main()
