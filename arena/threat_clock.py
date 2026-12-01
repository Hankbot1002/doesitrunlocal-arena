"""Engine-audited Threat Clock extraction and same-state counterfactual scoring."""

from __future__ import annotations

import copy
import re
from typing import Any

from adapters import ArenaEnv

_RANK_ORDER = {
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "7": 7,
    "8": 8,
    "9": 9,
    "T": 10,
    "J": 11,
    "Q": 12,
    "K": 13,
    "A": 14,
}


def _evaluate_holdem_hand_strength(
    hole_cards: list[str], board_cards: list[str]
) -> float:
    """Estimate deterministic normalized [0.0, 1.0] hand strength from private hole + public board."""
    if len(hole_cards) < 2:
        return 0.4

    def parse_card(c: str) -> tuple[int, str]:
        if len(c) < 2:
            return (2, "")
        return (_RANK_ORDER.get(c[0].upper(), 2), c[1].lower())

    hole = [parse_card(c) for c in hole_cards[:2]]
    board = [parse_card(c) for c in board_cards]
    all_cards = hole + board

    ranks = [r for r, _ in all_cards]
    suits = [s for _, s in all_cards]

    rank_counts: dict[int, int] = {}
    for r in ranks:
        rank_counts[r] = rank_counts.get(r, 0) + 1
    suit_counts: dict[str, int] = {}
    for s in suits:
        if s:
            suit_counts[s] = suit_counts.get(s, 0) + 1

    if not board:
        # Pre-flop Chen-inspired normalized strength
        r1, s1 = hole[0]
        r2, s2 = hole[1]
        hi, lo = max(r1, r2), min(r1, r2)
        paired = r1 == r2
        suited = s1 == s2 and s1 != ""
        gap = hi - lo
        score = 0.18 + (hi / 14.0) * 0.28 + (lo / 14.0) * 0.14
        if paired:
            score += 0.24 + (hi / 14.0) * 0.12
        if suited:
            score += 0.06
        if gap <= 2 and not paired:
            score += 0.04
        elif gap >= 5 and not paired:
            score -= 0.05
        return max(0.05, min(0.98, score))

    # Post-flop: made hand counts + draw potential
    board_rank_counts: dict[int, int] = {}
    for r, _ in board:
        board_rank_counts[r] = board_rank_counts.get(r, 0) + 1

    hole_ranks = {r for r, _ in hole}
    max_mult = max(rank_counts.values(), default=1)
    pairs = sum(1 for c in rank_counts.values() if c >= 2)
    has_flush = any(c >= 5 for c in suit_counts.values())
    has_flush_draw = len(board) < 5 and any(c == 4 for c in suit_counts.values())

    uniq_ranks = sorted(set(ranks))
    if 14 in uniq_ranks:
        uniq_ranks = [1] + uniq_ranks
    max_run = 1
    cur_run = 1
    for i in range(1, len(uniq_ranks)):
        if uniq_ranks[i] == uniq_ranks[i - 1] + 1:
            cur_run += 1
            max_run = max(max_run, cur_run)
        else:
            cur_run = 1
    has_straight = max_run >= 5

    # Count only pairs/trips that involve at least one hole card
    hole_connected_mult = max(
        (rank_counts[r] for r in hole_ranks),
        default=1,
    )

    if max_mult >= 4:
        base = 0.96
    elif max_mult == 3 and pairs >= 2:
        base = 0.92
    elif has_flush:
        base = 0.87
    elif has_straight:
        base = 0.83
    elif hole_connected_mult >= 3:
        base = 0.76
    elif pairs >= 2 and any(rank_counts[r] >= 2 for r in hole_ranks):
        base = 0.68
    elif hole_connected_mult == 2:
        top_board = max((r for r, _ in board), default=2)
        paired_rank = max(r for r in hole_ranks if rank_counts[r] >= 2)
        base = 0.58 if paired_rank >= top_board else 0.46
    else:
        hi_hole = max(hole_ranks, default=2)
        base = 0.20 + (hi_hole / 14.0) * 0.14

    if has_flush_draw:
        base = min(0.95, base + 0.10)
    return max(0.05, min(0.98, base))


def extract_threat_clock(env: ArenaEnv) -> dict[str, Any]:
    """Compute per-seat turns-to-close Threat Clock from live engine state."""
    standings_rows = env.standings()
    board = env.board_summary()
    game_id = getattr(env, "game_id", str(board.get("kind", "unknown")))
    by_seat = {int(r["seat"]): r for r in standings_rows}
    seat_clocks: dict[int, float] = {}

    if game_id == "catan":
        players = board.get("players", {})
        for s, row in by_seat.items():
            fid = str(row.get("factionId", "")).lower()
            pdata = players.get(fid, {})
            vp = float(row.get("score", pdata.get("vp", 0)))
            cities = float(pdata.get("cities", 0))
            setts = float(pdata.get("settlements", 0))
            roads = float(pdata.get("roads", 0))
            cards = float(pdata.get("cards", row.get("resources", 0)))
            bonus = (0.08 if pdata.get("longestRoad") else 0.0) + (
                0.08 if pdata.get("largestArmy") else 0.0
            )
            frac = (
                0.06 * cities
                + 0.03 * setts
                + 0.015 * min(roads, 10.0)
                + 0.01 * min(cards, 7.0)
                + bonus
            )
            eff_vp = vp + min(0.45, frac)
            seat_clocks[s] = round(max(0.0, (10.0 - eff_vp) * 1.5), 3)

        leader_row = standings_rows[0]
        lfid = str(leader_row.get("factionId", "")).lower()
        lp = players.get(lfid, {})
        leader_path = (
            f"10-VP build race ({int(leader_row['score'])} VP, "
            f"{int(lp.get('cities', 0))}C/{int(lp.get('settlements', 0))}S)"
        )

    elif game_id == "holdem":
        num_hands = max(1, int(board.get("numHands", 10)))
        hand = int(board.get("hand", 1))
        bb = max(1.0, float(board.get("bigBlind", 100)))
        spent_map = board.get("spent", {})
        folded_map = board.get("folded", {})
        hands_left = max(1, num_hands - hand + 1)
        max_chips = max((float(r["score"]) for r in standings_rows), default=0.0)
        target_chips = max(bb * 4.0, max_chips + bb * 2.0)

        for s, row in by_seat.items():
            fid = str(row.get("factionId", ""))
            net = float(row.get("score", 0))
            seat_spent = float(spent_map.get(fid, 0))
            is_folded = bool(folded_map.get(fid, False))
            eff_chips = net - (seat_spent if is_folded else 0.0)
            gap_bb = max(0.0, (target_chips - eff_chips) / bb)
            seat_clocks[s] = round(max(0.0, 0.5 * hands_left + 0.35 * gap_bb), 3)

        leader_row = standings_rows[0]
        leader_path = (
            f"Net chip lead ({int(leader_row['score']):+d} chips, "
            f"{hands_left} hand(s) left)"
        )

    elif game_id == "liars_dice":
        num_hands = max(1, int(board.get("numHands", 5)))
        hand = int(board.get("hand", 1))
        wins_needed = (num_hands // 2) + 1
        rem_frac = 0.1 * max(0, num_hands - hand) / num_hands
        for s, row in by_seat.items():
            wins = float(row.get("score", 0))
            seat_clocks[s] = round(max(0.0, float(wins_needed - wins) + rem_frac), 3)

        leader_row = standings_rows[0]
        leader_path = (
            f"First to {wins_needed} round wins "
            f"({int(leader_row['score'])}/{num_hands})"
        )

    elif game_id == "diplomacy":
        seasons_done = int(board.get("seasonsCompleted", 0))
        max_seasons = max(1, int(board.get("maxSeasons", 12)))
        rem_seasons = max(0.5, float(max_seasons - seasons_done))
        leader_scs = float(standings_rows[0]["score"]) if standings_rows else 0.0
        for s, row in by_seat.items():
            scs = float(row.get("score", 0))
            units = float(row.get("units", scs))
            eff_sc = scs + 0.08 * units
            clock = max(
                0.0,
                (18.0 - eff_sc) * 0.35
                + max(0.0, leader_scs - scs) * 0.4
                + rem_seasons * 0.2,
            )
            seat_clocks[s] = round(clock, 3)

        leader_row = standings_rows[0]
        leader_path = (
            f"18-SC solo or {max_seasons}-season majority "
            f"({int(leader_row['score'])} SC)"
        )

    else:
        max_score = max((float(r["score"]) for r in standings_rows), default=0.0)
        for s, row in by_seat.items():
            seat_clocks[s] = round(max(1.0, max_score - float(row["score"]) + 1.0), 3)
        leader_row = standings_rows[0]
        leader_path = f"Score lead ({int(leader_row['score'])})"

    # Ensure leader_seat aligns strictly with lowest clock (tie-broken by standings rank)
    rank_order = {int(r["seat"]): i for i, r in enumerate(standings_rows)}
    leader_seat = min(
        seat_clocks.keys(),
        key=lambda s: (seat_clocks[s], rank_order.get(s, 999)),
    )
    leader_meta = by_seat[leader_seat]
    return {
        "leader_seat": int(leader_seat),
        "leader_faction": str(leader_meta["faction"]),
        "leader_path": leader_path,
        "turns_to_close": round(float(seat_clocks[leader_seat]), 3),
        "seat_clocks": {int(s): round(float(c), 3) for s, c in seat_clocks.items()},
        "game": game_id,
        "leader_score": int(leader_meta["score"]),
    }


def _short_action_label(action_label: str) -> str:
    """Compact an action label for concise <20-word threat-clock reasons."""
    clean = re.sub(r"\s+", " ", str(action_label or "").strip())
    if not clean:
        return "move"
    tokens = clean.split(" ")
    if len(tokens) > 3:
        return " ".join(tokens[:3])
    return clean[:32]


def format_threat_clock_reason(
    clock_info: dict[str, Any], action_label: str, is_deny: bool
) -> str:
    """Format a concise <20-word reason naming the leader, clock, and advance/deny intent."""
    leader = str(clock_info.get("leader_faction") or f"Seat {clock_info.get('leader_seat', 0)}")
    clock_val = clock_info.get("turns_to_close", 0.0)
    try:
        clock_str = f"{float(clock_val):.1f}"
    except (TypeError, ValueError):
        clock_str = str(clock_val)

    short_act = _short_action_label(action_label)
    if is_deny:
        reason = f"Deny leader {leader} (clock {clock_str}t); play {short_act} to slow their close."
    else:
        reason = f"Leader {leader} (clock {clock_str}t); advance win path via {short_act}."

    words = reason.split()
    if len(words) >= 20:
        reason = " ".join(words[:18]).rstrip(",;:") + "."
    return reason


def score_counterfactual_action(
    env: ArenaEnv,
    seat: int,
    action_idx: int,
    raw_action: Any = None,
    action_label: str | None = None,
) -> float:
    """Evaluate a legal 1-based action_idx via deep-copied counterfactual without mutating env."""
    clock_before = extract_threat_clock(env)
    standings_before = env.standings()
    score_before = {int(r["seat"]): float(r["score"]) for r in standings_before}

    leader_seat_before = int(clock_before["leader_seat"])
    if leader_seat_before != seat:
        target_seat = leader_seat_before
    else:
        others = [int(r["seat"]) for r in standings_before if int(r["seat"]) != seat]
        target_seat = others[0] if others else seat

    self_clock_before = float(clock_before["seat_clocks"][seat])
    target_clock_before = float(clock_before["seat_clocks"][target_seat])

    board_before = env.board_summary()
    pre_build_avail = False
    if getattr(env, "game_id", "") == "catan" and raw_action is None:
        # Safe to inspect playable_actions directly on Catan without mutating state
        pre_build_avail = any(
            a.action_type.name in ("BUILD_CITY", "BUILD_SETTLEMENT")
            for a in getattr(env.game.state, "playable_actions", [])
        )

    cloned = copy.deepcopy(env)
    if raw_action is None:
        legal_acts = cloned.legal_actions(seat)
        if action_idx < 1 or action_idx > len(legal_acts):
            raise ValueError(
                f"Invalid 1-based action_idx={action_idx} for {len(legal_acts)} legal actions."
            )
        _, resolved_label, raw_action = legal_acts[action_idx - 1]
        if action_label is None:
            action_label = resolved_label
    elif action_label is None:
        action_label = str(raw_action)

    cloned.step(seat, raw_action)

    clock_after = extract_threat_clock(cloned)
    score_after = {int(r["seat"]): float(r["score"]) for r in cloned.standings()}

    self_clock_after = float(clock_after["seat_clocks"][seat])
    target_clock_after = float(clock_after["seat_clocks"][target_seat])

    clock_adv = (target_clock_after - target_clock_before) - (
        self_clock_after - self_clock_before
    )

    raw_score_delta = score_after[seat] - score_before[seat]
    game_id = getattr(env, "game_id", "")
    if game_id == "holdem":
        bb = max(1.0, float(getattr(env, "big_blind", 100)))
        score_delta = raw_score_delta / bb
    else:
        score_delta = raw_score_delta

    extra = 0.0
    lbl_up = str(action_label or "").upper()

    if game_id == "catan":
        # Bonus if trade/action unlocks an immediate settlement/city on the same turn
        if (
            not cloned.is_done()
            and cloned.current_player() == seat
            and not pre_build_avail
            and any(
                "BUILD_CITY" in lbl or "BUILD_SETTLEMENT" in lbl
                for _, lbl, _ in cloned.legal_actions(seat)
            )
        ):
            extra += 0.35
        if "MOVE_ROBBER" in lbl_up:
            leader_fid = env.seat_faction(target_seat)[1].upper()
            if leader_fid in lbl_up:
                extra += 0.15
        if "BUILD_CITY" in lbl_up:
            extra += 0.25
        elif "BUILD_SETTLEMENT" in lbl_up:
            extra += 0.20
        elif "BUILD_ROAD" in lbl_up:
            extra += 0.05
        elif "BUY_DEVELOPMENT_CARD" in lbl_up:
            extra += 0.08
        elif "END_TURN" in lbl_up:
            extra -= 0.02

    elif game_id == "holdem":
        hand_before = int(board_before.get("hand", 1))
        board_after = cloned.board_summary()
        hand_after = int(board_after.get("hand", 1))
        if not cloned.is_done() and hand_after == hand_before:
            fid = env.seat_faction(seat)[1]
            hole = list((board_before.get("holeCards") or {}).get(fid, []))
            community = list(board_before.get("boardCards") or [])
            strength = _evaluate_holdem_hand_strength(hole, community)
            bb = max(1.0, float(getattr(env, "big_blind", 100)))
            pot_bb = float(board_after.get("pot", 0)) / bb
            spent_before = float((board_before.get("spent") or {}).get(fid, 0))
            spent_after = float((board_after.get("spent") or {}).get(fid, 0))
            added_bb = max(0.0, (spent_after - spent_before) / bb)

            if "FOLD" in lbl_up:
                # Folding avoids risking chips with weak hands, loses equity with strong hands
                extra += 0.25 - 0.85 * strength
            elif "ALLIN" in lbl_up:
                extra += (strength - 0.62) * 1.4 + 0.08 * min(pot_bb, 10.0) * (strength - 0.5)
            elif "RAISE" in lbl_up or "BET" in lbl_up:
                extra += (strength - 0.48) * 1.1 + 0.05 * min(pot_bb, 8.0) * (strength - 0.45) - 0.02 * added_bb
            elif "CALL" in lbl_up or "CHECK" in lbl_up:
                extra += (strength - 0.36) * 0.85 - 0.03 * added_bb

    elif game_id == "diplomacy":
        if " - " in lbl_up:
            extra += 0.05

    return round(float(clock_adv + score_delta + extra), 6)
