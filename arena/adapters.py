"""Unified game environment adapters for the Multi-Game Strategy Arena."""

from __future__ import annotations

from abc import ABC, abstractmethod
import itertools
import random
import re
from typing import Any

import catanatron
from catanatron import Color as CatanColor
from catanatron.models.player import RandomPlayer as CatanDummyPlayer
import diplomacy
import pyspiel


class ArenaEnv(ABC):
    """Uniform interface across turn-based and simultaneous strategy games."""

    game_id: str
    replay_game: str
    replay_subgame: str | None
    score_label: str
    num_seats: int

    @abstractmethod
    def reset(self, seed: int) -> None:
        """Reset the environment with a deterministic seed."""

    @abstractmethod
    def current_player(self) -> int | None:
        """Return the 0-based seat index that must act next, or None if done."""

    @abstractmethod
    def observe(self, seat: int) -> str:
        """Return a concise, game-state observation string visible to `seat`."""

    @abstractmethod
    def legal_actions(self, seat: int) -> list[tuple[int, str, Any]]:
        """Return 1-based list of (idx, label, raw_action) legal for `seat`."""

    @abstractmethod
    def step(self, seat: int, raw_action: Any) -> None:
        """Apply `raw_action` for `seat` and advance the game state."""

    @abstractmethod
    def is_done(self) -> bool:
        """Return True if the match has reached a terminal state or cap."""

    @abstractmethod
    def standings(self) -> list[dict[str, Any]]:
        """Return per-seat standings dicts sorted by rank (best first)."""

    @abstractmethod
    def turn_number(self) -> int:
        """Return the current 0-based/1-based decision turn counter."""

    @abstractmethod
    def year_label(self) -> str:
        """Return a human-readable phase/turn/hand label for UI display."""

    def seat_faction(self, seat: int) -> tuple[str, str]:
        """Return (display_faction_name, faction_id) for `seat`."""
        return (f"Seat {seat}", f"seat_{seat}")

    def board_summary(self) -> dict[str, Any]:
        """Return a structured, JSON-serializable board snapshot for spectator UI."""
        return {"kind": self.game_id}


# ---------------------------------------------------------------------------
# 1. Diplomacy Adapter
# ---------------------------------------------------------------------------

_DIPLOMACY_POWERS = [
    "AUSTRIA",
    "ENGLAND",
    "FRANCE",
    "GERMANY",
    "ITALY",
    "RUSSIA",
    "TURKEY",
]
_DEFAULT_4P_POWERS = ["ENGLAND", "FRANCE", "GERMANY", "RUSSIA"]


class DiplomacyArenaEnv(ArenaEnv):
    """Diplomacy adapter with simultaneous phases grouped into tactical packages."""

    game_id = "diplomacy"
    replay_game = "diplomacy"
    replay_subgame = None
    score_label = "Supply Centers"

    def __init__(
        self,
        num_players: int = 4,
        powers: list[str] | None = None,
        max_seasons: int = 12,
        max_choices: int = 16,
    ) -> None:
        if powers is not None:
            self.powers = [p.upper() for p in powers]
        elif num_players == 4:
            self.powers = list(_DEFAULT_4P_POWERS)
        else:
            self.powers = list(_DIPLOMACY_POWERS[: max(2, min(7, num_players))])
        self.num_seats = len(self.powers)
        self.active_power_set = set(self.powers)
        self.max_seasons = max_seasons
        self.max_choices = max_choices

        self.game: diplomacy.Game | None = None
        self._rng = random.Random(0)
        self._pending_seats: list[int] = []
        self._submitted: dict[int, list[str]] = {}
        self._last_orders: dict[str, list[str]] = {}
        self._seasons_completed = 0
        self._phases_completed = 0
        self._turn = 0
        self._cached_phase: str = ""
        self._cached_possible: dict[str, list[str]] = {}

    def seat_faction(self, seat: int) -> tuple[str, str]:
        p = self.powers[seat]
        return (p.title(), p.lower())

    def reset(self, seed: int) -> None:
        self._rng = random.Random(seed)
        self.game = diplomacy.Game()
        self._pending_seats = []
        self._submitted = {}
        self._last_orders = {}
        self._seasons_completed = 0
        self._phases_completed = 0
        self._turn = 0
        self._prepare_phase()

    def _default_orders_for_power(self, power: str) -> list[str]:
        assert self.game is not None
        locs = self.game.get_orderable_locations(power)
        if not locs:
            return []
        possible = self._cached_possible
        phase = self.game.get_current_phase()
        if phase.endswith("A"):
            delta = len(self.game.get_centers(power)) - len(self.game.get_units(power))
            if delta > 0:
                return ["WAIVE" for loc in locs if "WAIVE" in possible.get(loc, [])]
            need = abs(delta)
            out = []
            for loc in locs[:need]:
                opts = possible.get(loc, [])
                if opts:
                    out.append(opts[0])
            return out
        orders = []
        for loc in locs:
            opts = possible.get(loc, [])
            if not opts:
                continue
            holds = [o for o in opts if o.endswith(" H")]
            orders.append(holds[0] if holds else opts[0])
        return orders

    def _process_phase(self) -> None:
        assert self.game is not None
        phase = self.game.get_current_phase()
        if phase.endswith("M"):
            self._seasons_completed += 1
        self.game.process()
        self._phases_completed += 1

    def _prepare_phase(self) -> None:
        assert self.game is not None
        while not self.is_done():
            self._cached_phase = self.game.get_current_phase()
            self._cached_possible = self.game.get_all_possible_orders()
            pending = [
                seat
                for seat, p in enumerate(self.powers)
                if self.game.get_orderable_locations(p)
            ]
            if pending:
                self._pending_seats = pending
                self._submitted = {}
                return
            for p in self.game.powers:
                if p not in self.active_power_set:
                    orders = self._default_orders_for_power(p)
                    if orders:
                        self.game.set_orders(p, orders)
            self._process_phase()
        self._pending_seats = []

    def is_done(self) -> bool:
        if self.game is None:
            return False
        if self.game.is_game_done:
            return True
        if any(len(self.game.get_centers(p)) >= 18 for p in self.game.powers):
            return True
        if self._seasons_completed >= self.max_seasons:
            return True
        if self._phases_completed >= self.max_seasons * 4:
            return True
        return False

    def current_player(self) -> int | None:
        if self.is_done() or not self._pending_seats:
            return None
        return self._pending_seats[0]

    def observe(self, seat: int) -> str:
        assert self.game is not None
        power = self.powers[seat]
        phase = self.game.get_current_phase()
        lines = [
            f"Phase: {self.year_label()} ({phase}) | Seasons completed: {self._seasons_completed}/{self.max_seasons}",
            "Supply Centers & Units:",
        ]
        for idx, p in enumerate(self.powers):
            scs = self.game.get_centers(p)
            units = self.game.get_units(p)
            tag = " (YOU)" if idx == seat else ""
            lines.append(
                f"  - Seat {idx} {p}{tag}: {len(scs)} SC {sorted(scs)} | Units: {units}"
            )
        others = [p for p in self.game.powers if p not in self.active_power_set]
        if others:
            other_sc = {p: len(self.game.get_centers(p)) for p in others}
            lines.append(f"Neutral/Hold Powers SC: {other_sc}")
        if self._last_orders:
            recent = [f"{p}: {', '.join(o[:3])}" for p, o in list(self._last_orders.items())[:4]]
            lines.append("Recent Orders: " + " | ".join(recent))
        lines.append(f"Your Orderable Locations ({power}): {self.game.get_orderable_locations(power)}")
        return "\n".join(lines)

    def legal_actions(self, seat: int) -> list[tuple[int, str, Any]]:
        assert self.game is not None
        power = self.powers[seat]
        locs = self.game.get_orderable_locations(power)
        possible = self._cached_possible or self.game.get_all_possible_orders()
        phase = self.game.get_current_phase()
        if not locs:
            return [(1, "NO_ORDERS", [])]

        candidates: list[list[str]] = []
        seen: set[tuple[str, ...]] = set()

        def add_pkg(orders: list[str]) -> None:
            key = tuple(orders)
            if orders and key not in seen:
                seen.add(key)
                candidates.append(orders)

        if phase.endswith("A"):
            delta = len(self.game.get_centers(power)) - len(self.game.get_units(power))
            need = abs(delta)
            if delta > 0:
                waives = ["WAIVE" for loc in locs if "WAIVE" in possible.get(loc, [])]
                if waives:
                    add_pkg(waives)
                non_waive_per_loc = {
                    loc: [o for o in possible.get(loc, []) if o != "WAIVE"] for loc in locs
                }
                usable_locs = [loc for loc in locs if non_waive_per_loc[loc]]
                for _ in range(self.max_choices * 2):
                    if len(candidates) >= self.max_choices:
                        break
                    chosen = self._rng.sample(usable_locs, min(need, len(usable_locs)))
                    pkg = []
                    for loc in locs:
                        if loc in chosen:
                            pkg.append(self._rng.choice(non_waive_per_loc[loc]))
                        elif "WAIVE" in possible.get(loc, []):
                            pkg.append("WAIVE")
                    add_pkg(pkg)
            else:
                # Disband exactly `need` units
                for _ in range(self.max_choices * 2):
                    if len(candidates) >= self.max_choices:
                        break
                    chosen = self._rng.sample(locs, min(need, len(locs)))
                    pkg = [
                        self._rng.choice(possible[loc])
                        for loc in chosen
                        if possible.get(loc)
                    ]
                    add_pkg(pkg)
        else:
            # Movement or Retreat phase
            add_pkg(self._default_orders_for_power(power))
            owned = set(self.game.get_centers(power))
            # Prefer moves to unowned centers, then general moves/supports
            scored_per_loc: list[list[str]] = []
            for loc in locs:
                opts = list(possible.get(loc, []))
                moves_unowned = [
                    o for o in opts if " - " in o and o.split(" - ")[-1].split("/")[0] not in owned
                ]
                supports = [o for o in opts if " S " in o]
                other_moves = [o for o in opts if " - " in o and o not in moves_unowned]
                ordered = moves_unowned + supports + other_moves + [
                    o for o in opts if o not in moves_unowned and o not in supports and o not in other_moves
                ]
                scored_per_loc.append(ordered)

            # Top tactical aggressive combinations
            for bias in range(min(4, max((len(x) for x in scored_per_loc), default=1))):
                pkg = [opts[min(bias, len(opts) - 1)] for opts in scored_per_loc if opts]
                add_pkg(pkg)

            # Random diverse valid packages
            for _ in range(self.max_choices * 3):
                if len(candidates) >= self.max_choices:
                    break
                pkg = [self._rng.choice(possible[loc]) for loc in locs if possible.get(loc)]
                add_pkg(pkg)

        if not candidates:
            candidates.append(self._default_orders_for_power(power))

        return [
            (idx, " ; ".join(pkg), pkg)
            for idx, pkg in enumerate(candidates[: self.max_choices], start=1)
        ]

    def step(self, seat: int, raw_action: Any) -> None:
        assert self.game is not None
        power = self.powers[seat]
        if raw_action:
            self.game.set_orders(power, list(raw_action))
            self._last_orders[power] = list(raw_action)
        self._submitted[seat] = list(raw_action or [])
        if self._pending_seats and self._pending_seats[0] == seat:
            self._pending_seats.pop(0)
        elif seat in self._pending_seats:
            self._pending_seats.remove(seat)
        self._turn += 1

        if not self._pending_seats:
            for p in self.game.powers:
                if p not in self.active_power_set:
                    orders = self._default_orders_for_power(p)
                    if orders:
                        self.game.set_orders(p, orders)
            self._process_phase()
            self._prepare_phase()

    def turn_number(self) -> int:
        return self._turn

    def year_label(self) -> str:
        if self.game is None:
            return "1901 Spring"
        phase = self.game.get_current_phase()
        if phase == "COMPLETED":
            return f"{1901 + max(0, (self._seasons_completed - 1) // 2)} Final"
        season_map = {"S": "Spring", "F": "Fall", "W": "Winter"}
        if len(phase) >= 6:
            season = season_map.get(phase[0], phase[0])
            year = phase[1:5]
            suffix = " Retreat" if phase.endswith("R") else ""
            return f"{year} {season}{suffix}"
        return phase

    def standings(self) -> list[dict[str, Any]]:
        assert self.game is not None
        rows = []
        for seat, p in enumerate(self.powers):
            scs = len(self.game.get_centers(p))
            units = len(self.game.get_units(p))
            rows.append(
                {
                    "seat": seat,
                    "faction": p.title(),
                    "factionId": p.lower(),
                    "score": int(scs),
                    "units": int(units),
                    "win": False,
                    "victory_type": "18-SC Solo" if scs >= 18 else "Supply Center Majority",
                    "summary": f"{p.title()} finished with {scs} supply centers and {units} units.",
                }
            )
        rows.sort(key=lambda r: (r["score"], r["units"], -r["seat"]), reverse=True)
        if rows:
            rows[0]["win"] = True
        return rows

    def board_summary(self) -> dict[str, Any]:
        """Return power -> supply center list/count and recent orders for spectator UI."""
        if self.game is None:
            return {"kind": "diplomacy", "powers": {}}
        powers_map: dict[str, Any] = {}
        for p in self.game.powers:
            centers = sorted(self.game.get_centers(p))
            powers_map[p] = {
                "count": len(centers),
                "centers": centers,
                "units": list(self.game.get_units(p)),
                "active": p in self.active_power_set,
            }
        return {
            "kind": "diplomacy",
            "phase": self.game.get_current_phase(),
            "seasonsCompleted": self._seasons_completed,
            "maxSeasons": self.max_seasons,
            "activePowers": list(self.powers),
            "powers": powers_map,
            "lastOrders": dict(self._last_orders),
        }


# ---------------------------------------------------------------------------
# 2. Catanatron Adapter
# ---------------------------------------------------------------------------


class CatanArenaEnv(ArenaEnv):
    """4-player Settlers of Catan adapter via Catanatron."""

    game_id = "catan"
    replay_game = "catan"
    replay_subgame = None
    score_label = "Victory Points"

    def __init__(self, num_players: int = 4, max_actions: int = 480) -> None:
        self.num_seats = max(2, min(4, num_players))
        self.max_actions = max_actions
        self.game: catanatron.Game | None = None
        self.colors: list[CatanColor] = []
        self._turn = 0
        self._last_event = ""

    def seat_faction(self, seat: int) -> tuple[str, str]:
        if self.colors and seat < len(self.colors):
            name = self.colors[seat].value.title()
            return (name, name.lower())
        defaults = ["Red", "Blue", "White", "Orange"]
        name = defaults[seat % len(defaults)]
        return (name, name.lower())

    def reset(self, seed: int) -> None:
        all_colors = [CatanColor.RED, CatanColor.BLUE, CatanColor.WHITE, CatanColor.ORANGE]
        players = [CatanDummyPlayer(c) for c in all_colors[: self.num_seats]]
        self.game = catanatron.Game(players, seed=seed)
        self.colors = list(self.game.state.colors)
        self._turn = 0
        self._last_event = "Game started."

    def is_done(self) -> bool:
        if self.game is None:
            return False
        return self.game.winning_color() is not None or self._turn >= self.max_actions

    def current_player(self) -> int | None:
        if self.game is None or self.is_done():
            return None
        color = self.game.state.current_color()
        return self.game.state.color_to_index[color]

    def observe(self, seat: int) -> str:
        assert self.game is not None
        st = self.game.state
        ps = st.player_state
        lines = [
            f"Action: {self._turn}/{self.max_actions} | Catan Turn: {st.num_turns} | Phase: {'Initial Build' if st.is_initial_build_phase else 'Main'}",
            f"Last Event: {self._last_event}",
            "Players:",
        ]
        for i, col in enumerate(self.colors):
            vp = ps.get(f"P{i}_VICTORY_POINTS", 0)
            roads_left = ps.get(f"P{i}_ROADS_AVAILABLE", 0)
            setts_left = ps.get(f"P{i}_SETTLEMENTS_AVAILABLE", 0)
            cities_left = ps.get(f"P{i}_CITIES_AVAILABLE", 0)
            res_total = sum(
                ps.get(f"P{i}_{r}_IN_HAND", 0)
                for r in ("WOOD", "BRICK", "SHEEP", "WHEAT", "ORE")
            )
            tags = []
            if ps.get(f"P{i}_HAS_ROAD"):
                tags.append("LongestRoad")
            if ps.get(f"P{i}_HAS_ARMY"):
                tags.append("LargestArmy")
            you = " (YOU)" if i == seat else ""
            lines.append(
                f"  - Seat {i} {col.value}{you}: {vp} Public VP | Built S:{5 - setts_left} C:{4 - cities_left} R:{15 - roads_left} | Cards:{res_total}"
                + (f" [{','.join(tags)}]" if tags else "")
            )
        hand = {
            r: ps.get(f"P{seat}_{r}_IN_HAND", 0)
            for r in ("WOOD", "BRICK", "SHEEP", "WHEAT", "ORE")
        }
        actual_vp = ps.get(f"P{seat}_ACTUAL_VICTORY_POINTS", 0)
        lines.append(f"Your Private Hand (Actual VP={actual_vp}): {hand}")
        return "\n".join(lines)

    def legal_actions(self, seat: int) -> list[tuple[int, str, Any]]:
        assert self.game is not None
        actions = list(self.game.state.playable_actions)
        return [
            (idx, f"{a.action_type.name} {a.value}", a)
            for idx, a in enumerate(actions, start=1)
        ]

    def step(self, seat: int, raw_action: Any) -> None:
        assert self.game is not None
        self._last_event = f"{self.colors[seat].value} -> {raw_action.action_type.name} {raw_action.value}"
        self.game.execute(raw_action)
        self._turn += 1

    def turn_number(self) -> int:
        return self._turn

    def year_label(self) -> str:
        if self.game is None:
            return "Turn 0"
        return f"Turn {self.game.state.num_turns}"

    def standings(self) -> list[dict[str, Any]]:
        assert self.game is not None
        ps = self.game.state.player_state
        win_col = self.game.winning_color()
        rows = []
        for seat, col in enumerate(self.colors):
            actual_vp = int(ps.get(f"P{seat}_ACTUAL_VICTORY_POINTS", 0))
            public_vp = int(ps.get(f"P{seat}_VICTORY_POINTS", 0))
            res_total = sum(
                int(ps.get(f"P{seat}_{r}_IN_HAND", 0))
                for r in ("WOOD", "BRICK", "SHEEP", "WHEAT", "ORE")
            )
            is_win = win_col == col
            rows.append(
                {
                    "seat": seat,
                    "faction": col.value.title(),
                    "factionId": col.value.lower(),
                    "score": actual_vp,
                    "public_vp": public_vp,
                    "resources": res_total,
                    "win": is_win,
                    "victory_type": "10-VP Victory" if win_col is not None else "Turn-Cap VP Leader",
                    "summary": f"{col.value.title()} finished with {actual_vp} VP ({public_vp} public).",
                }
            )
        rows.sort(
            key=lambda r: (r["win"], r["score"], r["public_vp"], r["resources"], -r["seat"]),
            reverse=True,
        )
        if win_col is None and rows:
            rows[0]["win"] = True
        return rows

    def board_summary(self) -> dict[str, Any]:
        """Return player VP/buildings, hex tiles, and structures for spectator UI."""
        if self.game is None:
            return {"kind": "catan", "players": {}, "hexes": [], "buildings": [], "roads": []}
        st = self.game.state
        ps = st.player_state
        board = st.board
        players_map: dict[str, Any] = {}
        for i, col in enumerate(self.colors):
            key = col.value.lower()
            players_map[key] = {
                "seat": i,
                "faction": col.value.title(),
                "vp": int(ps.get(f"P{i}_ACTUAL_VICTORY_POINTS", 0)),
                "publicVp": int(ps.get(f"P{i}_VICTORY_POINTS", 0)),
                "settlements": 5 - int(ps.get(f"P{i}_SETTLEMENTS_AVAILABLE", 5)),
                "cities": 4 - int(ps.get(f"P{i}_CITIES_AVAILABLE", 4)),
                "roads": 15 - int(ps.get(f"P{i}_ROADS_AVAILABLE", 15)),
                "cards": sum(
                    int(ps.get(f"P{i}_{r}_IN_HAND", 0))
                    for r in ("WOOD", "BRICK", "SHEEP", "WHEAT", "ORE")
                ),
                "longestRoad": bool(ps.get(f"P{i}_HAS_ROAD")),
                "largestArmy": bool(ps.get(f"P{i}_HAS_ARMY")),
            }

        node_lookup: dict[int, tuple[int, int, int, str]] = {}
        hexes: list[dict[str, Any]] = []
        robber = board.robber_coordinate
        for coord, tile in board.map.land_tiles.items():
            q, r, s = int(coord[0]), int(coord[1]), int(coord[2])
            res = getattr(tile, "resource", None)
            num = getattr(tile, "number", None)
            hexes.append(
                {
                    "q": q,
                    "r": r,
                    "s": s,
                    "resource": str(res) if res is not None else "DESERT",
                    "number": int(num) if num is not None else None,
                    "hasRobber": tuple(coord) == tuple(robber),
                }
            )
            for ref, nid in tile.nodes.items():
                if nid not in node_lookup:
                    node_lookup[nid] = (q, r, s, ref.name)

        buildings: list[dict[str, Any]] = []
        for nid, (col, btype) in board.buildings.items():
            loc = node_lookup.get(nid)
            if loc is None:
                continue
            buildings.append(
                {
                    "color": col.value.lower(),
                    "kind": str(btype),
                    "q": loc[0],
                    "r": loc[1],
                    "s": loc[2],
                    "corner": loc[3],
                }
            )

        roads: list[dict[str, Any]] = []
        seen_edges: set[tuple[int, int]] = set()
        for edge, col in board.roads.items():
            a, b = min(edge[0], edge[1]), max(edge[0], edge[1])
            if (a, b) in seen_edges:
                continue
            seen_edges.add((a, b))
            la, lb = node_lookup.get(a), node_lookup.get(b)
            if la is None or lb is None:
                continue
            roads.append(
                {
                    "color": col.value.lower(),
                    "a": [la[0], la[1], la[2], la[3]],
                    "b": [lb[0], lb[1], lb[2], lb[3]],
                }
            )

        return {
            "kind": "catan",
            "phase": "Initial Build" if st.is_initial_build_phase else "Main",
            "lastEvent": self._last_event,
            "players": players_map,
            "hexes": hexes,
            "buildings": buildings,
            "roads": roads,
        }


# ---------------------------------------------------------------------------
# 3. Liar's Dice Adapter (OpenSpiel)
# ---------------------------------------------------------------------------


class LiarsDiceArenaEnv(ArenaEnv):
    """Multi-hand Liar's Dice adapter using OpenSpiel (supports 2..4 seats via pairwise hands)."""

    game_id = "liars_dice"
    replay_game = "openspiel"
    replay_subgame = "liars_dice"
    score_label = "Round Wins"

    def __init__(
        self,
        num_players: int = 2,
        num_hands: int = 5,
        num_dice: int = 2,
        dice_sides: int = 6,
    ) -> None:
        self.num_seats = max(2, min(4, num_players))
        self.num_hands = max(1, num_hands)
        self.num_dice = num_dice
        self.dice_sides = dice_sides
        self.os_game = pyspiel.load_game(
            f"liars_dice(players=2,numdice={num_dice},dice_sides={dice_sides})"
        )
        self.state: Any = None
        self._rng = random.Random(0)
        self._hand_idx = 0
        self._pair: tuple[int, int] = (0, 1)
        self._wins: list[int] = []
        self._turn = 0
        self._history: list[str] = []

    def seat_faction(self, seat: int) -> tuple[str, str]:
        return (f"DiceSeat-{seat + 1}", f"dice_{seat + 1}")

    def _pair_for_hand(self, hand_idx: int) -> tuple[int, int]:
        if self.num_seats == 2:
            return (0, 1) if hand_idx % 2 == 0 else (1, 0)
        pairs = list(itertools.combinations(range(self.num_seats), 2))
        pair = pairs[hand_idx % len(pairs)]
        return pair if (hand_idx // len(pairs)) % 2 == 0 else (pair[1], pair[0])

    def _start_hand(self) -> None:
        self._pair = self._pair_for_hand(self._hand_idx)
        self.state = self.os_game.new_initial_state()
        self._history = []
        while self.state.is_chance_node():
            outs = self.state.chance_outcomes()
            act = self._rng.choices([a for a, _ in outs], weights=[p for _, p in outs])[0]
            self.state.apply_action(act)

    def reset(self, seed: int) -> None:
        self._rng = random.Random(seed)
        self._hand_idx = 0
        self._wins = [0] * self.num_seats
        self._turn = 0
        self._start_hand()

    def is_done(self) -> bool:
        return self._hand_idx >= self.num_hands

    def current_player(self) -> int | None:
        if self.is_done() or self.state is None or self.state.is_terminal():
            return None
        return self._pair[self.state.current_player()]

    def observe(self, seat: int) -> str:
        assert self.state is not None
        os_p = 0 if self._pair[0] == seat else 1
        info = self.state.information_state_string(os_p)
        dice_part = info[: self.num_dice]
        bids_part = info[self.num_dice :]
        lines = [
            f"Hand: {self._hand_idx + 1}/{self.num_hands} | Active Pair: Seat {self._pair[0]} vs Seat {self._pair[1]}",
            "Match Scoreboard (Round Wins): "
            + ", ".join(f"Seat {i}: {w}" for i, w in enumerate(self._wins)),
            f"Your Private Dice (Seat {seat}): {list(dice_part)} ({self.num_dice}x d{self.dice_sides} per player)",
            f"Recent Bid History: {', '.join(self._history[-6:]) if self._history else 'Opening bid'}",
            f"InfoState Code: {dice_part} | {bids_part}",
        ]
        return "\n".join(lines)

    def legal_actions(self, seat: int) -> list[tuple[int, str, Any]]:
        assert self.state is not None
        os_p = self.state.current_player()
        acts = self.state.legal_actions()
        return [
            (idx, self.state.action_to_string(os_p, a), int(a))
            for idx, a in enumerate(acts, start=1)
        ]

    def step(self, seat: int, raw_action: Any) -> None:
        assert self.state is not None
        os_p = self.state.current_player()
        label = self.state.action_to_string(os_p, int(raw_action))
        self._history.append(f"S{seat}:{label}")
        self.state.apply_action(int(raw_action))
        self._turn += 1
        while not self.state.is_terminal() and self.state.is_chance_node():
            outs = self.state.chance_outcomes()
            act = self._rng.choices([a for a, _ in outs], weights=[p for _, p in outs])[0]
            self.state.apply_action(act)
        if self.state.is_terminal():
            rets = self.state.returns()
            for os_idx, g_seat in enumerate(self._pair):
                if rets[os_idx] > 0:
                    self._wins[g_seat] += 1
            self._hand_idx += 1
            if self._hand_idx < self.num_hands:
                self._start_hand()

    def turn_number(self) -> int:
        return self._turn

    def year_label(self) -> str:
        return f"Hand {min(self._hand_idx + 1, self.num_hands)}/{self.num_hands}"

    def standings(self) -> list[dict[str, Any]]:
        rows = []
        for seat in range(self.num_seats):
            faction, fid = self.seat_faction(seat)
            w = int(self._wins[seat])
            rows.append(
                {
                    "seat": seat,
                    "faction": faction,
                    "factionId": fid,
                    "score": w,
                    "win": False,
                    "victory_type": "Multi-Hand Round Wins",
                    "summary": f"{faction} won {w}/{self.num_hands} rounds.",
                }
            )
        rows.sort(key=lambda r: (r["score"], -r["seat"]), reverse=True)
        if rows:
            rows[0]["win"] = True
        return rows

    def board_summary(self) -> dict[str, Any]:
        """Return hand, active pair, rolled dice, recent bid, and round wins for spectator UI."""
        dice_map: dict[str, list[int]] = {}
        if self.state is not None:
            for os_idx, g_seat in enumerate(self._pair):
                info = self.state.information_state_string(os_idx)
                dice_part = info[: self.num_dice]
                dice_map[self.seat_faction(g_seat)[1]] = [
                    int(ch) for ch in dice_part if ch.isdigit()
                ]
        return {
            "kind": "liars_dice",
            "hand": min(self._hand_idx + 1, self.num_hands),
            "numHands": self.num_hands,
            "activePair": list(self._pair),
            "currentSeat": self.current_player(),
            "lastBid": self._history[-1] if self._history else "Opening bid",
            "bidHistory": list(self._history[-8:]),
            "dice": dice_map,
            "wins": {
                self.seat_faction(s)[1]: int(self._wins[s])
                for s in range(self.num_seats)
            },
            "numDice": self.num_dice,
            "diceSides": self.dice_sides,
        }


# ---------------------------------------------------------------------------
# 4. No-Limit Hold'em Adapter (OpenSpiel universal_poker)
# ---------------------------------------------------------------------------


class HoldemArenaEnv(ArenaEnv):
    """Multi-hand 2-4 player No-Limit Hold'em adapter via OpenSpiel universal_poker."""

    game_id = "holdem"
    replay_game = "openspiel"
    replay_subgame = "holdem"
    score_label = "Net Chips"

    def __init__(
        self,
        num_players: int = 4,
        num_hands: int = 10,
        starting_stack: int = 2000,
        small_blind: int = 50,
        big_blind: int = 100,
    ) -> None:
        self.num_seats = max(2, min(4, num_players))
        self.num_hands = max(1, num_hands)
        self.starting_stack = starting_stack
        self.small_blind = small_blind
        self.big_blind = big_blind

        blinds = [small_blind, big_blind] + [0] * (self.num_seats - 2)
        first_p = "1 2 2 2" if self.num_seats == 2 else "3 1 1 1"
        stacks = " ".join([str(starting_stack)] * self.num_seats)
        blinds_str = " ".join(str(b) for b in blinds)
        cfg = (
            f"universal_poker(betting=nolimit,numPlayers={self.num_seats},numRounds=4,"
            f"blind={blinds_str},firstPlayer={first_p},numSuits=4,numRanks=13,"
            f"numHoleCards=2,numBoardCards=0 3 1 1,stack={stacks})"
        )
        self.os_game = pyspiel.load_game(cfg)
        self.state: Any = None
        self._rng = random.Random(0)
        self._hand_idx = 0
        self._net_chips: list[int] = []
        self._folded_seats: set[int] = set()
        self._turn = 0

    def seat_faction(self, seat: int) -> tuple[str, str]:
        return (f"TableSeat-{seat + 1}", f"seat_{seat + 1}")

    def _os_to_seat(self, os_player: int) -> int:
        return (os_player + self._hand_idx) % self.num_seats

    def _seat_to_os(self, seat: int) -> int:
        return (seat - self._hand_idx) % self.num_seats

    def _advance_chance(self) -> None:
        while self.state is not None and not self.state.is_terminal() and self.state.is_chance_node():
            outs = self.state.chance_outcomes()
            act = self._rng.choices([a for a, _ in outs], weights=[p for _, p in outs])[0]
            self.state.apply_action(act)

    def _start_hand(self) -> None:
        self.state = self.os_game.new_initial_state()
        self._folded_seats = set()
        self._advance_chance()

    def reset(self, seed: int) -> None:
        self._rng = random.Random(seed)
        self._hand_idx = 0
        self._net_chips = [0] * self.num_seats
        self._turn = 0
        self._start_hand()

    def is_done(self) -> bool:
        return self._hand_idx >= self.num_hands

    def current_player(self) -> int | None:
        if self.is_done() or self.state is None or self.state.is_terminal():
            return None
        return self._os_to_seat(self.state.current_player())

    def observe(self, seat: int) -> str:
        assert self.state is not None
        os_p = self._seat_to_os(seat)
        info = self.state.information_state_string(os_p)
        lines = [
            f"Hand: {self._hand_idx + 1}/{self.num_hands} | Blinds: {self.small_blind}/{self.big_blind} | Stack/Hand: {self.starting_stack}",
            "Cumulative Net Chips: "
            + ", ".join(f"Seat {i}: {c:+d}" for i, c in enumerate(self._net_chips)),
            f"Your Seat: {seat} (Hand Position P{os_p})",
            f"Table State: {info}",
        ]
        return "\n".join(lines)

    def legal_actions(self, seat: int) -> list[tuple[int, str, Any]]:
        assert self.state is not None
        os_p = self.state.current_player()
        acts = self.state.legal_actions()
        out = []
        for idx, a in enumerate(acts, start=1):
            raw_lbl = self.state.action_to_string(os_p, a)
            lbl = raw_lbl.split("move=")[-1] if "move=" in raw_lbl else raw_lbl
            out.append((idx, lbl, int(a)))
        return out

    def step(self, seat: int, raw_action: Any) -> None:
        assert self.state is not None
        os_p = self.state.current_player()
        act_str = self.state.action_to_string(os_p, int(raw_action))
        if "FOLD" in act_str.upper() or int(raw_action) == 0:
            self._folded_seats.add(seat)
        self.state.apply_action(int(raw_action))
        self._turn += 1
        self._advance_chance()
        if self.state.is_terminal():
            rets = self.state.returns()
            for os_p, delta in enumerate(rets):
                g_seat = self._os_to_seat(os_p)
                self._net_chips[g_seat] += int(round(delta))
            self._hand_idx += 1
            if self._hand_idx < self.num_hands:
                self._start_hand()

    def turn_number(self) -> int:
        return self._turn

    def year_label(self) -> str:
        return f"Hand {min(self._hand_idx + 1, self.num_hands)}/{self.num_hands}"

    def standings(self) -> list[dict[str, Any]]:
        rows = []
        for seat in range(self.num_seats):
            faction, fid = self.seat_faction(seat)
            chips = int(self._net_chips[seat])
            rows.append(
                {
                    "seat": seat,
                    "faction": faction,
                    "factionId": fid,
                    "score": chips,
                    "win": False,
                    "victory_type": "Net Chip Stack Delta",
                    "summary": f"{faction} finished with {chips:+d} net chips over {self.num_hands} hands.",
                }
            )
        rows.sort(key=lambda r: (r["score"], -r["seat"]), reverse=True)
        if rows:
            rows[0]["win"] = True
        return rows

    @staticmethod
    def _split_cards(raw_cards: str) -> list[str]:
        """Split a packed card string like 'Td2d' into ['Td', '2d']."""
        s = raw_cards.strip()
        return [
            s[i : i + 2]
            for i in range(0, len(s) - 1, 2)
            if s[i : i + 2].strip()
        ]

    def board_summary(self) -> dict[str, Any]:
        """Return hand, pot, community cards, hole cards, folded flags, and chip deltas for spectator UI."""
        board_cards: list[str] = []
        hole_cards: dict[str, list[str]] = {
            self.seat_faction(s)[1]: [] for s in range(self.num_seats)
        }
        round_idx = 0
        pot = 0
        in_hand_spent: dict[int, int] = {s: 0 for s in range(self.num_seats)}
        if self.state is not None and not self.is_done():
            txt = str(self.state)
            for line in txt.splitlines():
                if line.startswith("BoardCards "):
                    board_cards = self._split_cards(line[len("BoardCards "):])
                elif line.startswith("P") and " Cards: " in line:
                    m = re.match(r"^P(\d+)\s+Cards:\s*([A-Za-z0-9]+)", line.strip())
                    if m:
                        os_p = int(m.group(1))
                        g_seat = self._os_to_seat(os_p)
                        hole_cards[self.seat_faction(g_seat)[1]] = self._split_cards(m.group(2))
                elif line.startswith("Round: "):
                    try:
                        round_idx = int(line.split(":", 1)[1].strip())
                    except ValueError:
                        round_idx = 0
                elif line.startswith("Spent: "):
                    for m in re.finditer(r"P(\d+):\s*(\d+)", line):
                        os_p = int(m.group(1))
                        amt = int(m.group(2))
                        g_seat = self._os_to_seat(os_p)
                        in_hand_spent[g_seat] = amt
                        pot += amt
        round_names = ["Pre-Flop", "Flop", "Turn", "River"]
        return {
            "kind": "holdem",
            "hand": min(self._hand_idx + 1, self.num_hands),
            "numHands": self.num_hands,
            "street": round_names[min(round_idx, 3)],
            "pot": pot,
            "startingStack": self.starting_stack,
            "smallBlind": self.small_blind,
            "bigBlind": self.big_blind,
            "dealerSeat": self._hand_idx % self.num_seats,
            "currentSeat": self.current_player(),
            "boardCards": board_cards,
            "holeCards": hole_cards,
            "folded": {
                self.seat_faction(s)[1]: (s in self._folded_seats)
                for s in range(self.num_seats)
            },
            "chips": {
                self.seat_faction(s)[1]: int(self._net_chips[s])
                for s in range(self.num_seats)
            },
            "spent": {
                self.seat_faction(s)[1]: int(in_hand_spent.get(s, 0))
                for s in range(self.num_seats)
            },
        }


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def make_env(game: str, num_players: int | None = None, **kwargs: Any) -> ArenaEnv:
    """Instantiate an ArenaEnv adapter by canonical game name."""
    g = game.lower().strip()
    if g == "diplomacy":
        return DiplomacyArenaEnv(num_players=num_players or 4, **kwargs)
    if g == "catan":
        return CatanArenaEnv(num_players=num_players or 4, **kwargs)
    if g == "liars_dice":
        return LiarsDiceArenaEnv(num_players=num_players or 2, **kwargs)
    if g == "holdem":
        return HoldemArenaEnv(num_players=num_players or 4, **kwargs)
    raise ValueError(f"Unknown game: {game!r}. Expected diplomacy|catan|liars_dice|holdem.")
