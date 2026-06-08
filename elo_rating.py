"""Elo rating utilities for GA battle-track evaluation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence


DEFAULT_OPPONENT_ELO: Dict[str, float] = {
    "Greedy": 1000.0,
    "JJJ": 1400.0,
    "Caaaden": 1350.0,
    "Leon": 1300.0,
}

INITIAL_CANDIDATE_ELO = 1000.0
DEFAULT_SELF_PLAY_ELO = 1250.0
ELO_FITNESS_BASE = 1000.0
ELO_FITNESS_SCALE = 400.0


class EloRating:
    """Standard Elo rating with expected-score updates."""

    def __init__(self, k: float = 24.0):
        self.k = k

    def expected(self, ra: float, rb: float) -> float:
        return 1.0 / (1.0 + math.pow(10.0, (rb - ra) / 400.0))

    def update(self, ra: float, rb: float, score_a: float) -> float:
        expected_a = self.expected(ra, rb)
        return ra + self.k * (score_a - expected_a)


def battle_score(winner: int, candidate_side: int) -> float:
    if winner == -1:
        return 0.5
    if winner == candidate_side:
        return 1.0
    return 0.0


def normalize_elo(
    elo: float,
    base: float = ELO_FITNESS_BASE,
    scale: float = ELO_FITNESS_SCALE,
) -> float:
    return (elo - base) / scale


def opponent_elo_for_name(
    name: str,
    opponent_elos: Optional[Dict[str, float]] = None,
    elite_index: Optional[int] = None,
    self_play_elite_elos: Optional[Sequence[float]] = None,
) -> float:
    if name.startswith("Elite-"):
        if self_play_elite_elos is not None and elite_index is not None:
            if 0 <= elite_index < len(self_play_elite_elos):
                return float(self_play_elite_elos[elite_index])
        return DEFAULT_SELF_PLAY_ELO
    lookup = opponent_elos or DEFAULT_OPPONENT_ELO
    return lookup.get(name, INITIAL_CANDIDATE_ELO)


@dataclass
class EloTracker:
    rating: float = INITIAL_CANDIDATE_ELO
    k: float = 24.0

    def __post_init__(self) -> None:
        self._elo = EloRating(self.k)

    def update_against(self, opponent_rating: float, score: float) -> float:
        self.rating = self._elo.update(self.rating, opponent_rating, score)
        return self.rating
