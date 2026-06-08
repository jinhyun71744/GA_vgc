"""Real battle-track evaluator with opponent pool, side-swap, self-play, and Elo fitness."""

from __future__ import annotations

import random
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent
SUBMISSION_DIR = ROOT / "jinSubmission_copy"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SUBMISSION_DIR) not in sys.path:
    sys.path.insert(0, str(SUBMISSION_DIR))

from jinSubmission_copy.config import HeuristicConfig  # type: ignore
from jinSubmission_copy.competitor import JinCompetitor  # type: ignore
from elo_rating import (
    EloTracker,
    INITIAL_CANDIDATE_ELO,
    battle_score,
    normalize_elo,
    opponent_elo_for_name,
)
from opponent_pool import DEFAULT_OPPONENT_POOL, OpponentSpec

from vgc2.battle_engine import BattleEngine, BattleRuleParam, State, StateView
from vgc2.battle_engine.game_state import get_battle_teams
from vgc2.battle_engine.security import sanitized_selection_decision
from vgc2.battle_engine.view import TeamView
from vgc2.competition import Competitor
from vgc2.competition.match import label_teams, run_battle, subteam
from vgc2.util.generator import gen_team


@dataclass(frozen=True)
class BattleEvalConfig:
    n_active: int = 2
    max_team_size: int = 4
    max_pkm_moves: int = 4
    fixed_pool_weight: float = 0.7
    self_play_weight: float = 0.3


DEFAULT_BATTLE_EVAL_CONFIG = BattleEvalConfig()


@dataclass
class BattleEvaluation:
    battle_winrate: float
    fitness: float
    wins: int
    losses: int
    draws: int
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class _MatchStats:
    wins: int = 0
    losses: int = 0
    draws: int = 0
    side0_wins: int = 0
    side1_wins: int = 0

    def winrate(self) -> float:
        decided = self.wins + self.losses
        return self.wins / decided if decided else 0.0


def _configs_equal(left: HeuristicConfig, right: HeuristicConfig) -> bool:
    return left.to_dict() == right.to_dict()


def _run_single_battle(
    left: Competitor,
    right: Competitor,
    seed: int,
    eval_cfg: BattleEvalConfig,
    params: BattleRuleParam,
) -> int:
    """Run one battle. Returns winning side (0=left, 1=right, -1=draw)."""
    rng = np.random.default_rng(seed)
    team_a = gen_team(eval_cfg.max_team_size, eval_cfg.max_pkm_moves, rng)
    team_b = gen_team(eval_cfg.max_team_size, eval_cfg.max_pkm_moves, rng)
    label_teams((team_a, team_b))

    base_team = (team_a, team_b)
    base_view = (TeamView(team_a), TeamView(team_b))
    agent = (left.battlepolicy, right.battlepolicy)
    selector = (left.selectionpolicy, right.selectionpolicy)

    idx = (
        sanitized_selection_decision(selector[0], (base_team[0], base_view[1]), eval_cfg.max_team_size),
        sanitized_selection_decision(selector[1], (base_team[1], base_view[0]), eval_cfg.max_team_size),
    )
    sub = (subteam(base_team[0], base_view[0], idx[0]), subteam(base_team[1], base_view[1], idx[1]))
    team = (sub[0][0], sub[1][0])
    view = (sub[0][1], sub[1][1])
    state = State(get_battle_teams(team, eval_cfg.n_active))
    state_view = (StateView(state, 0, view), StateView(state, 1, view))
    engine = BattleEngine(state, params)
    winner = run_battle(engine, agent, base_view, state_view)
    return winner if winner in (0, 1) else -1


def _record_battle(stats: _MatchStats, candidate_side: int, winner: int) -> None:
    if winner == candidate_side:
        stats.wins += 1
        if candidate_side == 0:
            stats.side0_wins += 1
        else:
            stats.side1_wins += 1
    elif winner == -1:
        stats.draws += 1
    else:
        stats.losses += 1


def _update_elo_for_battle(
    tracker: EloTracker,
    opponent_name: str,
    candidate_side: int,
    winner: int,
    opponent_elos: Optional[Dict[str, float]] = None,
    elite_index: Optional[int] = None,
    self_play_elite_elos: Optional[Sequence[float]] = None,
) -> None:
    opponent_rating = opponent_elo_for_name(
        opponent_name,
        opponent_elos=opponent_elos,
        elite_index=elite_index,
        self_play_elite_elos=self_play_elite_elos,
    )
    tracker.update_against(opponent_rating, battle_score(winner, candidate_side))


def _run_matchup_with_swap(
    candidate: Competitor,
    opponent: Competitor,
    opponent_name: str,
    seed: int,
    eval_cfg: BattleEvalConfig,
    params: BattleRuleParam,
    stats: _MatchStats,
    tracker: EloTracker,
    opponent_elos: Optional[Dict[str, float]] = None,
    elite_index: Optional[int] = None,
    self_play_elite_elos: Optional[Sequence[float]] = None,
) -> None:
    winner_a = _run_single_battle(candidate, opponent, seed, eval_cfg, params)
    _record_battle(stats, 0, winner_a)
    _update_elo_for_battle(tracker, opponent_name, 0, winner_a, opponent_elos, elite_index, self_play_elite_elos)

    winner_b = _run_single_battle(opponent, candidate, seed + 1, eval_cfg, params)
    _record_battle(stats, 1, winner_b)
    _update_elo_for_battle(tracker, opponent_name, 1, winner_b, opponent_elos, elite_index, self_play_elite_elos)


def _merge_stats(target: _MatchStats, source: _MatchStats) -> None:
    target.wins += source.wins
    target.losses += source.losses
    target.draws += source.draws
    target.side0_wins += source.side0_wins
    target.side1_wins += source.side1_wins


def _allocate_weighted_matchups(
    num_matchups: int,
    specs: Sequence[OpponentSpec],
    seed: int,
) -> Dict[str, int]:

    if num_matchups <= 0 or not specs:
        return {}

    rng = random.Random(seed)

    labels = [spec.name for spec in specs]
    weights = [spec.weight for spec in specs]

    picks = rng.choices(
        population=labels,
        weights=weights,
        k=num_matchups,
    )

    allocation = {label: 0 for label in labels}

    for picked in picks:
        allocation[picked] += 1

    return allocation

def _allocate_matchups(num_matchups: int, labels: Sequence[str], seed: int) -> Dict[str, int]:
    if num_matchups <= 0 or not labels:
        return {}
    rng = random.Random(seed)
    order = list(labels)
    rng.shuffle(order)
    allocation = {label: 0 for label in order}
    for idx in range(num_matchups):
        allocation[order[idx % len(order)]] += 1
    return allocation


def _split_matchups(num_matchups: int, eval_cfg: BattleEvalConfig) -> Tuple[int, int]:
    if num_matchups <= 0:
        return 0, 0
    total_weight = eval_cfg.fixed_pool_weight + eval_cfg.self_play_weight
    if total_weight <= 0:
        return num_matchups, 0
    fixed = int(round(num_matchups * (eval_cfg.fixed_pool_weight / total_weight)))
    fixed = max(0, min(num_matchups, fixed))
    return fixed, num_matchups - fixed


def _filter_self_play_elites(
    candidate: HeuristicConfig,
    elites: Sequence[HeuristicConfig],
) -> List[HeuristicConfig]:
    return [elite for elite in elites if not _configs_equal(candidate, elite)]


def _make_self_play_opponent(elite_cfg: HeuristicConfig, index: int) -> Competitor:
    return JinCompetitor(name=f"Elite-{index}", config=elite_cfg)


def _elo_fitness(
    fixed_pool_elo: float,
    overall_elo: float,
    eval_cfg: BattleEvalConfig,
    has_self_play: bool,
) -> float:
    fixed_fitness = normalize_elo(fixed_pool_elo)
    overall_fitness = normalize_elo(overall_elo)
    if has_self_play:
        return eval_cfg.fixed_pool_weight * fixed_fitness + eval_cfg.self_play_weight * overall_fitness
    return fixed_fitness


def evaluate_config_battle(
    cfg: HeuristicConfig,
    seed: int,
    num_matches: int,
    eval_cfg: BattleEvalConfig = DEFAULT_BATTLE_EVAL_CONFIG,
    opponent_pool: Optional[Sequence[OpponentSpec]] = None,
    self_play_elites: Optional[Sequence[HeuristicConfig]] = None,
    starting_elo: float = INITIAL_CANDIDATE_ELO,
    seed_offset: int = 0,
    opponent_elos: Optional[Dict[str, float]] = None,
    self_play_elite_elos: Optional[Sequence[float]] = None,
) -> BattleEvaluation:
    """Evaluate a config across fixed opponents and optional self-play elites."""
    params = BattleRuleParam()
    candidate = JinCompetitor(name="Jin-GA", config=cfg)
    candidate.set_params(params)

    pool = list(opponent_pool or DEFAULT_OPPONENT_POOL)
    elites = list(self_play_elites or [])
    usable_elites = _filter_self_play_elites(cfg, elites)

    fixed_matchups, self_play_matchups = _split_matchups(num_matches, eval_cfg)
    if not usable_elites:
        fixed_matchups = num_matches
        self_play_matchups = 0

    fixed_stats = _MatchStats()
    self_play_stats = _MatchStats()
    per_opponent: Dict[str, _MatchStats] = {}
    tracker = EloTracker(rating=starting_elo)

    eval_seed = seed + seed_offset
    fixed_allocation = _allocate_weighted_matchups(
        fixed_matchups,
        pool,
        seed=eval_seed + 17,
    )
    matchup_idx = 0
    for spec in pool:
        opponent = spec.factory()
        opponent.set_params(params)
        per_opponent[spec.name] = _MatchStats()
        for _ in range(fixed_allocation.get(spec.name, 0)):
            matchup_seed = eval_seed + 100 * matchup_idx
            matchup_stats = _MatchStats()
            _run_matchup_with_swap(
                candidate,
                opponent,
                spec.name,
                matchup_seed,
                eval_cfg,
                params,
                matchup_stats,
                tracker,
                opponent_elos,
                None,
                self_play_elite_elos,
            )
            _merge_stats(fixed_stats, matchup_stats)
            _merge_stats(per_opponent[spec.name], matchup_stats)
            matchup_idx += 1

    fixed_pool_elo = tracker.rating

    self_play_allocation = _allocate_matchups(
        self_play_matchups,
        [f"Elite-{idx}" for idx in range(len(usable_elites))],
        seed=eval_seed + 29,
    )
    for elite_idx, elite_cfg in enumerate(usable_elites):
        opponent = _make_self_play_opponent(elite_cfg, elite_idx)
        opponent.set_params(params)
        label = f"Elite-{elite_idx}"
        per_opponent[label] = _MatchStats()
        for _ in range(self_play_allocation.get(label, 0)):
            matchup_seed = eval_seed + 1000 + 100 * matchup_idx
            matchup_stats = _MatchStats()
            _run_matchup_with_swap(
                candidate,
                opponent,
                label,
                matchup_seed,
                eval_cfg,
                params,
                matchup_stats,
                tracker,
                opponent_elos,
                elite_idx,
                self_play_elite_elos,
            )
            _merge_stats(self_play_stats, matchup_stats)
            _merge_stats(per_opponent[label], matchup_stats)
            matchup_idx += 1

    overall_elo = tracker.rating
    self_play_elo = overall_elo if self_play_matchups > 0 and usable_elites else fixed_pool_elo

    total_stats = _MatchStats()
    _merge_stats(total_stats, fixed_stats)
    _merge_stats(total_stats, self_play_stats)

    fixed_winrate = fixed_stats.winrate()
    self_play_winrate = self_play_stats.winrate()
    battle_winrate = total_stats.winrate()

    side0_total_games = fixed_matchups + self_play_matchups
    side1_total_games = fixed_matchups + self_play_matchups
    side0_winrate = (
        (fixed_stats.side0_wins + self_play_stats.side0_wins) / side0_total_games
        if side0_total_games
        else 0.0
    )
    side1_winrate = (
        (fixed_stats.side1_wins + self_play_stats.side1_wins) / side1_total_games
        if side1_total_games
        else 0.0
    )

    # 추가 
    has_self_play = self_play_matchups > 0 and bool(usable_elites)

    elo_component = _elo_fitness(
        fixed_pool_elo,
        overall_elo,
        eval_cfg,
        has_self_play=has_self_play,
    )

    raw_winrate_component = battle_winrate

    # side imbalance penalty
    side_balance_component = 1.0 - abs(
        side0_winrate - side1_winrate
    )

    # matchup stability
    opponent_winrates = []

    for name, stats in per_opponent.items():
        wr = stats.winrate()
        opponent_winrates.append(wr)

    if len(opponent_winrates) >= 2:
        matchup_std = float(np.std(opponent_winrates))
        matchup_stability_component = max(0.0, 1.0 - matchup_std)
    else:
        matchup_stability_component = 1.0

    # final fitness

    strong_opponent_component = (
        0.45 * per_opponent.get("JJJ", _MatchStats()).winrate()
        + 0.30 * per_opponent.get("Caaaden", _MatchStats()).winrate()
        + 0.30 * per_opponent.get("Jin", _MatchStats()).winrate()
        + 0.10 * per_opponent.get("Leon", _MatchStats()).winrate()
    )

    fitness = (
        0.40 * elo_component
        + 0.25 * strong_opponent_component
        + 0.15 * raw_winrate_component
        + 0.10 * side_balance_component
        + 0.10 * matchup_stability_component
    )

    

    metadata: Dict[str, Any] = {
        "seed": seed,
        "num_matches": num_matches,
        "wins": total_stats.wins,
        "losses": total_stats.losses,
        "draws": total_stats.draws,
        "battle_winrate": battle_winrate,
        "fitness": fitness,
        "elo_rating": overall_elo,
        "fixed_pool_elo": fixed_pool_elo,
        "self_play_elo": self_play_elo,
        "fixed_pool_winrate": fixed_winrate,
        "self_play_winrate": self_play_winrate,
        "side0_winrate": side0_winrate,
        "side1_winrate": side1_winrate,
        "fixed_pool_wins": fixed_stats.wins,
        "fixed_pool_losses": fixed_stats.losses,
        "self_play_wins": self_play_stats.wins,
        "self_play_losses": self_play_stats.losses,
        "fixed_matchups": fixed_matchups,
        "self_play_matchups": self_play_matchups,
        "self_play_elites_used": len(usable_elites),
        "opponents": [spec.name for spec in pool],
        "eval_mode": "battle_track",
        "n_active": eval_cfg.n_active,
        "max_team_size": eval_cfg.max_team_size,
        "max_pkm_moves": eval_cfg.max_pkm_moves,
        "starting_elo": starting_elo,
        "fixed_pool_weight": eval_cfg.fixed_pool_weight,
        "self_play_weight": eval_cfg.self_play_weight,
        "elo_component": elo_component,
        "raw_winrate_component": raw_winrate_component,
        "side_balance_component": side_balance_component,
        "matchup_stability_component": matchup_stability_component,
    }
    for name, stats in per_opponent.items():
        metadata[f"vs_{name}"] = stats.winrate()
        metadata[f"vs_{name}_wins"] = stats.wins
        metadata[f"vs_{name}_losses"] = stats.losses

    return BattleEvaluation(
        battle_winrate=battle_winrate,
        fitness=fitness,
        wins=total_stats.wins,
        losses=total_stats.losses,
        draws=total_stats.draws,
        metadata=metadata,
    )


def merge_battle_evaluations(base: BattleEvaluation, extra: BattleEvaluation) -> BattleEvaluation:
    """Combine two evaluations by aggregating battle counts and continuing Elo."""
    merged_wins = base.wins + extra.wins
    merged_losses = base.losses + extra.losses
    merged_draws = base.draws + extra.draws
    decided = merged_wins + merged_losses
    battle_winrate = merged_wins / decided if decided else 0.0

    fixed_wins = base.metadata.get("fixed_pool_wins", 0) + extra.metadata.get("fixed_pool_wins", 0)
    fixed_losses = base.metadata.get("fixed_pool_losses", 0) + extra.metadata.get("fixed_pool_losses", 0)
    self_wins = base.metadata.get("self_play_wins", 0) + extra.metadata.get("self_play_wins", 0)
    self_losses = base.metadata.get("self_play_losses", 0) + extra.metadata.get("self_play_losses", 0)

    fixed_decided = fixed_wins + fixed_losses
    self_decided = self_wins + self_losses
    fixed_pool_winrate = fixed_wins / fixed_decided if fixed_decided else base.metadata.get("fixed_pool_winrate", 0.0)
    self_play_winrate = self_wins / self_decided if self_decided else base.metadata.get("self_play_winrate", 0.0)

    overall_elo = extra.metadata.get("elo_rating", base.metadata.get("elo_rating", INITIAL_CANDIDATE_ELO))
    fixed_pool_elo = extra.metadata.get("fixed_pool_elo", base.metadata.get("fixed_pool_elo", INITIAL_CANDIDATE_ELO))
    self_play_elo = extra.metadata.get("self_play_elo", base.metadata.get("self_play_elo", overall_elo))

    has_self_play = (base.metadata.get("self_play_matchups", 0) + extra.metadata.get("self_play_matchups", 0)) > 0
    eval_cfg = BattleEvalConfig(
        fixed_pool_weight=base.metadata.get("fixed_pool_weight", DEFAULT_BATTLE_EVAL_CONFIG.fixed_pool_weight),
        self_play_weight=base.metadata.get("self_play_weight", DEFAULT_BATTLE_EVAL_CONFIG.self_play_weight),
    )

    metadata = {}
    metadata.update(dict(base.metadata))
    metadata.update(dict(extra.metadata))

    # 추가
    elo_component = _elo_fitness(
        fixed_pool_elo,
        overall_elo,
        eval_cfg,
        has_self_play,
    )

    raw_winrate_component = battle_winrate

    side0_winrate = metadata.get("side0_winrate", 0.5)
    side1_winrate = metadata.get("side1_winrate", 0.5)

    side_balance_component = 1.0 - abs(
        side0_winrate - side1_winrate
    )

    matchup_values = []

    for key, value in metadata.items():
        if key.startswith("vs_") and not key.endswith("_wins") and not key.endswith("_losses"):
            matchup_values.append(float(value))

    if len(matchup_values) >= 2:
        matchup_std = float(np.std(matchup_values))
        matchup_stability_component = max(0.0, 1.0 - matchup_std)
    else:
        matchup_stability_component = 1.0

    strong_opponent_component = (
    0.45 * metadata.get("vs_JJJ", 0.0)
    + 0.30 * metadata.get("vs_Caaaden", 0.0)
    + 0.30 * metadata.get("vs_Jin", 0.0)
    + 0.10 * metadata.get("vs_Leon", 0.0)
    )

    fitness = (
        0.40 * elo_component
        + 0.25 * strong_opponent_component
        + 0.15 * raw_winrate_component
        + 0.10 * side_balance_component
        + 0.10 * matchup_stability_component
    )

    metadata = dict(base.metadata)
    metadata.update(extra.metadata)
    metadata.update(
        {
            "wins": merged_wins,
            "losses": merged_losses,
            "draws": merged_draws,
            "battle_winrate": battle_winrate,
            "fitness": fitness,
            "elo_rating": overall_elo,
            "fixed_pool_elo": fixed_pool_elo,
            "self_play_elo": self_play_elo,
            "fixed_pool_winrate": fixed_pool_winrate,
            "self_play_winrate": self_play_winrate,
            "fixed_pool_wins": fixed_wins,
            "fixed_pool_losses": fixed_losses,
            "self_play_wins": self_wins,
            "self_play_losses": self_losses,
            "num_matches": base.metadata.get("num_matches", 0) + extra.metadata.get("num_matches", 0),
            "reeval_performed": True,
            "reeval_matches": extra.metadata.get("num_matches", 0),
            "pre_reeval_fitness": base.metadata.get("fitness", base.fitness),
            "post_reeval_fitness": fitness,
        }
    )

    return BattleEvaluation(
        battle_winrate=battle_winrate,
        fitness=fitness,
        wins=merged_wins,
        losses=merged_losses,
        draws=merged_draws,
        metadata=metadata,
    )


def evaluate_config(
    cfg: HeuristicConfig,
    seed: int,
    num_matches: int,
    self_play_elites: Optional[Sequence[HeuristicConfig]] = None,
) -> float:
    """Return aggregated Elo-based fitness for a config."""
    return evaluate_config_battle(
        cfg,
        seed=seed,
        num_matches=num_matches,
        self_play_elites=self_play_elites,
    ).fitness


# Architecture:
# - Fixed pool opponents carry prior Elo strengths; each battle updates candidate Elo locally.
# - Fitness = normalized Elo (winrate kept in metadata for analysis).
# - merge_battle_evaluations() aggregates noisy early scores with additional late checks.
#
# Elite re-evaluation + Elo rationale:
# Noisy short evaluations can promote lucky configs; re-evaluation adds sample size for elites only.
# Elo weights wins against stronger opponents more than farming weaker ones, improving ranking quality.
#
# 현재 구현 한계:
# - championship evaluation 없음
# - opponent Elo priors are static (not learned across GA runs)
# - team build policy 미사용 (랜덤 팀 생성)
