from __future__ import annotations

import argparse
import csv
import json
import math
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Any, Callable, Dict, List, Optional, Sequence

import sys

ROOT = Path(__file__).resolve().parent
SUBMISSION_DIR = ROOT / "jinSubmission_copy"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SUBMISSION_DIR) not in sys.path:
    sys.path.insert(0, str(SUBMISSION_DIR))

from jinSubmission_copy.config import (  # type: ignore
    HeuristicConfig,
    WeightSpace,
    default_weight_space,
    load_heuristic_config,
    save_json,
)

from evaluator import (
    BattleEvalConfig,
    BattleEvaluation,
    evaluate_config_battle,
    merge_battle_evaluations,
)
from elo_rating import INITIAL_CANDIDATE_ELO
from visualize_ga import generate_plots


@dataclass(frozen=True)
class GARunConfig:
    population: int = 12
    generations: int = 20
    elite_fraction: float = 0.3
    tournament_k: int = 3
    mutation_rate: float = 0.6
    crossover_rate: float = 0.3
    seed: int = 1337
    workers: int = 4
    output_dir: str = "experiments/ga_run"
    num_matches: int = 12
    base_config_path: Optional[str] = None
    fixed_pool_weight: float = 0.7
    self_play_weight: float = 0.3
    self_play_elite_count: int = 3
    dynamic_eval_enabled: bool = True
    early_num_matches: int = 4
    mid_num_matches: int = 8
    late_num_matches: int = 16
    early_phase_ratio: float = 0.3
    mid_phase_ratio: float = 0.7
    elite_reeval_enabled: bool = True
    elite_reeval_count: int = 3
    elite_reeval_matches: int = 24
    elite_reeval_min_progress: float = 0.5
    mutation_param_ratio: float = 0.3


@dataclass
class GAIndividual:
    config: HeuristicConfig
    fitness: float = float("-inf")
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EvaluationResult:
    fitness: float
    battle_winrate: float
    championship_score: float
    stability_score: float
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GenerationRecord:
    generation: int
    best_fitness: float
    avg_fitness: float
    median_fitness: float
    mutation_sigma: float
    best_config_path: str
    best_winrate: float
    fixed_pool_winrate: float = 0.0
    self_play_winrate: float = 0.0
    side0_winrate: float = 0.0
    side1_winrate: float = 0.0
    num_matches_used: int = 0
    best_elo: float = 0.0
    fixed_pool_elo: float = 0.0
    self_play_elo: float = 0.0
    elite_reeval_delta: float = 0.0
    mutation_ratio: float = 0.0


def _battle_eval_config_from_run(cfg: GARunConfig) -> BattleEvalConfig:
    return BattleEvalConfig(
        fixed_pool_weight=cfg.fixed_pool_weight,
        self_play_weight=cfg.self_play_weight,
    )


def _battle_evaluation_to_result(battle_eval) -> EvaluationResult:
    """Map battle-track output to GA fitness (fixed pool + self-play weighted)."""
    return EvaluationResult(
        fitness=battle_eval.fitness,
        battle_winrate=battle_eval.battle_winrate,
        championship_score=0.0,
        stability_score=0.0,
        metadata=dict(battle_eval.metadata),
    )


class HeuristicGARunner:
    def __init__(
        self,
        run_config: GARunConfig,
        weight_space: Optional[WeightSpace] = None,
        evaluator: Optional[Callable[[HeuristicConfig, int, int], EvaluationResult]] = None,
    ):
        self.cfg = run_config
        self.weight_space = weight_space or default_weight_space()
        self.evaluator = evaluator
        self.rng = random.Random(self.cfg.seed)
        self.base_config = load_heuristic_config(self.cfg.base_config_path)
        self.output_dir = Path(self.cfg.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.plots_dir = self.output_dir / "plots"
        self.plots_dir.mkdir(parents=True, exist_ok=True)
        self.best_config_path = self.output_dir / "best_config.json"
        self.history_path = self.output_dir / "history.json"
        self.history_csv_path = self.output_dir / "history.csv"
        self.summary_path = self.output_dir / "summary.json"
        self.self_play_elites: List[HeuristicConfig] = []
        self.self_play_elite_elos: List[float] = []

    def run(self) -> Dict[str, Any]:
        population = self._initial_population()
        history: List[GenerationRecord] = []
        best_overall: Optional[GAIndividual] = None

        for generation in range(self.cfg.generations):
            evaluated = self._evaluate_population(population, generation)
            evaluated.sort(key=lambda individual: individual.fitness, reverse=True)

            if best_overall is None or evaluated[0].fitness > best_overall.fitness:
                best_overall = GAIndividual(
                    config=evaluated[0].config,
                    fitness=evaluated[0].fitness,
                    metadata=dict(evaluated[0].metadata),
                )
                self._save_best_config(best_overall, generation)

            best_meta = evaluated[0].metadata
            record = GenerationRecord(
                generation=generation,
                best_fitness=evaluated[0].fitness,
                avg_fitness=sum(ind.fitness for ind in evaluated) / max(1, len(evaluated)),
                median_fitness=median(ind.fitness for ind in evaluated),
                mutation_sigma=self._mutation_sigma_for_generation(generation),
                best_config_path=str(self.best_config_path),
                best_winrate=best_meta.get("battle_winrate", 0.0),
                fixed_pool_winrate=best_meta.get("fixed_pool_winrate", 0.0),
                self_play_winrate=best_meta.get("self_play_winrate", 0.0),
                side0_winrate=best_meta.get("side0_winrate", 0.0),
                side1_winrate=best_meta.get("side1_winrate", 0.0),
                num_matches_used=self._num_matches_for_generation(generation),
                best_elo=best_meta.get("elo_rating", INITIAL_CANDIDATE_ELO),
                fixed_pool_elo=best_meta.get("fixed_pool_elo", INITIAL_CANDIDATE_ELO),
                self_play_elo=best_meta.get("self_play_elo", INITIAL_CANDIDATE_ELO),
                elite_reeval_delta=abs(
                    best_meta.get("post_reeval_fitness", best_meta.get("fitness", 0.0))
                    - best_meta.get("pre_reeval_fitness", best_meta.get("fitness", 0.0))
                ),
                mutation_ratio=self._mutation_ratio_for_generation(generation),
            )
            history.append(record)
            self._log_generation(record)

            elite_count = max(1, self.cfg.self_play_elite_count)
            self.self_play_elites = [ind.config for ind in evaluated[:elite_count]]
            self.self_play_elite_elos = [
                float(ind.metadata.get("elo_rating", INITIAL_CANDIDATE_ELO))
                for ind in evaluated[:elite_count]
            ]
            population = self._next_generation(evaluated, generation)

        summary = {
            "run_config": self.cfg.__dict__,
            "best": None if best_overall is None else {
                "fitness": best_overall.fitness,
                "config": best_overall.config.to_dict(),
                "metadata": best_overall.metadata,
                "path": str(self.best_config_path),
            },
            "history": [record.__dict__ for record in history],
        }

        save_json(self.summary_path, summary)
        save_json(self.history_path, {"history": [record.__dict__ for record in history]})
        self._save_history_csv(history)
        generate_plots(self.output_dir)
        return summary

    def _initial_population(self) -> List[GAIndividual]:
        population: List[GAIndividual] = [GAIndividual(config=self.base_config)]
        for idx in range(1, self.cfg.population):
            seed = self.cfg.seed + idx
            local_rng = random.Random(seed)
            if idx < int(self.cfg.population * 0.15):
                config = self.weight_space.randomize(self.base_config, local_rng)
            else:
                config = self.weight_space.mutate(self.base_config, local_rng)
            population.append(GAIndividual(config=config, metadata={"origin": "init", "seed": seed}))
        return population

    def _self_play_elite_payloads(self) -> List[Dict[str, Any]]:
        return [elite.to_dict() for elite in self.self_play_elites]

    def _generation_progress(self, generation: int) -> float:
        if self.cfg.generations <= 1:
            return 0.0
        return generation / max(1, self.cfg.generations - 1)

    def _should_reeval_elites(self, generation: int) -> bool:
        if not self.cfg.elite_reeval_enabled:
            return False
        return self._generation_progress(generation) >= self.cfg.elite_reeval_min_progress

    def _battle_eval_from_individual(self, individual: GAIndividual) -> BattleEvaluation:
        meta = individual.metadata
        return BattleEvaluation(
            battle_winrate=float(meta.get("battle_winrate", 0.0)),
            fitness=individual.fitness,
            wins=int(meta.get("wins", 0)),
            losses=int(meta.get("losses", 0)),
            draws=int(meta.get("draws", 0)),
            metadata=dict(meta),
        )

    def _apply_battle_eval(self, individual: GAIndividual, battle_eval: BattleEvaluation) -> None:
        individual.fitness = battle_eval.fitness
        individual.metadata.update(battle_eval.metadata)
        individual.metadata.update(
            {
                "battle_winrate": battle_eval.battle_winrate,
                "fitness": battle_eval.fitness,
            }
        )

    def _reevaluate_top_elites(
        self,
        evaluated: List[GAIndividual],
        generation: int,
        eval_cfg: BattleEvalConfig,
        elite_payloads: List[Dict[str, Any]],
        elite_elos: List[float],
    ) -> None:
        count = min(self.cfg.elite_reeval_count, len(evaluated))
        for idx in range(count):
            individual = evaluated[idx]
            base_eval = self._battle_eval_from_individual(individual)
            pre_fitness = individual.fitness
            eval_seed = self.cfg.seed + generation * 1000 + idx
            elites = [HeuristicConfig.from_dict(payload) for payload in elite_payloads]
            extra_eval = evaluate_config_battle(
                individual.config,
                seed=eval_seed,
                num_matches=self.cfg.elite_reeval_matches,
                eval_cfg=eval_cfg,
                self_play_elites=elites,
                starting_elo=float(individual.metadata.get("elo_rating", INITIAL_CANDIDATE_ELO)),
                seed_offset=50_000,
                self_play_elite_elos=elite_elos,
            )
            merged = merge_battle_evaluations(base_eval, extra_eval)
            merged.metadata["pre_reeval_fitness"] = pre_fitness
            merged.metadata["post_reeval_fitness"] = merged.fitness
            merged.metadata["reeval_performed"] = True
            merged.metadata["reeval_matches"] = self.cfg.elite_reeval_matches
            self._apply_battle_eval(individual, merged)

    def _num_matches_for_generation(self, generation: int) -> int:
        if not self.cfg.dynamic_eval_enabled:
            return self.cfg.num_matches

        if self.cfg.generations <= 1:
            return self.cfg.early_num_matches

        progress = generation / max(1, self.cfg.generations - 1)
        if progress < self.cfg.early_phase_ratio:
            return self.cfg.early_num_matches
        if progress < self.cfg.mid_phase_ratio:
            return self.cfg.mid_num_matches
        return self.cfg.late_num_matches

    def _evaluate_population(self, population: Sequence[GAIndividual], generation: int) -> List[GAIndividual]:
        results: List[GAIndividual] = [GAIndividual(config=ind.config, metadata=dict(ind.metadata)) for ind in population]
        eval_cfg = _battle_eval_config_from_run(self.cfg)
        elite_payloads = self._self_play_elite_payloads()
        num_matches = self._num_matches_for_generation(generation)
        elite_elos = list(self.self_play_elite_elos)
        if self.cfg.workers <= 1:
            for idx, individual in enumerate(results):
                evaluation = self._evaluate_single(
                    individual.config,
                    generation=generation,
                    index=idx,
                    num_matches=num_matches,
                    eval_cfg=eval_cfg,
                    elite_payloads=elite_payloads,
                    elite_elos=elite_elos,
                )
                individual.fitness = evaluation.fitness
                individual.metadata.update(evaluation.metadata)
                individual.metadata.update(
                    {
                        "battle_winrate": evaluation.battle_winrate,
                        "championship_score": evaluation.championship_score,
                        "stability_score": evaluation.stability_score,
                    }
                )
        else:
            with ProcessPoolExecutor(max_workers=self.cfg.workers) as executor:
                future_map = {
                    executor.submit(
                        _evaluate_config_worker,
                        individual.config.to_dict(),
                        self.cfg.seed,
                        generation,
                        idx,
                        num_matches,
                        elite_payloads,
                        elite_elos,
                        eval_cfg.fixed_pool_weight,
                        eval_cfg.self_play_weight,
                    ): idx
                    for idx, individual in enumerate(results)
                }
                for future in as_completed(future_map):
                    idx = future_map[future]
                    evaluation = future.result()
                    individual = results[idx]
                    individual.fitness = evaluation.fitness
                    individual.metadata.update(evaluation.metadata)
                    individual.metadata.update(
                        {
                            "battle_winrate": evaluation.battle_winrate,
                            "championship_score": evaluation.championship_score,
                            "stability_score": evaluation.stability_score,
                        }
                    )

        results.sort(key=lambda individual: individual.fitness, reverse=True)
        if self._should_reeval_elites(generation):
            self._reevaluate_top_elites(results, generation, eval_cfg, elite_payloads, elite_elos)
            results.sort(key=lambda individual: individual.fitness, reverse=True)
        return results

    def _evaluate_single(
        self,
        cfg: HeuristicConfig,
        generation: int,
        index: int,
        num_matches: int,
        eval_cfg: Optional[BattleEvalConfig] = None,
        elite_payloads: Optional[List[Dict[str, Any]]] = None,
        elite_elos: Optional[List[float]] = None,
        starting_elo: float = INITIAL_CANDIDATE_ELO,
        seed_offset: int = 0,
    ) -> EvaluationResult:
        eval_seed = self.cfg.seed + generation * 1000 + index
        if self.evaluator is not None:
            return self.evaluator(cfg, eval_seed, num_matches)
        battle_cfg = eval_cfg or _battle_eval_config_from_run(self.cfg)
        elites = [HeuristicConfig.from_dict(payload) for payload in (elite_payloads or self._self_play_elite_payloads())]
        battle_eval = evaluate_config_battle(
            cfg,
            seed=eval_seed,
            num_matches=num_matches,
            eval_cfg=battle_cfg,
            self_play_elites=elites,
            starting_elo=starting_elo,
            seed_offset=seed_offset,
            self_play_elite_elos=elite_elos or self.self_play_elite_elos,
        )
        return _battle_evaluation_to_result(battle_eval)

    def _next_generation(self, evaluated: Sequence[GAIndividual], generation: int) -> List[GAIndividual]:
        elite_count = max(1, int(round(self.cfg.population * self.cfg.elite_fraction)))
        elites = [GAIndividual(config=ind.config, fitness=ind.fitness, metadata=dict(ind.metadata)) for ind in evaluated[:elite_count]]

        next_population: List[GAIndividual] = elites[:]
        while len(next_population) < self.cfg.population:
            parent_a = self._tournament_select(evaluated)
            child_config = parent_a.config

            if self.rng.random() < self.cfg.crossover_rate:
                parent_b = self._tournament_select(evaluated)
                child_config = self.weight_space.crossover(parent_a.config, parent_b.config, self.rng)

            if self.rng.random() < self.cfg.mutation_rate:
                sigma_scale = self._mutation_sigma_for_generation(generation)
                child_config = self._adaptive_mutate(child_config, sigma_scale, generation)

            child_config = self._quantize_config(child_config)
            next_population.append(
                GAIndividual(
                    config=child_config,
                    metadata={
                        "parent_fitness": parent_a.fitness,
                        "generation": generation + 1,
                    },
                )
            )

        return next_population[: self.cfg.population]

    def _adaptive_mutate(self, cfg: HeuristicConfig, sigma_scale: float, generation: int) -> HeuristicConfig:
        updates: Dict[str, float] = {}
        mutation_ratio = self._mutation_ratio_for_generation(generation)
        for spec in self.weight_space.specs:
            if self.rng.random() > mutation_ratio:
                continue

            value = cfg.get_value(spec.path)
            scaled_sigma = spec.sigma * sigma_scale
            if spec.scale == "log":
                value = _mutate_log(value, scaled_sigma, self.rng)
            else:
                value = _mutate_linear(value, scaled_sigma, self.rng)
            value = max(spec.low, min(spec.high, value))
            value = self._quantize_path(spec.path, value)
            updates[spec.path] = value
        return cfg.with_updates(updates)

    def _quantize_config(self, cfg: HeuristicConfig) -> HeuristicConfig:
        updates = {spec.path: self._quantize_path(spec.path, cfg.get_value(spec.path)) for spec in self.weight_space.specs}
        return cfg.with_updates(updates)

    def _quantize_path(self, path: str, value: float) -> float:
        from jinSubmission_copy.config import quantize_weight  # local import keeps submission dependency lightweight

        return quantize_weight(path, value)

    def _mutation_sigma_for_generation(self, generation: int) -> float:
        if self.cfg.generations <= 1:
            return 1.0
        progress = generation / max(1, self.cfg.generations - 1)
        return max(0.08, math.exp(-2.5 * progress))
    
    def _mutation_ratio_for_generation(self, generation: int) -> float:
        if self.cfg.generations <= 1:
            return self.cfg.mutation_param_ratio

        progress = generation / max(1, self.cfg.generations - 1)

        start_ratio = self.cfg.mutation_param_ratio
        end_ratio = 0.10

        return max(
            end_ratio,
            start_ratio - (start_ratio - end_ratio) * progress
        )

    def _tournament_select(self, population: Sequence[GAIndividual]) -> GAIndividual:
        contenders = self.rng.sample(list(population), k=min(self.cfg.tournament_k, len(population)))
        return max(contenders, key=lambda individual: individual.fitness)

    def _save_best_config(self, best: GAIndividual, generation: int) -> None:
        payload = {
            "generation": generation,
            "fitness": best.fitness,
            "metadata": best.metadata,
            "config": best.config.to_dict(),
        }
        save_json(self.best_config_path, payload)

    def _save_history_csv(self, history: Sequence[GenerationRecord]) -> None:
        with open(self.history_csv_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "generation",
                    "best_fitness",
                    "avg_fitness",
                    "median_fitness",
                    "mutation_sigma",
                    "mutation_ratio",
                    "best_config_path",
                    "best_winrate",
                    "fixed_pool_winrate",
                    "self_play_winrate",
                    "side0_winrate",
                    "side1_winrate",
                    "num_matches_used",
                    "best_elo",
                    "fixed_pool_elo",
                    "self_play_elo",
                    "elite_reeval_delta",
                ],
            )
            writer.writeheader()
            for record in history:
                writer.writerow(record.__dict__)

    def _log_generation(self, record: GenerationRecord) -> None:
        print(f"[Gen {record.generation:02d}]")
        print(f"Best Fitness: {record.best_fitness:.3f}")
        print(f"Best Elo: {record.best_elo:.1f}")
        print(f"Avg Fitness: {record.avg_fitness:.3f}")
        print(f"Best WR: {record.best_winrate:.3f}")
        print(f"Fixed Pool WR: {record.fixed_pool_winrate:.3f}")
        print(f"Self-Play WR: {record.self_play_winrate:.3f}")
        print(f"Side0/Side1 WR: {record.side0_winrate:.3f}/{record.side1_winrate:.3f}")
        print(f"Matches Used: {record.num_matches_used}")
        print(f"Sigma Scale: {record.mutation_sigma:.2f}")
        print(f"Mutation Ratio: {record.mutation_ratio:.2f}")


def _evaluate_config_worker(
    config_payload: Dict[str, Any],
    seed: int,
    generation: int,
    index: int,
    num_matches: int,
    self_play_elite_payloads: List[Dict[str, Any]],
    self_play_elite_elos: List[float],
    fixed_pool_weight: float,
    self_play_weight: float,
) -> EvaluationResult:
    cfg = HeuristicConfig.from_dict(config_payload)
    eval_seed = seed + generation * 1000 + index
    elites = [HeuristicConfig.from_dict(payload) for payload in self_play_elite_payloads]
    battle_eval = evaluate_config_battle(
        cfg,
        seed=eval_seed,
        num_matches=num_matches,
        eval_cfg=BattleEvalConfig(
            fixed_pool_weight=fixed_pool_weight,
            self_play_weight=self_play_weight,
        ),
        self_play_elites=elites,
        self_play_elite_elos=self_play_elite_elos,
    )
    return _battle_evaluation_to_result(battle_eval)


def evaluate_config(cfg: HeuristicConfig, seed: int, num_matches: int) -> float:
    """Aggregated battle-track fitness (fixed pool + self-play weighted)."""
    return evaluate_config_battle(cfg, seed=seed, num_matches=num_matches).fitness


def _mutate_linear(value: float, sigma: float, rng: random.Random) -> float:
    return value + rng.gauss(0.0, sigma)


def _mutate_log(value: float, sigma: float, rng: random.Random) -> float:
    safe = max(value, 1e-6)
    return math.exp(math.log(safe) + rng.gauss(0.0, sigma))


def parse_args() -> GARunConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--population", type=int, default=12)
    parser.add_argument("--generations", type=int, default=20)
    parser.add_argument("--elite_fraction", type=float, default=0.3)
    parser.add_argument("--tournament_k", type=int, default=3)
    parser.add_argument("--mutation_rate", type=float, default=0.6)
    parser.add_argument("--crossover_rate", type=float, default=0.3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output_dir", type=str, default="experiments/ga_run")
    parser.add_argument("--num_matches", type=int, default=12)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--fixed_pool_weight", type=float, default=0.7)
    parser.add_argument("--self_play_weight", type=float, default=0.3)
    parser.add_argument("--self_play_elite_count", type=int, default=3)
    parser.add_argument("--no_dynamic_eval", action="store_true", help="Disable generation-based match scheduling")
    parser.add_argument("--early_num_matches", type=int, default=4)
    parser.add_argument("--mid_num_matches", type=int, default=8)
    parser.add_argument("--late_num_matches", type=int, default=16)
    parser.add_argument("--early_phase_ratio", type=float, default=0.3)
    parser.add_argument("--mid_phase_ratio", type=float, default=0.7)
    parser.add_argument("--no_elite_reeval", action="store_true", help="Disable elite re-evaluation")
    parser.add_argument("--elite_reeval_count", type=int, default=3)
    parser.add_argument("--elite_reeval_matches", type=int, default=24)
    parser.add_argument("--elite_reeval_min_progress", type=float, default=0.5)
    parser.add_argument("--mutation_param_ratio", type=float, default=0.3)
    args = parser.parse_args()
    return GARunConfig(
        population=args.population,
        generations=args.generations,
        elite_fraction=args.elite_fraction,
        tournament_k=args.tournament_k,
        mutation_rate=args.mutation_rate,
        crossover_rate=args.crossover_rate,
        seed=args.seed,
        workers=args.workers,
        output_dir=args.output_dir,
        num_matches=args.num_matches,
        base_config_path=args.config,
        fixed_pool_weight=args.fixed_pool_weight,
        self_play_weight=args.self_play_weight,
        self_play_elite_count=args.self_play_elite_count,
        dynamic_eval_enabled=not args.no_dynamic_eval,
        early_num_matches=args.early_num_matches,
        mid_num_matches=args.mid_num_matches,
        late_num_matches=args.late_num_matches,
        early_phase_ratio=args.early_phase_ratio,
        mid_phase_ratio=args.mid_phase_ratio,
        elite_reeval_enabled=not args.no_elite_reeval,
        elite_reeval_count=args.elite_reeval_count,
        elite_reeval_matches=args.elite_reeval_matches,
        elite_reeval_min_progress=args.elite_reeval_min_progress,
        mutation_param_ratio=args.mutation_param_ratio,
    )


def main() -> None:
    run_config = parse_args()
    runner = HeuristicGARunner(run_config)
    summary = runner.run()
    print(json.dumps(summary["best"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

# GA evaluation architecture:
# - Fixed opponent pool + prior-generation elite self-play, side-swap, Elo-based fitness.
# - Dynamic eval scheduling: early few matches → late many matches (generation-level).
# - Elite re-evaluation: top elites get extra battles; results merged (not overwritten).
# - Fitness = normalized Elo with fixed/self-play weighting; winrate kept in metadata.
#
# Elite re-evaluation + Elo rationale:
# Short noisy evaluations can let lucky configs become elites. Re-evaluation adds sample size
# for top candidates in late generations. Elo weights wins vs stronger opponents (e.g. JJJ)
# more than farming weaker ones (e.g. Greedy), yielding more robust ranking than raw winrate.
#
# 현재 구현 한계:
# - championship evaluation 없음
# - opponent Elo priors are static across GA runs
