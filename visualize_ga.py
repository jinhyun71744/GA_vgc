from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt


def load_history(input_dir: str | Path) -> List[Dict[str, Any]]:
    base = Path(input_dir)
    json_path = base / "history.json"
    csv_path = base / "history.csv"

    if json_path.exists():
        with open(json_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return list(payload.get("history", []))

    if csv_path.exists():
        with open(csv_path, "r", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            rows: List[Dict[str, Any]] = []
            for row in reader:
                rows.append(
                    {
                        "generation": int(row["generation"]),
                        "best_fitness": float(row["best_fitness"]),
                        "avg_fitness": float(row["avg_fitness"]),
                        "median_fitness": float(row["median_fitness"]),
                        "mutation_sigma": float(row["mutation_sigma"]),
                        "best_config_path": row["best_config_path"],
                        "best_winrate": float(row["best_winrate"]),
                        "fixed_pool_winrate": float(row.get("fixed_pool_winrate", 0.0)),
                        "self_play_winrate": float(row.get("self_play_winrate", 0.0)),
                        "side0_winrate": float(row.get("side0_winrate", 0.0)),
                        "side1_winrate": float(row.get("side1_winrate", 0.0)),
                        "num_matches_used": int(row.get("num_matches_used", 0)),
                        "best_elo": float(row.get("best_elo", 0.0)),
                        "fixed_pool_elo": float(row.get("fixed_pool_elo", 0.0)),
                        "self_play_elo": float(row.get("self_play_elo", 0.0)),
                        "elite_reeval_delta": float(row.get("elite_reeval_delta", 0.0)),
                    }
                )
            return rows

    raise FileNotFoundError(f"No history.json or history.csv found in {base}")


def _series(history: List[Dict[str, Any]], key: str) -> List[float]:
    return [float(item[key]) for item in history]


def _generations(history: List[Dict[str, Any]]) -> List[int]:
    return [int(item["generation"]) for item in history]


def plot_line(generations: List[int], values: List[float], title: str, y_label: str, output_path: Path) -> None:
    plt.figure(figsize=(10, 6))
    plt.plot(generations, values)
    plt.title(title)
    plt.xlabel("generation")
    plt.ylabel(y_label)
    plt.grid(True)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path)
    plt.close()


def generate_plots(input_dir: str | Path) -> None:
    history = load_history(input_dir)
    if not history:
        return

    base = Path(input_dir)
    plots_dir = base / "plots"
    gens = _generations(history)

    plot_line(gens, _series(history, "best_fitness"), "Best Fitness by Generation", "best fitness", plots_dir / "best_fitness.png")
    plot_line(gens, _series(history, "avg_fitness"), "Average Fitness by Generation", "avg fitness", plots_dir / "avg_fitness.png")
    plot_line(gens, _series(history, "best_winrate"), "Best Winrate by Generation", "best winrate", plots_dir / "best_winrate.png")
    plot_line(gens, _series(history, "mutation_sigma"), "Mutation Sigma by Generation", "sigma scale", plots_dir / "mutation_sigma.png")

    if "fixed_pool_winrate" in history[0]:
        plot_line(
            gens,
            _series(history, "fixed_pool_winrate"),
            "Fixed Pool Winrate by Generation",
            "fixed pool winrate",
            plots_dir / "fixed_pool_winrate.png",
        )
    if "self_play_winrate" in history[0]:
        plot_line(
            gens,
            _series(history, "self_play_winrate"),
            "Self-Play Winrate by Generation",
            "self-play winrate",
            plots_dir / "self_play_winrate.png",
        )
    if "num_matches_used" in history[0]:
        plot_line(
            gens,
            [float(item["num_matches_used"]) for item in history],
            "Evaluation Match Schedule by Generation",
            "matches used",
            plots_dir / "num_matches_schedule.png",
        )
    if "best_elo" in history[0]:
        plot_line(gens, _series(history, "best_elo"), "Best Elo by Generation", "elo rating", plots_dir / "elo_rating.png")
    if "fixed_pool_elo" in history[0]:
        plot_line(
            gens,
            _series(history, "fixed_pool_elo"),
            "Fixed Pool Elo by Generation",
            "fixed pool elo",
            plots_dir / "fixed_pool_elo.png",
        )
    if "self_play_elo" in history[0]:
        plot_line(
            gens,
            _series(history, "self_play_elo"),
            "Self-Play Elo by Generation",
            "self-play elo",
            plots_dir / "self_play_elo.png",
        )
    if "elite_reeval_delta" in history[0]:
        plot_line(
            gens,
            _series(history, "elite_reeval_delta"),
            "Elite Re-evaluation Fitness Correction",
            "fitness correction magnitude",
            plots_dir / "elite_recheck_delta.png",
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Experiment directory containing history.json or history.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    generate_plots(args.input)


if __name__ == "__main__":
    main()
