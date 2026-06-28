"""Command line runner for the local 2048 solver lab."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from dataclasses import asdict, dataclass
import json
import random
import statistics
import time
from pathlib import Path

from game2048 import Board, GameState, format_board, legal_moves, max_tile, move, new_board, add_random_tile
from rl import NTupleApproximator, load_or_new, train
from solvers import BeamSearchSolver, ExpectimaxSolver, GreedySolver, MonteCarloSolver, RLPolicySolver, Solver


@dataclass
class GameResult:
    solver: str
    seed: int
    score: int
    max_tile: int
    moves: int
    elapsed: float
    board: Board
    params: dict[str, int | float | str]


def child_seeds(seed: int, count: int) -> list[int]:
    rng = random.Random(seed)
    return [rng.randrange(2**63) for _ in range(count)]


def play_game(solver: Solver, seed: int) -> GameResult:
    game_rng = random.Random(seed)
    solver_rng = random.Random(seed ^ 0x5DEECE66D)
    state = GameState(new_board(game_rng))
    started = time.perf_counter()
    while legal_moves(state.board):
        direction = solver.choose_move(state.board, solver_rng)
        if direction is None:
            break
        result = move(state.board, direction)
        if not result.changed:
            break
        state.board = add_random_tile(result.board, game_rng)
        state.score += result.gain
        state.moves += 1
    elapsed = time.perf_counter() - started
    return GameResult(
        solver=solver.name,
        seed=seed,
        score=state.score,
        max_tile=max_tile(state.board),
        moves=state.moves,
        elapsed=elapsed,
        board=state.board,
        params=solver.params(),
    )


def summarize(results: list[GameResult]) -> dict[str, object]:
    scores = [result.score for result in results]
    max_tiles = [result.max_tile for result in results]
    moves = [result.moves for result in results]
    elapsed = [result.elapsed for result in results]
    return {
        "solver": results[0].solver if results else "",
        "games": len(results),
        "params": results[0].params if results else {},
        "average_score": statistics.fmean(scores) if scores else 0.0,
        "median_score": statistics.median(scores) if scores else 0.0,
        "best_score": max(scores) if scores else 0,
        "worst_score": min(scores) if scores else 0,
        "stdev_score": statistics.stdev(scores) if len(scores) > 1 else 0.0,
        "average_max_tile": statistics.fmean(max_tiles) if max_tiles else 0.0,
        "max_tile_distribution": dict(sorted(Counter(max_tiles).items())),
        "average_moves": statistics.fmean(moves) if moves else 0.0,
        "elapsed_seconds": sum(elapsed),
        "best_board": list(max(results, key=lambda result: result.score).board) if results else [],
    }


def benchmark(solvers: list[Solver], games: int, seed: int) -> tuple[list[GameResult], list[dict[str, object]]]:
    seeds = child_seeds(seed, games)
    all_results: list[GameResult] = []
    summaries: list[dict[str, object]] = []
    for solver in solvers:
        solver_results = [play_game(solver, game_seed) for game_seed in seeds]
        all_results.extend(solver_results)
        summaries.append(summarize(solver_results))
    summaries.sort(key=lambda item: (float(item["average_score"]), int(item["best_score"]), float(item["average_max_tile"])), reverse=True)
    return all_results, summaries


def write_outputs(out_dir: Path, results: list[GameResult], summaries: list[dict[str, object]]) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.csv"
    summary_path = out_dir / "summary.json"
    boards_path = out_dir / "best_boards.txt"

    with results_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["solver", "seed", "score", "max_tile", "moves", "elapsed", "board", "params"],
        )
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    "solver": result.solver,
                    "seed": result.seed,
                    "score": result.score,
                    "max_tile": result.max_tile,
                    "moves": result.moves,
                    "elapsed": f"{result.elapsed:.6f}",
                    "board": " ".join(str(value) for value in result.board),
                    "params": json.dumps(result.params, sort_keys=True),
                }
            )

    summary_path.write_text(json.dumps({"summaries": summaries}, indent=2, sort_keys=True))

    lines: list[str] = []
    for summary in summaries:
        solver_results = [result for result in results if result.solver == summary["solver"]]
        best = max(solver_results, key=lambda result: result.score)
        lines.append(f"{best.solver} seed={best.seed} score={best.score} max_tile={best.max_tile}\n")
        lines.append(format_board(best.board))
        lines.append("\n")
    boards_path.write_text("\n".join(lines))
    return {"results_csv": str(results_path), "summary_json": str(summary_path), "best_boards": str(boards_path)}


def print_leaderboard(summaries: list[dict[str, object]], paths: dict[str, str] | None = None) -> None:
    print("Rank  Solver        Games  Avg Score  Median  Best   Worst  Stdev  Avg Max  Avg Moves  Time")
    for rank, summary in enumerate(summaries, start=1):
        print(
            f"{rank:<5} {str(summary['solver']):<13} {int(summary['games']):<6} "
            f"{float(summary['average_score']):<10.1f} {float(summary['median_score']):<7.1f} "
            f"{int(summary['best_score']):<6} {int(summary['worst_score']):<6} "
            f"{float(summary['stdev_score']):<6.1f} {float(summary['average_max_tile']):<8.1f} "
            f"{float(summary['average_moves']):<10.1f} {float(summary['elapsed_seconds']):.2f}s"
        )
        print(f"      max tiles: {summary['max_tile_distribution']}")
    if paths:
        print("\nOutputs:")
        for label, path in paths.items():
            print(f"  {label}: {path}")


def make_solver(args: argparse.Namespace, approximator: NTupleApproximator | None = None) -> Solver:
    if args.solver == "greedy":
        return GreedySolver()
    if args.solver == "expectimax":
        return ExpectimaxSolver(depth=args.depth, spawn_limit=args.spawn_limit)
    if args.solver == "beam":
        return BeamSearchSolver(depth=args.depth, width=args.width, spawn_limit=args.spawn_limit)
    if args.solver == "monte-carlo":
        return MonteCarloSolver(rollouts=args.rollouts, horizon=args.horizon, greedy_bias=args.greedy_bias)
    if args.solver == "rl":
        weights = approximator or load_or_new(args.weights)
        return RLPolicySolver(weights)
    raise ValueError(f"unknown solver: {args.solver}")


def command_eval(args: argparse.Namespace) -> None:
    solver = make_solver(args)
    results, summaries = benchmark([solver], args.games, args.seed)
    paths = write_outputs(Path(args.out), results, summaries) if args.out else None
    print_leaderboard(summaries, paths)


def command_train_rl(args: argparse.Namespace) -> None:
    existing = load_or_new(args.weights) if args.weights else None
    approximator, stats = train(
        episodes=args.episodes,
        seed=args.seed,
        alpha=args.alpha,
        epsilon=args.epsilon,
        epsilon_final=args.epsilon_final,
        existing=existing,
    )
    approximator.save(args.out)
    print(json.dumps({"weights_path": args.out, "stats": stats}, indent=2, sort_keys=True))


def auto_solvers(args: argparse.Namespace, approximator: NTupleApproximator) -> list[Solver]:
    return [
        GreedySolver(),
        ExpectimaxSolver(depth=args.depth, spawn_limit=args.spawn_limit),
        BeamSearchSolver(depth=args.beam_depth, width=args.width, spawn_limit=args.beam_spawn_limit),
        MonteCarloSolver(rollouts=args.rollouts, horizon=args.horizon, greedy_bias=args.greedy_bias),
        RLPolicySolver(approximator),
    ]


def command_auto(args: argparse.Namespace) -> None:
    if args.quick:
        args.games = args.games or 2
        args.rl_episodes = args.rl_episodes if args.rl_episodes is not None else 25
        args.depth = args.depth or 2
        args.spawn_limit = args.spawn_limit or 4
        args.beam_depth = args.beam_depth or 2
        args.width = args.width or 4
        args.beam_spawn_limit = args.beam_spawn_limit or 2
        args.rollouts = args.rollouts or 2
        args.horizon = args.horizon or 25
    else:
        args.games = args.games or 20
        args.rl_episodes = args.rl_episodes if args.rl_episodes is not None else 1000
        args.depth = args.depth or 4
        args.spawn_limit = args.spawn_limit or 8
        args.beam_depth = args.beam_depth or 6
        args.width = args.width or 32
        args.beam_spawn_limit = args.beam_spawn_limit or 4
        args.rollouts = args.rollouts or 50
        args.horizon = args.horizon or 200

    out_dir = Path(args.out)
    weights_path = Path(args.weights) if args.weights else out_dir / "rl_weights.json"
    approximator = load_or_new(weights_path)
    rl_stats: dict[str, float] = {"episodes": 0.0, "weights": float(sum(len(table) for table in approximator.tables))}
    if args.rl_episodes > 0:
        approximator, rl_stats = train(
            episodes=args.rl_episodes,
            seed=args.seed,
            alpha=args.alpha,
            epsilon=args.epsilon,
            epsilon_final=args.epsilon_final,
            existing=approximator,
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        approximator.save(weights_path)

    results, summaries = benchmark(auto_solvers(args, approximator), args.games, args.seed)
    paths = write_outputs(out_dir, results, summaries)
    paths["rl_weights"] = str(weights_path)
    summary_path = Path(paths["summary_json"])
    payload = json.loads(summary_path.read_text())
    payload["auto"] = {
        "quick": args.quick,
        "seed": args.seed,
        "games": args.games,
        "rl_training": rl_stats,
        "paths": paths,
    }
    summary_path.write_text(json.dumps(payload, indent=2, sort_keys=True))
    print_leaderboard(summaries, paths)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Local 2048 solver lab")
    subparsers = parser.add_subparsers(dest="command", required=True)

    eval_parser = subparsers.add_parser("eval", help="Evaluate one solver")
    eval_parser.add_argument("--solver", choices=["greedy", "expectimax", "beam", "monte-carlo", "rl"], required=True)
    eval_parser.add_argument("--games", type=int, default=5)
    eval_parser.add_argument("--seed", type=int, default=1)
    eval_parser.add_argument("--out")
    eval_parser.add_argument("--depth", type=int, default=3)
    eval_parser.add_argument("--spawn-limit", type=int, default=8)
    eval_parser.add_argument("--width", type=int, default=8)
    eval_parser.add_argument("--rollouts", type=int, default=10)
    eval_parser.add_argument("--horizon", type=int, default=40)
    eval_parser.add_argument("--greedy-bias", type=float, default=0.75)
    eval_parser.add_argument("--weights")
    eval_parser.set_defaults(func=command_eval)

    train_parser = subparsers.add_parser("train-rl", help="Train n-tuple TD weights")
    train_parser.add_argument("--episodes", type=int, default=1000)
    train_parser.add_argument("--seed", type=int, default=1)
    train_parser.add_argument("--alpha", type=float, default=0.01)
    train_parser.add_argument("--epsilon", type=float, default=0.1)
    train_parser.add_argument("--epsilon-final", type=float, default=0.02)
    train_parser.add_argument("--weights", help="Optional existing weights to continue training")
    train_parser.add_argument("--out", required=True)
    train_parser.set_defaults(func=command_train_rl)

    auto_parser = subparsers.add_parser("auto", help="Train/load RL, evaluate every solver, write reports")
    auto_parser.add_argument("--quick", action="store_true")
    auto_parser.add_argument("--games", type=int)
    auto_parser.add_argument("--seed", type=int, default=1)
    auto_parser.add_argument("--out", default="runs/auto")
    auto_parser.add_argument("--weights")
    auto_parser.add_argument("--rl-episodes", type=int)
    auto_parser.add_argument("--alpha", type=float, default=0.01)
    auto_parser.add_argument("--epsilon", type=float, default=0.1)
    auto_parser.add_argument("--epsilon-final", type=float, default=0.02)
    auto_parser.add_argument("--depth", type=int)
    auto_parser.add_argument("--spawn-limit", type=int)
    auto_parser.add_argument("--beam-depth", type=int)
    auto_parser.add_argument("--width", type=int)
    auto_parser.add_argument("--beam-spawn-limit", type=int)
    auto_parser.add_argument("--rollouts", type=int)
    auto_parser.add_argument("--horizon", type=int)
    auto_parser.add_argument("--greedy-bias", type=float, default=0.75)
    auto_parser.set_defaults(func=command_auto)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
