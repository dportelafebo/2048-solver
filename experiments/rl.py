"""Lightweight n-tuple TD learning for 2048 afterstate evaluation."""

from __future__ import annotations

from array import array
from dataclasses import dataclass, field
import json
import math
import pickle
import random
from pathlib import Path
from typing import Iterable

try:
    from tqdm import tqdm
except ImportError:  # Keep the solver runnable with only the standard library.
    tqdm = None

from game2048 import Board, GameState, add_random_tile, game_over, legal_moves, max_tile, move, new_board
from heuristics import exponent_board, heuristic


DEFAULT_PATTERNS: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3),
    (4, 5, 6, 7),
    (8, 9, 10, 11),
    (12, 13, 14, 15),
    (0, 4, 8, 12),
    (1, 5, 9, 13),
    (2, 6, 10, 14),
    (3, 7, 11, 15),
    (0, 1, 4, 5),
    (2, 3, 6, 7),
    (8, 9, 12, 13),
    (10, 11, 14, 15),
    (0, 1, 2, 3),
    (3, 2, 1, 0),
    (12, 13, 14, 15),
    (15, 14, 13, 12),
    (0, 4, 8, 12),
    (12, 8, 4, 0),
    (3, 7, 11, 15),
    (15, 11, 7, 3),
)
EXP_BASE = 16


@dataclass
class NTupleApproximator:
    patterns: tuple[tuple[int, ...], ...] = DEFAULT_PATTERNS
    tables: list[array] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.tables:
            self.tables = [array("d", [0.0]) * (EXP_BASE ** len(pattern)) for pattern in self.patterns]

    def indices(self, board: Board) -> list[int]:
        exps = exponent_board(board)
        indices: list[int] = []
        for pattern in self.patterns:
            index = 0
            for cell in pattern:
                index = index * EXP_BASE + min(exps[cell], EXP_BASE - 1)
            indices.append(index)
        return indices

    def value(self, board: Board) -> float:
        return sum(table[index] for table, index in zip(self.tables, self.indices(board)))

    def update(self, board: Board, target: float, alpha: float) -> float:
        indices = self.indices(board)
        current = sum(table[index] for table, index in zip(self.tables, indices))
        error = target - current
        step = alpha * error / max(1, len(indices))
        for table, index in zip(self.tables, indices):
            table[index] += step
        return error

    def save(self, path: str | Path) -> None:
        path = Path(path)
        if path.suffix == ".pkl":
            with path.open("wb") as handle:
                pickle.dump({"patterns": self.patterns, "tables": self.tables}, handle, protocol=pickle.HIGHEST_PROTOCOL)
            return
        payload = {
            "patterns": [list(pattern) for pattern in self.patterns],
            "tables": [list(table) for table in self.tables],
        }
        path.write_text(json.dumps(payload))

    @classmethod
    def load(cls, path: str | Path) -> "NTupleApproximator":
        path = Path(path)
        if path.suffix == ".pkl":
            with path.open("rb") as handle:
                payload = pickle.load(handle)
            patterns = tuple(tuple(int(index) for index in pattern) for pattern in payload["patterns"])
            tables = [array("d", table) for table in payload["tables"]]
            return cls(patterns=patterns, tables=tables)
        payload = json.loads(path.read_text())
        patterns = tuple(tuple(int(index) for index in pattern) for pattern in payload["patterns"])
        if "tables" in payload:
            tables = [array("d", table) for table in payload["tables"]]
            return cls(patterns=patterns, tables=tables)
        approximator = cls(patterns=patterns)
        for key, value in payload.get("weights", {}).items():
            parts = tuple(int(part) for part in str(key).split(";"))
            for pattern_index, pattern in enumerate(patterns):
                if len(parts) == len(pattern):
                    index = 0
                    for part in parts:
                        index = index * EXP_BASE + min(part, EXP_BASE - 1)
                    approximator.tables[pattern_index][index] = float(value)
                    break
        return approximator


def choose_afterstate(
    board: Board,
    approximator: NTupleApproximator,
    rng: random.Random,
    epsilon: float = 0.0,
    heuristic_weight: float = 0.01,
) -> tuple[str, Board, int] | None:
    moves = legal_moves(board)
    if not moves:
        return None
    if epsilon > 0.0 and rng.random() < epsilon:
        direction, result = rng.choice(moves)
        return direction, result.board, result.gain
    best: tuple[str, Board, int] | None = None
    best_value = -math.inf
    for direction, result in moves:
        # The static heuristic breaks ties and gives untrained weights a sane policy.
        value = result.gain + approximator.value(result.board) + heuristic(result.board) * heuristic_weight
        if value > best_value:
            best_value = value
            best = (direction, result.board, result.gain)
    return best


def train(
    episodes: int,
    seed: int = 1,
    alpha: float = 0.01,
    epsilon: float = 0.1,
    epsilon_final: float = 0.02,
    existing: NTupleApproximator | None = None,
) -> tuple[NTupleApproximator, dict[str, float]]:
    approximator = existing or NTupleApproximator()
    rng = random.Random(seed)
    scores: list[int] = []
    max_tiles: list[int] = []

    episode_iterable: Iterable[int] = range(max(0, episodes))
    if tqdm is not None and episodes > 0:
        episode_iterable = tqdm(episode_iterable, total=episodes, desc="Training RL", unit="episode", mininterval=1.0)

    for episode in episode_iterable:
        progress = episode / max(1, episodes - 1)
        eps = epsilon + (epsilon_final - epsilon) * progress
        state = GameState(new_board(rng))
        while True:
            choice = choose_afterstate(state.board, approximator, rng, eps, heuristic_weight=0.0)
            if choice is None:
                break
            _, afterstate, gain = choice
            state.score += gain
            state.moves += 1
            state.board = add_random_tile(afterstate, rng)

            if game_over(state.board):
                approximator.update(afterstate, 0.0, alpha)
                break

            next_choice = choose_afterstate(state.board, approximator, rng, 0.0, heuristic_weight=0.0)
            target = 0.0 if next_choice is None else next_choice[2] + approximator.value(next_choice[1])
            approximator.update(afterstate, target, alpha)

        scores.append(state.score)
        max_tiles.append(max_tile(state.board))

    stats = {
        "episodes": float(episodes),
        "avg_score": sum(scores) / len(scores) if scores else 0.0,
        "best_score": float(max(scores) if scores else 0),
        "avg_max_tile": sum(max_tiles) / len(max_tiles) if max_tiles else 0.0,
        "weights": float(sum(len(table) for table in approximator.tables)),
    }
    return approximator, stats


def evaluate_policy(board: Board, approximator: NTupleApproximator, rng: random.Random | None = None) -> str | None:
    choice = choose_afterstate(board, approximator, rng or random.Random(0), epsilon=0.0)
    return None if choice is None else choice[0]


def load_or_new(path: str | Path | None) -> NTupleApproximator:
    if path and Path(path).exists():
        return NTupleApproximator.load(path)
    return NTupleApproximator()
