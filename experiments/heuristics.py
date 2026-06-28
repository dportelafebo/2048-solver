"""Shared 2048 board features and evaluators."""

from __future__ import annotations

from functools import lru_cache
import math
from typing import Sequence

from game2048 import Board, CELLS, SIZE, empty_cells, max_tile


SNAKE_PATHS = (
    (0, 1, 2, 3, 7, 6, 5, 4, 8, 9, 10, 11, 15, 14, 13, 12),
    (3, 2, 1, 0, 4, 5, 6, 7, 11, 10, 9, 8, 12, 13, 14, 15),
    (12, 13, 14, 15, 11, 10, 9, 8, 4, 5, 6, 7, 3, 2, 1, 0),
    (15, 14, 13, 12, 8, 9, 10, 11, 7, 6, 5, 4, 0, 1, 2, 3),
    (0, 4, 8, 12, 13, 9, 5, 1, 2, 6, 10, 14, 15, 11, 7, 3),
    (12, 8, 4, 0, 1, 5, 9, 13, 14, 10, 6, 2, 3, 7, 11, 15),
    (3, 7, 11, 15, 14, 10, 6, 2, 1, 5, 9, 13, 12, 8, 4, 0),
    (15, 11, 7, 3, 2, 6, 10, 14, 13, 9, 5, 1, 0, 4, 8, 12),
)
SNAKE_WEIGHTS = tuple(2 ** power for power in range(16, 0, -1))


def tile_exp(value: int) -> int:
    return 0 if value <= 0 else int(math.log2(value))


@lru_cache(maxsize=500_000)
def exponent_board(board: Board) -> tuple[int, ...]:
    return tuple(tile_exp(value) for value in board)


def empty_count(board: Sequence[int]) -> int:
    return len(empty_cells(board))


def merge_potential(board: Sequence[int]) -> int:
    merges = 0
    for idx, value in enumerate(board):
        if value == 0:
            continue
        row, col = divmod(idx, SIZE)
        if col + 1 < SIZE and board[idx + 1] == value:
            merges += 1
        if row + 1 < SIZE and board[idx + SIZE] == value:
            merges += 1
    return merges


def smoothness(board: Sequence[int]) -> float:
    penalty = 0.0
    exps = exponent_board(board)
    for idx, exp in enumerate(exps):
        if exp == 0:
            continue
        row, col = divmod(idx, SIZE)
        if col + 1 < SIZE and exps[idx + 1]:
            penalty -= abs(exp - exps[idx + 1])
        if row + 1 < SIZE and exps[idx + SIZE]:
            penalty -= abs(exp - exps[idx + SIZE])
    return penalty


def _line_monotonicity(values: Sequence[int]) -> float:
    exps = [tile_exp(value) for value in values]
    increasing = 0.0
    decreasing = 0.0
    for left, right in zip(exps, exps[1:]):
        diff = left - right
        if diff > 0:
            decreasing += diff
        else:
            increasing -= diff
    return -min(increasing, decreasing)


def monotonicity(board: Sequence[int]) -> float:
    score = 0.0
    for line in range(SIZE):
        row = [board[line * SIZE + col] for col in range(SIZE)]
        col = [board[row_idx * SIZE + line] for row_idx in range(SIZE)]
        score += _line_monotonicity(row) + _line_monotonicity(col)
    return score


def corner_bonus(board: Sequence[int]) -> float:
    highest = max_tile(board)
    if highest == 0:
        return 0.0
    return 1.0 if highest in (board[0], board[SIZE - 1], board[CELLS - SIZE], board[CELLS - 1]) else 0.0


def snake_score(board: Sequence[int]) -> float:
    return max(sum(board[index] * weight for index, weight in zip(path, SNAKE_WEIGHTS)) for path in SNAKE_PATHS)


def board_features(board: Board) -> dict[str, float]:
    return {
        "empty": float(empty_count(board)),
        "smoothness": smoothness(board),
        "monotonicity": monotonicity(board),
        "corner": corner_bonus(board),
        "merges": float(merge_potential(board)),
        "snake": snake_score(board),
        "max_exp": float(tile_exp(max_tile(board))),
    }


@lru_cache(maxsize=500_000)
def heuristic(board: Board) -> float:
    features = board_features(board)
    return (
        features["empty"] * 1_000_000.0
        + features["smoothness"] * 100_000.0
        + features["monotonicity"] * 10_000.0
        + features["corner"] * 20_000_000.0
        + features["merges"] * 500_000.0
        + features["snake"] * 1.0
        + features["max_exp"] * 100_000.0
    )


def ranked_boards(boards: Sequence[Board], limit: int) -> list[Board]:
    return sorted(boards, key=heuristic, reverse=True)[:limit]
