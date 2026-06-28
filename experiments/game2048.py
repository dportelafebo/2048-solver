"""Reusable 2048 game mechanics for local solver experiments.

Boards are immutable 16-item tuples in row-major order. Move functions return
afterstates without spawning, which lets search and RL solvers reason about
the player's move separately from the random tile placement.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import random
from typing import Iterable, Sequence


Board = tuple[int, ...]
DIRECTIONS = ("up", "right", "down", "left")
SIZE = 4
CELLS = SIZE * SIZE
LINE_INDICES = {
    "left": tuple(tuple(row * SIZE + col for col in range(SIZE)) for row in range(SIZE)),
    "right": tuple(tuple(row * SIZE + col for col in reversed(range(SIZE))) for row in range(SIZE)),
    "up": tuple(tuple(row * SIZE + col for row in range(SIZE)) for col in range(SIZE)),
    "down": tuple(tuple(row * SIZE + col for row in reversed(range(SIZE))) for col in range(SIZE)),
}


@dataclass(frozen=True)
class MoveResult:
    board: Board
    gain: int
    changed: bool


@dataclass
class GameState:
    board: Board
    score: int = 0
    moves: int = 0


@dataclass(frozen=True)
class Spawn:
    board: Board
    probability: float
    cell: int
    tile: int


def new_board(rng: random.Random | None = None) -> Board:
    rng = rng or random.Random()
    board = (0,) * CELLS
    board = add_random_tile(board, rng)
    return add_random_tile(board, rng)


def empty_cells(board: Sequence[int]) -> list[int]:
    return [i for i, value in enumerate(board) if value == 0]


def max_tile(board: Sequence[int]) -> int:
    return max(board) if board else 0


def add_random_tile(board: Board, rng: random.Random) -> Board:
    cells = empty_cells(board)
    if not cells:
        return board
    values = list(board)
    values[rng.choice(cells)] = 4 if rng.random() < 0.1 else 2
    return tuple(values)


def with_tile(board: Board, cell: int, tile: int) -> Board:
    if board[cell] != 0:
        raise ValueError(f"cell {cell} is not empty")
    values = list(board)
    values[cell] = tile
    return tuple(values)


@lru_cache(maxsize=250_000)
def spawn_outcomes(board: Board, limit: int | None = None) -> tuple[Spawn, ...]:
    """Return deterministic possible spawn boards with exact or sampled cells."""
    cells = empty_cells(board)
    if not cells:
        return ()
    if limit is not None and limit > 0 and len(cells) > limit:
        step_size = max(1, len(cells) // limit)
        cells = cells[::step_size][:limit]
    cell_probability = 1.0 / len(cells)
    outcomes: list[Spawn] = []
    for cell in cells:
        outcomes.append(Spawn(with_tile(board, cell, 2), cell_probability * 0.9, cell, 2))
        outcomes.append(Spawn(with_tile(board, cell, 4), cell_probability * 0.1, cell, 4))
    return tuple(outcomes)


def _merge_line(values: Iterable[int]) -> tuple[list[int], int]:
    compact = [value for value in values if value]
    merged: list[int] = []
    gain = 0
    i = 0
    while i < len(compact):
        if i + 1 < len(compact) and compact[i] == compact[i + 1]:
            value = compact[i] * 2
            merged.append(value)
            gain += value
            i += 2
        else:
            merged.append(compact[i])
            i += 1
    return merged + [0] * (SIZE - len(merged)), gain


def _line_indices(row_or_col: int, direction: str) -> list[int]:
    if direction == "left":
        return [row_or_col * SIZE + col for col in range(SIZE)]
    if direction == "right":
        return [row_or_col * SIZE + col for col in reversed(range(SIZE))]
    if direction == "up":
        return [row * SIZE + row_or_col for row in range(SIZE)]
    if direction == "down":
        return [row * SIZE + row_or_col for row in reversed(range(SIZE))]
    raise ValueError(f"unknown direction: {direction}")


@lru_cache(maxsize=500_000)
def move(board: Board, direction: str) -> MoveResult:
    next_board = [0] * CELLS
    gain = 0
    for indices in LINE_INDICES[direction]:
        merged, line_gain = _merge_line(board[index] for index in indices)
        gain += line_gain
        for index, value in zip(indices, merged):
            next_board[index] = value
    result = tuple(next_board)
    return MoveResult(result, gain, result != board)


@lru_cache(maxsize=500_000)
def legal_moves(board: Board) -> tuple[tuple[str, MoveResult], ...]:
    return tuple((direction, result) for direction in DIRECTIONS if (result := move(board, direction)).changed)


@lru_cache(maxsize=500_000)
def game_over(board: Board) -> bool:
    return not legal_moves(board)


def step(state: GameState, direction: str, rng: random.Random) -> bool:
    result = move(state.board, direction)
    if not result.changed:
        return False
    state.board = add_random_tile(result.board, rng)
    state.score += result.gain
    state.moves += 1
    return True


def next_state(state: GameState, direction: str, rng: random.Random) -> GameState | None:
    result = move(state.board, direction)
    if not result.changed:
        return None
    return GameState(
        board=add_random_tile(result.board, rng),
        score=state.score + result.gain,
        moves=state.moves + 1,
    )


def format_board(board: Sequence[int]) -> str:
    width = max(4, len(str(max_tile(board))))
    rows = []
    for row in range(SIZE):
        values = board[row * SIZE : (row + 1) * SIZE]
        rows.append(" ".join(f"{value or '.':>{width}}" for value in values))
    return "\n".join(rows)
