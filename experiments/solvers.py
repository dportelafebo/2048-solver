"""Solver policies for the local 2048 lab."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Protocol

from game2048 import Board, add_random_tile, game_over, legal_moves, max_tile, spawn_outcomes
from heuristics import empty_count, heuristic
from rl import NTupleApproximator, evaluate_policy


class Solver(Protocol):
    name: str

    def choose_move(self, board: Board, rng: random.Random) -> str | None:
        ...

    def params(self) -> dict[str, int | float | str]:
        ...


@dataclass
class GreedySolver:
    name: str = "greedy"

    def choose_move(self, board: Board, rng: random.Random) -> str | None:
        best_direction: str | None = None
        best_value = -math.inf
        for direction, result in legal_moves(board):
            value = result.gain + heuristic(result.board)
            if value > best_value:
                best_value = value
                best_direction = direction
        return best_direction

    def params(self) -> dict[str, int | float | str]:
        return {}


@dataclass
class ExpectimaxSolver:
    depth: int = 3
    spawn_limit: int = 8
    name: str = "expectimax"

    def choose_move(self, board: Board, rng: random.Random) -> str | None:
        spaces = empty_count(board)
        depth = self.depth + (2 if spaces <= 3 else 1 if spaces <= 6 else 0)
        cache: dict[tuple[Board, int, bool], float] = {}
        best_direction: str | None = None
        best_value = -math.inf
        for direction, result in legal_moves(board):
            value = result.gain + self._expectimax(result.board, depth - 1, False, cache)
            if value > best_value:
                best_value = value
                best_direction = direction
        return best_direction

    def _expectimax(
        self,
        board: Board,
        depth: int,
        player_turn: bool,
        cache: dict[tuple[Board, int, bool], float],
    ) -> float:
        key = (board, depth, player_turn)
        if key in cache:
            return cache[key]
        if depth <= 0 or game_over(board):
            value = heuristic(board)
        elif player_turn:
            moves = legal_moves(board)
            value = max(
                (result.gain + self._expectimax(result.board, depth - 1, False, cache) for _, result in moves),
                default=heuristic(board),
            )
        else:
            outcomes = spawn_outcomes(board, self.spawn_limit)
            if not outcomes:
                value = self._expectimax(board, depth - 1, True, cache)
            else:
                value = sum(
                    outcome.probability * self._expectimax(outcome.board, depth - 1, True, cache)
                    for outcome in outcomes
                )
        cache[key] = value
        return value

    def params(self) -> dict[str, int | float | str]:
        return {"depth": self.depth, "spawn_limit": self.spawn_limit}


@dataclass
class BeamSearchSolver:
    depth: int = 4
    width: int = 8
    spawn_limit: int = 4
    name: str = "beam"

    def choose_move(self, board: Board, rng: random.Random) -> str | None:
        frontier: list[tuple[Board, str | None, float]] = [(board, None, 0.0)]
        for _ in range(self.depth):
            candidates: list[tuple[Board, str, float]] = []
            for current, first_move, accumulated in frontier:
                for direction, result in legal_moves(current):
                    first = first_move or direction
                    base_score = accumulated + result.gain
                    outcomes = spawn_outcomes(result.board, self.spawn_limit) or []
                    if not outcomes:
                        candidates.append((result.board, first, base_score))
                    for outcome in outcomes:
                        candidates.append((outcome.board, first, base_score))
            if not candidates:
                break
            candidates.sort(key=lambda item: item[2] + heuristic(item[0]), reverse=True)
            frontier = candidates[: self.width]
        if not frontier:
            return None
        best = max(frontier, key=lambda item: item[2] + heuristic(item[0]))
        return best[1]

    def params(self) -> dict[str, int | float | str]:
        return {"depth": self.depth, "width": self.width, "spawn_limit": self.spawn_limit}


@dataclass
class MonteCarloSolver:
    rollouts: int = 10
    horizon: int = 120
    greedy_bias: float = 0.75
    name: str = "monte-carlo"

    def choose_move(self, board: Board, rng: random.Random) -> str | None:
        moves = legal_moves(board)
        if not moves:
            return None
        best_direction: str | None = None
        best_value = -math.inf
        per_move = max(1, self.rollouts)
        for direction, result in moves:
            total = 0.0
            for _ in range(per_move):
                rollout_rng = random.Random(rng.randrange(2**63))
                rollout_board = add_random_tile(result.board, rollout_rng)
                total += result.gain + self._playout(rollout_board, rollout_rng)
            value = total / per_move
            if value > best_value:
                best_value = value
                best_direction = direction
        return best_direction

    def _playout(self, board: Board, rng: random.Random) -> float:
        score = 0.0
        current = board
        for _ in range(self.horizon):
            moves = legal_moves(current)
            if not moves:
                break
            if rng.random() < self.greedy_bias:
                _, result = max(moves, key=lambda item: item[1].gain + heuristic(item[1].board))
            else:
                _, result = rng.choice(moves)
            score += result.gain
            current = add_random_tile(result.board, rng)
        return score + heuristic(current) * 0.01 + max_tile(current)

    def params(self) -> dict[str, int | float | str]:
        return {"rollouts": self.rollouts, "horizon": self.horizon, "greedy_bias": self.greedy_bias}


@dataclass
class RLPolicySolver:
    approximator: NTupleApproximator
    name: str = "rl"

    def choose_move(self, board: Board, rng: random.Random) -> str | None:
        return evaluate_policy(board, self.approximator, rng)

    def params(self) -> dict[str, int | float | str]:
        return {"weights": sum(len(table) for table in self.approximator.tables)}
