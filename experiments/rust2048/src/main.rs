use std::collections::{BTreeMap, HashMap};
use std::env;
use std::fmt;
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::process;
use std::time::Instant;

const SIZE: usize = 4;
const CELLS: usize = SIZE * SIZE;
const DIRECTIONS: [Direction; 4] = [
    Direction::Up,
    Direction::Right,
    Direction::Down,
    Direction::Left,
];

const SNAKE_PATHS: [[usize; CELLS]; 8] = [
    [0, 1, 2, 3, 7, 6, 5, 4, 8, 9, 10, 11, 15, 14, 13, 12],
    [3, 2, 1, 0, 4, 5, 6, 7, 11, 10, 9, 8, 12, 13, 14, 15],
    [12, 13, 14, 15, 11, 10, 9, 8, 4, 5, 6, 7, 3, 2, 1, 0],
    [15, 14, 13, 12, 8, 9, 10, 11, 7, 6, 5, 4, 0, 1, 2, 3],
    [0, 4, 8, 12, 13, 9, 5, 1, 2, 6, 10, 14, 15, 11, 7, 3],
    [12, 8, 4, 0, 1, 5, 9, 13, 14, 10, 6, 2, 3, 7, 11, 15],
    [3, 7, 11, 15, 14, 10, 6, 2, 1, 5, 9, 13, 12, 8, 4, 0],
    [15, 11, 7, 3, 2, 6, 10, 14, 13, 9, 5, 1, 0, 4, 8, 12],
];

const SNAKE_WEIGHTS: [u64; CELLS] = [
    1 << 16,
    1 << 15,
    1 << 14,
    1 << 13,
    1 << 12,
    1 << 11,
    1 << 10,
    1 << 9,
    1 << 8,
    1 << 7,
    1 << 6,
    1 << 5,
    1 << 4,
    1 << 3,
    1 << 2,
    1 << 1,
];
const RL_PATTERNS: [[usize; 4]; 20] = [
    [0, 1, 2, 3],
    [4, 5, 6, 7],
    [8, 9, 10, 11],
    [12, 13, 14, 15],
    [0, 4, 8, 12],
    [1, 5, 9, 13],
    [2, 6, 10, 14],
    [3, 7, 11, 15],
    [0, 1, 4, 5],
    [2, 3, 6, 7],
    [8, 9, 12, 13],
    [10, 11, 14, 15],
    [0, 1, 2, 3],
    [3, 2, 1, 0],
    [12, 13, 14, 15],
    [15, 14, 13, 12],
    [0, 4, 8, 12],
    [12, 8, 4, 0],
    [3, 7, 11, 15],
    [15, 11, 7, 3],
];
const RL_TABLE_SIZE: usize = 16 * 16 * 16 * 16;
const RL_EXPECTIMAX_HEURISTIC_WEIGHT: f64 = 0.0002;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Direction {
    Up,
    Right,
    Down,
    Left,
}

impl fmt::Display for Direction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Direction::Up => write!(f, "up"),
            Direction::Right => write!(f, "right"),
            Direction::Down => write!(f, "down"),
            Direction::Left => write!(f, "left"),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct Board(u64);

#[derive(Clone, Copy, Debug)]
struct MoveResult {
    board: Board,
    gain: u64,
    changed: bool,
}

#[derive(Clone, Debug)]
struct GameResult {
    seed: u64,
    score: u64,
    max_tile: u64,
    moves: u32,
    elapsed: f64,
    board: Board,
}

#[derive(Clone, Debug)]
struct Args {
    command: Command,
    solver: SolverKind,
    games: usize,
    depth: u8,
    spawn_limit: usize,
    seed: u64,
    json: bool,
    episodes: u32,
    alpha: f64,
    epsilon: f64,
    epsilon_final: f64,
    weights: String,
    out: String,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Command {
    Bench,
    TrainRl,
    EvalRl,
    EvalRlExpectimax,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SolverKind {
    Greedy,
    Expectimax,
}

#[derive(Clone, Copy, Debug)]
struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn range(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            return 0;
        }
        (self.next_u64() % upper as u64) as usize
    }

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }

    fn chance_10_percent(&mut self) -> bool {
        self.next_u64() % 10 == 0
    }
}

impl Board {
    fn empty() -> Self {
        Self(0)
    }

    fn get(self, idx: usize) -> u8 {
        ((self.0 >> (idx * 4)) & 0xF) as u8
    }

    fn set(&mut self, idx: usize, exp: u8) {
        let shift = idx * 4;
        self.0 &= !(0xFu64 << shift);
        self.0 |= (exp as u64 & 0xF) << shift;
    }

    fn with_tile(mut self, idx: usize, exp: u8) -> Self {
        debug_assert_eq!(self.get(idx), 0);
        self.set(idx, exp);
        self
    }

    fn empty_cells(self) -> Vec<usize> {
        (0..CELLS).filter(|&idx| self.get(idx) == 0).collect()
    }

    fn empty_count(self) -> usize {
        (0..CELLS).filter(|&idx| self.get(idx) == 0).count()
    }

    fn max_exp(self) -> u8 {
        (0..CELLS).map(|idx| self.get(idx)).max().unwrap_or(0)
    }

    fn max_tile(self) -> u64 {
        tile_value(self.max_exp())
    }

    fn add_random_tile(self, rng: &mut Rng) -> Self {
        let cells = self.empty_cells();
        if cells.is_empty() {
            return self;
        }
        let cell = cells[rng.range(cells.len())];
        let exp = if rng.chance_10_percent() { 2 } else { 1 };
        self.with_tile(cell, exp)
    }

    fn new(rng: &mut Rng) -> Self {
        Self::empty().add_random_tile(rng).add_random_tile(rng)
    }

    fn move_dir(self, direction: Direction) -> MoveResult {
        let mut next = Board::empty();
        let mut gain = 0;
        for line in 0..SIZE {
            let indices = line_indices(line, direction);
            let mut exps = [0u8; SIZE];
            for (pos, idx) in indices.iter().enumerate() {
                exps[pos] = self.get(*idx);
            }
            let (merged, line_gain) = merge_line(exps);
            gain += line_gain;
            for (idx, exp) in indices.into_iter().zip(merged) {
                next.set(idx, exp);
            }
        }
        MoveResult {
            board: next,
            gain,
            changed: next != self,
        }
    }

    fn legal_moves(self) -> Vec<(Direction, MoveResult)> {
        DIRECTIONS
            .iter()
            .filter_map(|&direction| {
                let result = self.move_dir(direction);
                result.changed.then_some((direction, result))
            })
            .collect()
    }

    fn game_over(self) -> bool {
        self.legal_moves().is_empty()
    }
}

fn tile_value(exp: u8) -> u64 {
    if exp == 0 { 0 } else { 1u64 << exp }
}

fn line_indices(line: usize, direction: Direction) -> [usize; SIZE] {
    match direction {
        Direction::Left => [
            line * SIZE,
            line * SIZE + 1,
            line * SIZE + 2,
            line * SIZE + 3,
        ],
        Direction::Right => [
            line * SIZE + 3,
            line * SIZE + 2,
            line * SIZE + 1,
            line * SIZE,
        ],
        Direction::Up => [line, SIZE + line, 2 * SIZE + line, 3 * SIZE + line],
        Direction::Down => [3 * SIZE + line, 2 * SIZE + line, SIZE + line, line],
    }
}

fn merge_line(exps: [u8; SIZE]) -> ([u8; SIZE], u64) {
    let mut compact = [0u8; SIZE];
    let mut compact_len = 0usize;
    for exp in exps {
        if exp != 0 {
            compact[compact_len] = exp;
            compact_len += 1;
        }
    }

    let mut out = [0u8; SIZE];
    let mut out_len = 0usize;
    let mut gain = 0u64;
    let mut i = 0usize;
    while i < compact_len {
        if i + 1 < compact_len && compact[i] == compact[i + 1] {
            let merged = compact[i] + 1;
            out[out_len] = merged;
            gain += tile_value(merged);
            i += 2;
        } else {
            out[out_len] = compact[i];
            i += 1;
        }
        out_len += 1;
    }

    (out, gain)
}

fn merge_potential(board: Board) -> u32 {
    let mut merges = 0;
    for idx in 0..CELLS {
        let exp = board.get(idx);
        if exp == 0 {
            continue;
        }
        let row = idx / SIZE;
        let col = idx % SIZE;
        if col + 1 < SIZE && board.get(idx + 1) == exp {
            merges += 1;
        }
        if row + 1 < SIZE && board.get(idx + SIZE) == exp {
            merges += 1;
        }
    }
    merges
}

fn smoothness(board: Board) -> f64 {
    let mut penalty = 0.0;
    for idx in 0..CELLS {
        let exp = board.get(idx);
        if exp == 0 {
            continue;
        }
        let row = idx / SIZE;
        let col = idx % SIZE;
        if col + 1 < SIZE {
            let right = board.get(idx + 1);
            if right != 0 {
                penalty -= (exp as i32 - right as i32).abs() as f64;
            }
        }
        if row + 1 < SIZE {
            let down = board.get(idx + SIZE);
            if down != 0 {
                penalty -= (exp as i32 - down as i32).abs() as f64;
            }
        }
    }
    penalty
}

fn line_monotonicity(exps: [u8; SIZE]) -> f64 {
    let mut increasing = 0.0;
    let mut decreasing = 0.0;
    for pair in exps.windows(2) {
        let diff = pair[0] as i32 - pair[1] as i32;
        if diff > 0 {
            decreasing += diff as f64;
        } else {
            increasing -= diff as f64;
        }
    }
    -increasing.min(decreasing)
}

fn monotonicity(board: Board) -> f64 {
    let mut score = 0.0;
    for line in 0..SIZE {
        let row = [
            board.get(line * SIZE),
            board.get(line * SIZE + 1),
            board.get(line * SIZE + 2),
            board.get(line * SIZE + 3),
        ];
        let col = [
            board.get(line),
            board.get(SIZE + line),
            board.get(2 * SIZE + line),
            board.get(3 * SIZE + line),
        ];
        score += line_monotonicity(row) + line_monotonicity(col);
    }
    score
}

fn corner_bonus(board: Board) -> f64 {
    let highest = board.max_exp();
    if highest == 0 {
        return 0.0;
    }
    if [0, SIZE - 1, CELLS - SIZE, CELLS - 1]
        .iter()
        .any(|&idx| board.get(idx) == highest)
    {
        1.0
    } else {
        0.0
    }
}

fn snake_score(board: Board) -> f64 {
    SNAKE_PATHS
        .iter()
        .map(|path| {
            path.iter()
                .zip(SNAKE_WEIGHTS)
                .map(|(&idx, weight)| tile_value(board.get(idx)) * weight)
                .sum::<u64>()
        })
        .max()
        .unwrap_or(0) as f64
}

fn heuristic(board: Board) -> f64 {
    board.empty_count() as f64 * 1_000_000.0
        + smoothness(board) * 100_000.0
        + monotonicity(board) * 10_000.0
        + corner_bonus(board) * 20_000_000.0
        + merge_potential(board) as f64 * 500_000.0
        + snake_score(board)
        + board.max_exp() as f64 * 100_000.0
}

fn spawn_outcomes(board: Board, limit: usize) -> Vec<(Board, f64)> {
    let mut cells = board.empty_cells();
    if limit > 0 && cells.len() > limit {
        cells.sort_by(|&left, &right| {
            let left_risk = spawn_cell_risk(board, left);
            let right_risk = spawn_cell_risk(board, right);
            left_risk.total_cmp(&right_risk)
        });
        cells.truncate(limit);
    }
    if cells.is_empty() {
        return Vec::new();
    }

    let cell_probability = 1.0 / cells.len() as f64;
    let mut outcomes = Vec::with_capacity(cells.len() * 2);
    for cell in cells {
        outcomes.push((board.with_tile(cell, 1), cell_probability * 0.9));
        outcomes.push((board.with_tile(cell, 2), cell_probability * 0.1));
    }
    outcomes
}

fn spawn_cell_risk(board: Board, cell: usize) -> f64 {
    heuristic(board.with_tile(cell, 1)) * 0.9 + heuristic(board.with_tile(cell, 2)) * 0.1
}

fn choose_greedy(board: Board) -> Option<Direction> {
    board
        .legal_moves()
        .into_iter()
        .max_by(|(_, left), (_, right)| {
            let left_value = left.gain as f64 + heuristic(left.board);
            let right_value = right.gain as f64 + heuristic(right.board);
            left_value.total_cmp(&right_value)
        })
        .map(|(direction, _)| direction)
}

fn choose_expectimax(board: Board, base_depth: u8, spawn_limit: usize) -> Option<Direction> {
    choose_expectimax_with_evaluator(board, base_depth, spawn_limit, None)
}

fn choose_expectimax_with_evaluator(
    board: Board,
    base_depth: u8,
    spawn_limit: usize,
    approximator: Option<&RlApproximator>,
) -> Option<Direction> {
    let spaces = board.empty_count();
    let depth = base_depth
        + if spaces <= 3 {
            2
        } else if spaces <= 6 {
            1
        } else {
            0
        };
    let mut cache = HashMap::new();
    board
        .legal_moves()
        .into_iter()
        .max_by(|(_, left), (_, right)| {
            let left_value = left.gain as f64
                + expectimax(
                    left.board,
                    depth.saturating_sub(1),
                    false,
                    spawn_limit,
                    approximator,
                    &mut cache,
                );
            let right_value = right.gain as f64
                + expectimax(
                    right.board,
                    depth.saturating_sub(1),
                    false,
                    spawn_limit,
                    approximator,
                    &mut cache,
                );
            left_value.total_cmp(&right_value)
        })
        .map(|(direction, _)| direction)
}

#[derive(Clone)]
struct RlApproximator {
    tables: Vec<Vec<f64>>,
}

impl RlApproximator {
    fn new() -> Self {
        Self {
            tables: (0..RL_PATTERNS.len())
                .map(|_| vec![0.0; RL_TABLE_SIZE])
                .collect(),
        }
    }

    fn indices(&self, board: Board) -> [usize; RL_PATTERNS.len()] {
        let mut indices = [0usize; RL_PATTERNS.len()];
        for (pattern_idx, pattern) in RL_PATTERNS.iter().enumerate() {
            let mut index = 0usize;
            for &cell in pattern {
                index = index * 16 + board.get(cell).min(15) as usize;
            }
            indices[pattern_idx] = index;
        }
        indices
    }

    fn value(&self, board: Board) -> f64 {
        self.indices(board)
            .into_iter()
            .enumerate()
            .map(|(table_idx, index)| self.tables[table_idx][index])
            .sum()
    }

    fn update(&mut self, board: Board, target: f64, alpha: f64) {
        let indices = self.indices(board);
        let current: f64 = indices
            .iter()
            .enumerate()
            .map(|(table_idx, &index)| self.tables[table_idx][index])
            .sum();
        let step = alpha * (target - current) / RL_PATTERNS.len() as f64;
        for (table_idx, index) in indices.into_iter().enumerate() {
            self.tables[table_idx][index] += step;
        }
    }

    fn save(&self, path: &str) -> io::Result<()> {
        if let Some(parent) = std::path::Path::new(path).parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let mut writer = BufWriter::new(File::create(path)?);
        writer.write_all(b"R2048RL1")?;
        writer.write_all(&(RL_PATTERNS.len() as u64).to_le_bytes())?;
        writer.write_all(&(RL_TABLE_SIZE as u64).to_le_bytes())?;
        for table in &self.tables {
            for value in table {
                writer.write_all(&value.to_le_bytes())?;
            }
        }
        Ok(())
    }

    fn load(path: &str) -> io::Result<Self> {
        let mut reader = BufReader::new(File::open(path)?);
        let mut magic = [0u8; 8];
        reader.read_exact(&mut magic)?;
        if &magic != b"R2048RL1" {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid Rust RL weights file",
            ));
        }
        let table_count = read_u64(&mut reader)? as usize;
        let table_size = read_u64(&mut reader)? as usize;
        if table_count != RL_PATTERNS.len() || table_size != RL_TABLE_SIZE {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unexpected RL table shape",
            ));
        }
        let mut tables = Vec::with_capacity(table_count);
        for _ in 0..table_count {
            let mut table = vec![0.0; table_size];
            for value in &mut table {
                *value = read_f64(&mut reader)?;
            }
            tables.push(table);
        }
        Ok(Self { tables })
    }
}

fn read_u64(reader: &mut impl Read) -> io::Result<u64> {
    let mut bytes = [0u8; 8];
    reader.read_exact(&mut bytes)?;
    Ok(u64::from_le_bytes(bytes))
}

fn read_f64(reader: &mut impl Read) -> io::Result<f64> {
    let mut bytes = [0u8; 8];
    reader.read_exact(&mut bytes)?;
    Ok(f64::from_le_bytes(bytes))
}

fn choose_rl_afterstate(
    board: Board,
    approximator: &RlApproximator,
    rng: &mut Rng,
    epsilon: f64,
    heuristic_weight: f64,
) -> Option<(Direction, Board, u64)> {
    let moves = board.legal_moves();
    if moves.is_empty() {
        return None;
    }
    if epsilon > 0.0 && rng.next_f64() < epsilon {
        let (direction, result) = moves[rng.range(moves.len())];
        return Some((direction, result.board, result.gain));
    }
    moves
        .into_iter()
        .max_by(|(_, left), (_, right)| {
            let left_value = left.gain as f64
                + approximator.value(left.board)
                + heuristic(left.board) * heuristic_weight;
            let right_value = right.gain as f64
                + approximator.value(right.board)
                + heuristic(right.board) * heuristic_weight;
            left_value.total_cmp(&right_value)
        })
        .map(|(direction, result)| (direction, result.board, result.gain))
}

fn train_rl(args: &Args) -> io::Result<()> {
    let mut approximator = if !args.weights.is_empty() {
        RlApproximator::load(&args.weights)?
    } else {
        RlApproximator::new()
    };
    let mut rng = Rng::new(args.seed);
    let started = Instant::now();
    let mut score_sum = 0u64;
    let mut best_score = 0u64;
    let mut max_tile_sum = 0u64;
    let progress_step = (args.episodes / 100).max(1);

    for episode in 0..args.episodes {
        let progress = if args.episodes > 1 {
            episode as f64 / (args.episodes - 1) as f64
        } else {
            0.0
        };
        let epsilon = args.epsilon + (args.epsilon_final - args.epsilon) * progress;
        let mut board = Board::new(&mut rng);
        let mut score = 0u64;

        loop {
            let Some((_, afterstate, gain)) =
                choose_rl_afterstate(board, &approximator, &mut rng, epsilon, 0.0)
            else {
                break;
            };
            score += gain;
            board = afterstate.add_random_tile(&mut rng);

            if board.game_over() {
                approximator.update(afterstate, 0.0, args.alpha);
                break;
            }

            let target = choose_rl_afterstate(board, &approximator, &mut rng, 0.0, 0.0)
                .map(|(_, next_afterstate, next_gain)| {
                    next_gain as f64 + approximator.value(next_afterstate)
                })
                .unwrap_or(0.0);
            approximator.update(afterstate, target, args.alpha);
        }

        score_sum += score;
        best_score = best_score.max(score);
        max_tile_sum += board.max_tile();
        if (episode + 1) % progress_step == 0 || episode + 1 == args.episodes {
            let done = episode + 1;
            let pct = done as f64 * 100.0 / args.episodes.max(1) as f64;
            eprintln!(
                "Training Rust RL: {:>5.1}% {}/{} avg_score={:.1} best={} elapsed={:.1}s",
                pct,
                done,
                args.episodes,
                score_sum as f64 / done as f64,
                best_score,
                started.elapsed().as_secs_f64()
            );
        }
    }

    approximator.save(&args.out)?;
    println!(
        "Rust RL training complete: episodes={} avg_score={:.1} best_score={} avg_max_tile={:.1} elapsed={:.3}s weights={}",
        args.episodes,
        if args.episodes > 0 {
            score_sum as f64 / args.episodes as f64
        } else {
            0.0
        },
        best_score,
        if args.episodes > 0 {
            max_tile_sum as f64 / args.episodes as f64
        } else {
            0.0
        },
        started.elapsed().as_secs_f64(),
        args.out
    );
    Ok(())
}

fn choose_rl(board: Board, approximator: &RlApproximator, rng: &mut Rng) -> Option<Direction> {
    choose_rl_afterstate(board, approximator, rng, 0.0, 0.01).map(|(direction, _, _)| direction)
}

fn play_rl_game(approximator: &RlApproximator, seed: u64) -> GameResult {
    let mut game_rng = Rng::new(seed);
    let mut solver_rng = Rng::new(seed ^ 0x5DEECE66D);
    let mut board = Board::new(&mut game_rng);
    let started = Instant::now();
    let mut score = 0u64;
    let mut moves = 0u32;

    while !board.game_over() {
        let Some(direction) = choose_rl(board, approximator, &mut solver_rng) else {
            break;
        };
        let result = board.move_dir(direction);
        if !result.changed {
            break;
        }
        board = result.board.add_random_tile(&mut game_rng);
        score += result.gain;
        moves += 1;
    }

    GameResult {
        seed,
        score,
        max_tile: board.max_tile(),
        moves,
        elapsed: started.elapsed().as_secs_f64(),
        board,
    }
}

fn eval_rl(args: &Args) -> io::Result<()> {
    let approximator = RlApproximator::load(&args.weights)?;
    let seeds = child_seeds(args.seed, args.games);
    let results = seeds
        .into_iter()
        .map(|seed| play_rl_game(&approximator, seed))
        .collect::<Vec<_>>();
    print_rl_leaderboard(args, &results);
    Ok(())
}

fn play_rl_expectimax_game(
    approximator: &RlApproximator,
    seed: u64,
    depth: u8,
    spawn_limit: usize,
) -> GameResult {
    let mut game_rng = Rng::new(seed);
    let mut board = Board::new(&mut game_rng);
    let started = Instant::now();
    let mut score = 0u64;
    let mut moves = 0u32;

    while !board.game_over() {
        let Some(direction) =
            choose_expectimax_with_evaluator(board, depth, spawn_limit, Some(approximator))
        else {
            break;
        };
        let result = board.move_dir(direction);
        if !result.changed {
            break;
        }
        board = result.board.add_random_tile(&mut game_rng);
        score += result.gain;
        moves += 1;
    }

    GameResult {
        seed,
        score,
        max_tile: board.max_tile(),
        moves,
        elapsed: started.elapsed().as_secs_f64(),
        board,
    }
}

fn eval_rl_expectimax(args: &Args) -> io::Result<()> {
    let approximator = RlApproximator::load(&args.weights)?;
    let seeds = child_seeds(args.seed, args.games);
    let results = seeds
        .into_iter()
        .map(|seed| play_rl_expectimax_game(&approximator, seed, args.depth, args.spawn_limit))
        .collect::<Vec<_>>();
    print_rl_expectimax_leaderboard(args, &results);
    Ok(())
}

fn expectimax(
    board: Board,
    depth: u8,
    player_turn: bool,
    spawn_limit: usize,
    approximator: Option<&RlApproximator>,
    cache: &mut HashMap<(u64, u8, bool), f64>,
) -> f64 {
    let key = (board.0, depth, player_turn);
    if let Some(value) = cache.get(&key) {
        return *value;
    }

    let value = if depth == 0 || board.game_over() {
        leaf_value(board, approximator)
    } else if player_turn {
        board
            .legal_moves()
            .into_iter()
            .map(|(_, result)| {
                result.gain as f64
                    + expectimax(
                        result.board,
                        depth.saturating_sub(1),
                        false,
                        spawn_limit,
                        approximator,
                        cache,
                    )
            })
            .max_by(f64::total_cmp)
            .unwrap_or_else(|| leaf_value(board, approximator))
    } else {
        let outcomes = spawn_outcomes(board, spawn_limit);
        if outcomes.is_empty() {
            expectimax(
                board,
                depth.saturating_sub(1),
                true,
                spawn_limit,
                approximator,
                cache,
            )
        } else {
            outcomes
                .into_iter()
                .map(|(next, probability)| {
                    probability
                        * expectimax(
                            next,
                            depth.saturating_sub(1),
                            true,
                            spawn_limit,
                            approximator,
                            cache,
                        )
                })
                .sum()
        }
    };

    cache.insert(key, value);
    value
}

fn leaf_value(board: Board, approximator: Option<&RlApproximator>) -> f64 {
    match approximator {
        Some(approximator) => {
            approximator.value(board) + heuristic(board) * RL_EXPECTIMAX_HEURISTIC_WEIGHT
        }
        None => heuristic(board),
    }
}

fn child_seeds(seed: u64, count: usize) -> Vec<u64> {
    let mut rng = Rng::new(seed);
    (0..count)
        .map(|_| rng.next_u64() & ((1u64 << 63) - 1))
        .collect()
}

fn play_game(kind: SolverKind, seed: u64, depth: u8, spawn_limit: usize) -> GameResult {
    let mut game_rng = Rng::new(seed);
    let mut board = Board::new(&mut game_rng);
    let started = Instant::now();
    let mut score = 0u64;
    let mut moves = 0u32;

    while !board.game_over() {
        let direction = match kind {
            SolverKind::Greedy => choose_greedy(board),
            SolverKind::Expectimax => choose_expectimax(board, depth, spawn_limit),
        };
        let Some(direction) = direction else {
            break;
        };
        let result = board.move_dir(direction);
        if !result.changed {
            break;
        }
        board = result.board.add_random_tile(&mut game_rng);
        score += result.gain;
        moves += 1;
    }

    GameResult {
        seed,
        score,
        max_tile: board.max_tile(),
        moves,
        elapsed: started.elapsed().as_secs_f64(),
        board,
    }
}

fn print_leaderboard(args: Args, results: &[GameResult]) {
    let games = results.len();
    let score_sum: u64 = results.iter().map(|result| result.score).sum();
    let move_sum: u64 = results.iter().map(|result| result.moves as u64).sum();
    let elapsed_sum: f64 = results.iter().map(|result| result.elapsed).sum();
    let best = results.iter().max_by_key(|result| result.score);
    let worst = results.iter().min_by_key(|result| result.score);
    let mut distribution = BTreeMap::<u64, usize>::new();
    for result in results {
        *distribution.entry(result.max_tile).or_insert(0) += 1;
    }

    println!("Rank  Solver       Games  Avg Score  Best   Worst  Avg Max  Avg Moves  Time");
    if let (Some(best), Some(worst)) = (best, worst) {
        let avg_score = score_sum as f64 / games as f64;
        let avg_moves = move_sum as f64 / games as f64;
        let avg_max = results
            .iter()
            .map(|result| result.max_tile as f64)
            .sum::<f64>()
            / games as f64;
        println!(
            "{:<5} {:<12} {:<6} {:<10.1} {:<6} {:<6} {:<8.1} {:<10.1} {:.3}s",
            1,
            args.solver.name(),
            games,
            avg_score,
            best.score,
            worst.score,
            avg_max,
            avg_moves,
            elapsed_sum
        );
        println!("      max tiles: {:?}", distribution);
        println!(
            "      best board: seed={} score={} max_tile={}",
            best.seed, best.score, best.max_tile
        );
        println!("{}", best.board);
    }
}

fn print_rl_leaderboard(args: &Args, results: &[GameResult]) {
    let games = results.len();
    let score_sum: u64 = results.iter().map(|result| result.score).sum();
    let move_sum: u64 = results.iter().map(|result| result.moves as u64).sum();
    let elapsed_sum: f64 = results.iter().map(|result| result.elapsed).sum();
    let best = results.iter().max_by_key(|result| result.score);
    let worst = results.iter().min_by_key(|result| result.score);
    let mut distribution = BTreeMap::<u64, usize>::new();
    for result in results {
        *distribution.entry(result.max_tile).or_insert(0) += 1;
    }

    println!("Rank  Solver       Games  Avg Score  Best   Worst  Avg Max  Avg Moves  Time");
    if let (Some(best), Some(worst)) = (best, worst) {
        let avg_score = score_sum as f64 / games as f64;
        let avg_moves = move_sum as f64 / games as f64;
        let avg_max = results
            .iter()
            .map(|result| result.max_tile as f64)
            .sum::<f64>()
            / games as f64;
        println!(
            "{:<5} {:<12} {:<6} {:<10.1} {:<6} {:<6} {:<8.1} {:<10.1} {:.3}s",
            1,
            "rust-rl",
            games,
            avg_score,
            best.score,
            worst.score,
            avg_max,
            avg_moves,
            elapsed_sum
        );
        println!("      max tiles: {:?}", distribution);
        println!(
            "      best board: seed={} score={} max_tile={} weights={}",
            best.seed, best.score, best.max_tile, args.weights
        );
        println!("{}", best.board);
    }
}

fn print_rl_expectimax_leaderboard(args: &Args, results: &[GameResult]) {
    let games = results.len();
    let score_sum: u64 = results.iter().map(|result| result.score).sum();
    let move_sum: u64 = results.iter().map(|result| result.moves as u64).sum();
    let elapsed_sum: f64 = results.iter().map(|result| result.elapsed).sum();
    let best = results.iter().max_by_key(|result| result.score);
    let worst = results.iter().min_by_key(|result| result.score);
    let mut distribution = BTreeMap::<u64, usize>::new();
    for result in results {
        *distribution.entry(result.max_tile).or_insert(0) += 1;
    }

    println!("Rank  Solver             Games  Avg Score  Best   Worst  Avg Max  Avg Moves  Time");
    if let (Some(best), Some(worst)) = (best, worst) {
        let avg_score = score_sum as f64 / games as f64;
        let avg_moves = move_sum as f64 / games as f64;
        let avg_max = results
            .iter()
            .map(|result| result.max_tile as f64)
            .sum::<f64>()
            / games as f64;
        println!(
            "{:<5} {:<18} {:<6} {:<10.1} {:<6} {:<6} {:<8.1} {:<10.1} {:.3}s",
            1,
            "rl-expectimax",
            games,
            avg_score,
            best.score,
            worst.score,
            avg_max,
            avg_moves,
            elapsed_sum
        );
        println!("      max tiles: {:?}", distribution);
        println!(
            "      best board: seed={} score={} max_tile={} depth={} spawn_limit={} weights={}",
            best.seed, best.score, best.max_tile, args.depth, args.spawn_limit, args.weights
        );
        println!("{}", best.board);
    }
}

fn print_json(args: Args, results: &[GameResult]) {
    let games = results.len();
    let score_sum: u64 = results.iter().map(|result| result.score).sum();
    let elapsed_sum: f64 = results.iter().map(|result| result.elapsed).sum();
    let best = results.iter().max_by_key(|result| result.score);
    let mut distribution = BTreeMap::<u64, usize>::new();
    for result in results {
        *distribution.entry(result.max_tile).or_insert(0) += 1;
    }
    let dist = distribution
        .iter()
        .map(|(tile, count)| format!("\"{}\":{}", tile, count))
        .collect::<Vec<_>>()
        .join(",");
    let best_board = best
        .map(|result| {
            result
                .board
                .values()
                .iter()
                .map(u64::to_string)
                .collect::<Vec<_>>()
                .join(",")
        })
        .unwrap_or_default();

    println!(
        "{{\"solver\":\"{}\",\"games\":{},\"depth\":{},\"spawn_limit\":{},\"average_score\":{:.3},\"best_score\":{},\"elapsed_seconds\":{:.6},\"max_tile_distribution\":{{{}}},\"best_board\":[{}]}}",
        args.solver.name(),
        games,
        args.depth,
        args.spawn_limit,
        if games > 0 {
            score_sum as f64 / games as f64
        } else {
            0.0
        },
        best.map(|result| result.score).unwrap_or(0),
        elapsed_sum,
        dist,
        best_board
    );
}

impl Board {
    fn values(self) -> [u64; CELLS] {
        let mut values = [0u64; CELLS];
        for (idx, value) in values.iter_mut().enumerate() {
            *value = tile_value(self.get(idx));
        }
        values
    }
}

impl fmt::Display for Board {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let values = self.values();
        let width = values
            .iter()
            .max()
            .map(|value| value.to_string().len().max(4))
            .unwrap_or(4);
        for row in 0..SIZE {
            for col in 0..SIZE {
                let value = values[row * SIZE + col];
                if value == 0 {
                    write!(f, "{:>width$}", ".")?;
                } else {
                    write!(f, "{:>width$}", value)?;
                }
                if col + 1 < SIZE {
                    write!(f, " ")?;
                }
            }
            if row + 1 < SIZE {
                writeln!(f)?;
            }
        }
        Ok(())
    }
}

impl SolverKind {
    fn name(self) -> &'static str {
        match self {
            SolverKind::Greedy => "greedy",
            SolverKind::Expectimax => "expectimax",
        }
    }
}

fn parse_args() -> Result<Args, String> {
    let mut args = Args {
        command: Command::Bench,
        solver: SolverKind::Expectimax,
        games: 10,
        depth: 4,
        spawn_limit: 8,
        seed: 1,
        json: false,
        episodes: 20_000,
        alpha: 0.01,
        epsilon: 0.1,
        epsilon_final: 0.02,
        weights: String::new(),
        out: "runs/rust_rl/weights.bin".to_string(),
    };

    let mut raw_args = env::args().skip(1).collect::<Vec<_>>();
    if let Some(command) = raw_args.first() {
        match command.as_str() {
            "bench" => {
                args.command = Command::Bench;
                raw_args.remove(0);
            }
            "train-rl" => {
                args.command = Command::TrainRl;
                args.out = "runs/rust_rl/weights.bin".to_string();
                raw_args.remove(0);
            }
            "eval-rl" => {
                args.command = Command::EvalRl;
                raw_args.remove(0);
            }
            "eval-rl-expectimax" => {
                args.command = Command::EvalRlExpectimax;
                raw_args.remove(0);
            }
            _ => {}
        }
    }

    let mut iter = raw_args.into_iter();
    while let Some(flag) = iter.next() {
        match flag.as_str() {
            "--solver" => {
                let value = take_value(&mut iter, "--solver")?;
                args.solver = match value.as_str() {
                    "greedy" => SolverKind::Greedy,
                    "expectimax" => SolverKind::Expectimax,
                    _ => return Err(format!("unknown solver: {value}")),
                };
            }
            "--games" => args.games = parse_value(&mut iter, "--games")?,
            "--depth" => args.depth = parse_value(&mut iter, "--depth")?,
            "--spawn-limit" => args.spawn_limit = parse_value(&mut iter, "--spawn-limit")?,
            "--seed" => args.seed = parse_value(&mut iter, "--seed")?,
            "--episodes" => args.episodes = parse_value(&mut iter, "--episodes")?,
            "--alpha" => args.alpha = parse_value(&mut iter, "--alpha")?,
            "--epsilon" => args.epsilon = parse_value(&mut iter, "--epsilon")?,
            "--epsilon-final" => args.epsilon_final = parse_value(&mut iter, "--epsilon-final")?,
            "--weights" => args.weights = take_value(&mut iter, "--weights")?,
            "--out" => args.out = take_value(&mut iter, "--out")?,
            "--json" => args.json = true,
            "--help" | "-h" => {
                print_help();
                process::exit(0);
            }
            _ => return Err(format!("unknown argument: {flag}")),
        }
    }

    if args.games == 0 {
        return Err("--games must be greater than 0".to_string());
    }
    if args.command == Command::TrainRl && args.episodes == 0 {
        return Err("--episodes must be greater than 0".to_string());
    }
    if matches!(args.command, Command::EvalRl | Command::EvalRlExpectimax) && args.weights.is_empty()
    {
        return Err("eval-rl and eval-rl-expectimax require --weights".to_string());
    }
    Ok(args)
}

fn take_value(iter: &mut impl Iterator<Item = String>, flag: &str) -> Result<String, String> {
    iter.next()
        .ok_or_else(|| format!("{flag} requires a value"))
}

fn parse_value<T>(iter: &mut impl Iterator<Item = String>, flag: &str) -> Result<T, String>
where
    T: std::str::FromStr,
{
    take_value(iter, flag)?
        .parse::<T>()
        .map_err(|_| format!("invalid value for {flag}"))
}

fn print_help() {
    println!(
        "Usage:
  cargo run --release -- bench [--solver greedy|expectimax] [--games N] [--depth N] [--spawn-limit N] [--seed N] [--json]
  cargo run --release -- train-rl [--episodes N] [--out FILE] [--seed N] [--alpha X] [--epsilon X] [--epsilon-final X]
  cargo run --release -- eval-rl --weights FILE [--games N] [--seed N]
  cargo run --release -- eval-rl-expectimax --weights FILE [--games N] [--depth N] [--spawn-limit N] [--seed N]"
    );
}

fn main() {
    let args = match parse_args() {
        Ok(args) => args,
        Err(error) => {
            eprintln!("error: {error}");
            print_help();
            process::exit(2);
        }
    };

    match args.command {
        Command::TrainRl => {
            if let Err(error) = train_rl(&args) {
                eprintln!("error: failed to train Rust RL: {error}");
                process::exit(1);
            }
            return;
        }
        Command::EvalRl => {
            if let Err(error) = eval_rl(&args) {
                eprintln!("error: failed to evaluate Rust RL: {error}");
                process::exit(1);
            }
            return;
        }
        Command::EvalRlExpectimax => {
            if let Err(error) = eval_rl_expectimax(&args) {
                eprintln!("error: failed to evaluate Rust RL expectimax: {error}");
                process::exit(1);
            }
            return;
        }
        Command::Bench => {}
    }

    let seeds = child_seeds(args.seed, args.games);
    let results = seeds
        .into_iter()
        .map(|seed| play_game(args.solver, seed, args.depth, args.spawn_limit))
        .collect::<Vec<_>>();

    if args.json {
        print_json(args.clone(), &results);
    } else {
        print_leaderboard(args, &results);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn board_from_exps(exps: [u8; CELLS]) -> Board {
        let mut board = Board::empty();
        for (idx, exp) in exps.into_iter().enumerate() {
            board.set(idx, exp);
        }
        board
    }

    #[test]
    fn merges_single_line_like_2048() {
        let (line, gain) = merge_line([1, 1, 1, 0]);
        assert_eq!(line, [2, 1, 0, 0]);
        assert_eq!(gain, 4);

        let (line, gain) = merge_line([1, 1, 1, 1]);
        assert_eq!(line, [2, 2, 0, 0]);
        assert_eq!(gain, 8);
    }

    #[test]
    fn moves_left_and_scores_afterstate() {
        let board = board_from_exps([1, 1, 0, 0, 2, 0, 2, 0, 1, 2, 3, 4, 0, 0, 0, 0]);
        let result = board.move_dir(Direction::Left);
        assert!(result.changed);
        assert_eq!(result.gain, 12);
        assert_eq!(
            result.board.values(),
            [4, 0, 0, 0, 8, 0, 0, 0, 2, 4, 8, 16, 0, 0, 0, 0]
        );
    }

    #[test]
    fn deterministic_rng_repeats_games() {
        let left = play_game(SolverKind::Greedy, 123, 3, 8);
        let right = play_game(SolverKind::Greedy, 123, 3, 8);
        assert_eq!(left.score, right.score);
        assert_eq!(left.board, right.board);
    }
}
