# 2048 Solver Bot

A visual 2048 bot that plays the game automatically in your browser.

## Run It

Open `index.html` in a browser.

That is it. No install step, build step, or server is required.

## What It Does

The page runs the current best bot from this project: an expectimax search player tuned for 2048. It looks ahead through possible moves and random tile spawns, scores future boards with a heuristic, then plays the best move it finds.

The default settings are the strongest current visual setup:

- `Depth`: 5
- `Spawn limit`: 8

Click **Start Bot** to watch it play. You can also click **Step** to advance one move at a time.

## Experiments

Everything used while exploring other approaches lives in `experiments/`, including the Python solver lab, Rust solver, RL attempts, and benchmark outputs. Those are not needed to run the visual bot.
