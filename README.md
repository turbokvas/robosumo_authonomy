# Robosumo RL

[Українською](README.uk.md)

A neural network that learns to push another robot out of the ring. It is trained from scratch with reinforcement learning in a GPU simulator, for a 3 kg mega-sumo robot, and is small enough (14k parameters) to run on an ESP32 or STM32.

![Policy v0.1 (blue) against a scripted opponent (orange) in the 3D simulator](docs/media/match_3d.gif)

**Status: v0.1, simulation only.** The policy has not run on a real robot yet, and the C export and firmware are planned, not written.

## What is inside

- **2D simulator** (`sumo/`): batched rigid bodies, worm-gear motors, tire slip, wedge lifting and noisy sensors in plain PyTorch. 16,384 matches run in parallel, and training reaches about 430k steps/s on an RTX 3070.
- **3D simulator** (`sim3d/`): the same interface on MuJoCo Warp, with real wedge contacts and wheels that can leave the ground. About 170–190k steps/s in training.
- **Training** (`train/`): a compact PPO with an asymmetric critic, a curriculum and a self-play league.
- **Policies** (`results/`): checkpoints, configs, logs and evaluations from every stage.

The policy sees only what the robot's microcontroller would see: three digital IR sensors, four line sensors, battery voltage and its own past commands. It outputs the drive for the two motors, 100 times per second.

## Quick start

You need [uv](https://docs.astral.sh/uv/) and, for videos, `ffmpeg`. Training needs an NVIDIA GPU. Tests and small evaluations also run on a CPU, slowly.

```bash
git clone https://github.com/turbokvas/robosumo_authonomy
cd robosumo_authonomy
uv sync
uv run pytest

# watch the v0.1 policy fight in 3D (add --device cpu if you have no GPU)
uv run python -m sim3d.render3d --ckpt results/m5/ckpt_final.pt --opponent aggressive --out match.mp4

# win rates against the scripted opponents
uv run python -m train.eval --ckpt results/m5/ckpt_final.pt --sim 3d

# train from scratch in 2D
uv run python -m train.ppo --config configs/m3.yaml
```

## Results

Wins / draws / losses against scripted opponents, with randomized hardware. A match that is not decided in 20 s is a draw.

| Opponent | 2D league policy (M4), demo robot | 3D policy (v0.1), demo robot | 3D policy (v0.1), original robot |
|---|---|---|---|
| stationary target | 85 / 15 / 0 | 62 / 38 / 0 | 47 / 52 / 0 |
| aggressive | 71 / 15 / 15 | 60 / 33 / 7 | 61 / 36 / 3 |
| cautious_edge_waiter | 72 / 19 / 9 | 64 / 31 / 5 | 55 / 42 / 3 |
| spinner | 70 / 13 / 17 | 54 / 38 / 8 | 50 / 45 / 4 |
| random_walker | 79 / 15 / 6 | 66 / 34 / 1 | 63 / 35 / 2 |

The demo columns use 512 (2D) and 128 (3D) matches per opponent, the last one 1,024. On the robot it was trained for, the 2D policy wins 91–96%.

In 3D the policy rarely loses, but it often runs out of time while pushing. That is the main open problem.

## The robot in this repo is a stand-in

The policies were trained on the CAD and measurements of a real competition robot. Those are not published. `robot_spec.yaml` describes a made-up demo robot of the same class, and all documents leave the real dimensions out, so your numbers will differ from the ones in `docs/`.

### Your own robot

Edit `robot_spec.yaml` and regenerate the 3D model:

```bash
uv run python -m sim3d.demo_assets
```

To keep your numbers out of git, put them in `private/` (already ignored) and point to them (in PowerShell: `$env:SUMO_SPEC = "private/robot_spec.yaml"`):

```bash
export SUMO_SPEC=private/robot_spec.yaml
export SUMO_ASSETS=private/assets
uv run python -m sim3d.demo_assets                                # a box model from your spec
uv run python -m sim3d.build_assets --step private/robot.step     # or your CAD: one body and two wheels
```

Checkpoints store the spec they were trained on. Run `scripts/strip_checkpoint.py` on them before you publish.

## What went wrong along the way

The most useful part of this project may be its failures. The full journal is in [docs/PROGRESS.md](docs/PROGRESS.md) (Ukrainian).

- **The policy found simulator bugs first.** Ties in the wedge model always favoured robot 0, and it learned to use that. Mirror-symmetry tests now guard against it.
- **Self-play without memory went in circles.** With 30 ms of history, each version beat some and lost to others, rock-paper-scissors style. Longer history, fixed anchor opponents and a smoother wedge model fixed it.
- **A blunt wedge tip in 3D** lifted whoever drove into it. The tip is now a thin capsule.
- **MuJoCo uses one friction value for rolling and sliding tires**, so an identical robot with locked wheels could not be pushed. Friction now depends on slip.
- **One diverged world out of 16,384** put NaN into the observation normalizer and killed the run.

## Documents

In Ukrainian, except the code comments:

- [docs/v0.1.md](docs/v0.1.md): how the system works and how v0.1 was trained
- [docs/PLAN.md](docs/PLAN.md): stages M0–M9
- [docs/STATUS.md](docs/STATUS.md): where things stand
- [docs/INTERFACE_AND_M5.md](docs/INTERFACE_AND_M5.md): the frozen policy interface

The code was written together with Claude Code. `CLAUDE.md` holds the working rules for it.

## License

[MIT](LICENSE)
