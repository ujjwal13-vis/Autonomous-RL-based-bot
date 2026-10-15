# Active SLAM Area Mapping Bot

A ROS 2 Humble / Gazebo Classic research prototype for a four-wheel robot that builds an occupancy map while a PPO policy chooses where to move. This repository contains the simulation model, SLAM configuration, training environment, evaluation tools and a sample map.

![Gazebo world with the simulated robot](assets/gazebo_simulation.png)

## What it does

- Gazebo simulates a four-wheel differential-drive robot inside a 10 m by 10 m walled world with internal obstacles.
- A 181-ray, front-facing 180-degree *simulated* laser produces `/scan`; the sensor model has a 2 m range.
- `slam_toolbox` uses laser and odometry data to build `/map`.
- A Gymnasium environment feeds laser sectors, a local occupancy patch, velocity and prior action to a Stable-Baselines3 PPO policy.
- The reward favors newly observed map cells. Speed is capped at 0.2 m/s; an obstacle closer than 0.34 m ends the episode.
- Evaluation can compare PPO with random and simple reactive controllers, and saves each episode's occupancy map as PGM plus YAML.

```mermaid
flowchart LR
    Gazebo -->|scan, odometry, TF| SLAM[slam_toolbox]
    SLAM -->|occupancy map| Env[Gymnasium environment]
    Gazebo -->|laser, odometry| Env
    Env -->|reward, observation| PPO
    PPO -->|velocity command| Gazebo
```

The workflow is **simulation only**. A physical ESP32 bridge, servo-mounted VL53L0X driver, wheel encoder interface and motor controller are not included. The 180-degree Gazebo laser is an approximation, not a calibration of that hardware. PPO uses a local map view, so this is an RL exploration prototype, not a verified complete Active SLAM system.

## Example output

![Sample occupancy map](assets/example_occupancy_map.png)

White denotes known free space, black an observed obstruction, and gray unknown space. This image came from a user-reported 337-step PPO evaluation that added about 39.65 m² of *map-known area* before a proximity stop. Another 500-step episode added about 37.41 m² and stopped at the step limit. These are single episodes, not a benchmark or ground-truth coverage measurement. The matching trained model and map YAML were not provided for this repository. Some earlier runs also timed out on SLAM transform data; the environment records and truncates such episodes rather than counting them as success.

## Repository layout

| Path | Purpose |
| --- | --- |
| `active_slam_ws/src/active_slam_sim/` | Gazebo world, robot URDF, ROS launch package |
| `slam.yaml` | SLAM Toolbox mapping parameters |
| `rl/env.py` | ROS-to-Gymnasium environment and episode reset |
| `rl/features.py` | Scan and local-map observations |
| `rl/train.py` | PPO training, checkpoints and resume |
| `rl/evaluate.py` | Policy and baseline evaluations; map export |
| `rl/map_export.py` | ROS occupancy grid to PGM/YAML |
| `rl/smoke.py` | Two-episode simulator check |
| `assets/` | Actual example screenshot and saved occupancy map |
| `tests/` | ROS-independent feature and map-export checks |

## Requirements

Ubuntu 22.04 with ROS 2 Humble and Gazebo Classic. The commands below also work inside a configured WSL 2 installation with Linux GUI support. Native Windows Command Prompt is not a ROS runtime. GPU and real robot hardware are not needed.

```bash
sudo apt update
sudo apt install ros-humble-gazebo-ros-pkgs ros-humble-slam-toolbox \
  ros-humble-robot-state-publisher ros-humble-tf2-ros \
  python3-colcon-common-extensions python3-venv
source /opt/ros/humble/setup.bash
cd active_slam_ws
colcon build --symlink-install
source install/setup.bash
cd ..
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The virtual environment exposes the system-installed ROS Python packages. `requirements.txt` pins a Python 3.10 research baseline; PyTorch's default pip build may download large CUDA dependencies even for CPU use. A separate CPU-only PyTorch installation can save space if compatible with the other pinned packages.

## Run the simulator

In terminal 1, from this repository's root:

```bash
source /opt/ros/humble/setup.bash
source active_slam_ws/install/setup.bash
export ROS_DOMAIN_ID=42
ros2 launch active_slam_sim sim.launch.py gui:=true
```

Wait until `four_wheeled_bot` appears in Gazebo. In terminal 2, from the same repository root:

```bash
source /opt/ros/humble/setup.bash
source active_slam_ws/install/setup.bash
source .venv/bin/activate
export ROS_DOMAIN_ID=42
python -m rl.smoke
```

The smoke check should complete two 10-step episodes and print newly observed map area. It starts and stops SLAM itself. If it fails, inspect `runs/smoke/slam_episode_*.log` and confirm `/scan`, `/odom`, `/reset_world`, and the `map -> odom -> base_link` transform chain. Run **one** simulator and **one** controller per ROS domain; do not start SLAM separately while training or evaluating.

## Train and evaluate

After smoke passes, keep the simulator running in terminal 1 and use terminal 2:

```bash
python -m rl.train --steps 10000 --out runs/ppo
```

PPO collects 1,024-step rollouts, so it may exceed the requested count. Training can take hours because every environment step moves in simulation and waits for new map data. Checkpoints go to `runs/ppo/checkpoints/`, final model to `runs/ppo/final.zip`. A normal Ctrl+C writes `runs/ppo/interrupted.zip`; other exceptions attempt `runs/ppo/emergency.zip`. Resume from a checkpoint with `--resume PATH --steps ADDITIONAL_STEPS --out runs/resumed`.

```bash
python -m rl.evaluate --policy ppo --model runs/ppo/final.zip --episodes 3 --out runs/ppo_eval.csv
python -m rl.evaluate --policy reactive --episodes 3 --out runs/reactive_eval.csv
python -m rl.evaluate --policy random --episodes 3 --out runs/random_eval.csv
```

Run each evaluation **sequentially**, after training has stopped. Each prints episode return, length, added known area, proximity stops and data timeouts. It also writes `runs/<name>_episode_0.pgm` and `.yaml` for the first episode, with further numbered pairs if requested. A truncated episode or proximity stop is not proof that the room has been mapped. Sample size, fixed spawn and single world limit any comparison.

## Mapping and floor-plan scope

An occupancy map is a grid of free, occupied and unknown cells. It is not a dimensioned architectural drawing. This repository saves the grid and metadata; it does not extract straight walls, infer doors/windows, fill occluded gaps or autonomously cover all reachable areas. Those are follow-on tasks. An architectural-style PDF made from the sample PNG alone would have unverified scale and missing geometry.

For a stronger portfolio result, add multiple seeded trials and held-out layouts, a real frontier-exploration baseline, measured ground-truth reachable-area coverage, and a wall/plan exporter that leaves unsupported gaps explicitly unknown. For hardware deployment, add calibrated ranging and time stamping, odometry, motor command watchdog and an emergency stop before any policy is connected to a physical robot.

## Sharing this repository

Commit the **contents of this folder** as the repository root. `.gitignore` excludes `.venv`, ROS `build/install/log` and `runs` (large checkpoints, logs and generated maps). The example images in `assets` are included. If you want to share a specific trained checkpoint or exact map, add it intentionally with its run settings and provenance; no checkpoint is bundled here.
