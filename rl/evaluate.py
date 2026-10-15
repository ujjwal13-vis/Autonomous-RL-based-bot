"""Compare PPO with random and a simple reactive controller. Simulation only."""
import argparse
import csv
from pathlib import Path
import numpy as np
from stable_baselines3 import PPO
from .env import MappingEnv
from .map_export import save_occupancy_map


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--policy', choices=['ppo', 'random', 'reactive'], default='ppo')
    p.add_argument('--model', default='runs/ppo/final.zip')
    p.add_argument('--episodes', type=int, default=10)
    p.add_argument('--seed', type=int, default=123)
    p.add_argument('--out', default='runs/evaluation.csv')
    a = p.parse_args()
    if a.episodes < 1:
        p.error('--episodes must be positive')
    model = PPO.load(a.model, device='cpu') if a.policy == 'ppo' else None
    path = Path(a.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    env = MappingEnv(log_dir=path.parent/'eval_slam')
    rng = np.random.default_rng(a.seed)
    try:
        with path.open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=['policy','episode','return','steps','added_area_m2','safety_termination','data_timeout'])
            writer.writeheader()
            for episode in range(a.episodes):
                obs, _ = env.reset(seed=a.seed+episode)
                total, done = 0., False
                while not done:
                    if model is not None:
                        action, _ = model.predict(obs, deterministic=True)
                    elif a.policy == 'random':
                        action = rng.uniform(-1, 1, size=2).astype(np.float32)
                    else:
                        # Front is the centre of the [-pi/2,+pi/2] scan.
                        scan = obs[:36]
                        blocked = scan[12:24].min()*2. < .7
                        turn = 1. if scan[24:].mean() > scan[:12].mean() else -1.
                        action = np.array([-1. if blocked else 1., turn if blocked else 0.], dtype=np.float32)
                    obs, reward, terminated, truncated, info = env.step(action)
                    total += reward
                    done = terminated or truncated
                row = dict(policy=a.policy, episode=episode, **{'return':total}, steps=info['steps'],
                           added_area_m2=info['episode_added_area_m2'],
                           safety_termination=info['safety_termination'],
                           data_timeout=info.get('data_timeout', False))
                writer.writerow(row)
                if env.grid is not None:
                    stem = path.with_name(f'{path.stem}_episode_{episode}')
                    image_path, metadata_path = save_occupancy_map(env.grid, stem)
                    print('Saved map:', image_path, metadata_path)
                file.flush()
                print(row)
    finally:
        env.close()


if __name__ == '__main__':
    main()
