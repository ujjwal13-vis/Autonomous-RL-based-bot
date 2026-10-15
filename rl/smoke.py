"""Run two resets and a few actions before committing to a long training run."""
import numpy as np
from .env import MappingEnv


def main():
    env = MappingEnv(max_steps=10, log_dir='runs/smoke')
    try:
        for episode in range(2):
            obs, info = env.reset(seed=episode)
            assert env.observation_space.contains(obs), obs
            print('reset', episode, info)
            for _ in range(10):
                obs, reward, terminated, truncated, info = env.step(np.array([0., .3], dtype=np.float32))
                assert env.observation_space.contains(obs), obs
                assert np.isfinite(reward)
                print(info)
                if terminated or truncated:
                    break
    finally:
        env.close()


if __name__ == '__main__':
    main()
