import argparse
from pathlib import Path
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback
from .env import MappingEnv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, default=100000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--resume', help='Existing PPO zip checkpoint')
    parser.add_argument('--out', default='runs/ppo')
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error('--steps must be positive')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    raw = MappingEnv(log_dir=out)
    env = Monitor(raw, str(out/'training'), info_keywords=('episode_added_area_m2', 'safety_termination', 'data_timeout'))
    model = None
    try:
        model = (PPO.load(args.resume, env=env, device='cpu') if args.resume else
                 PPO('MlpPolicy', env, learning_rate=3e-4, n_steps=1024,
                     batch_size=64, gamma=.99, gae_lambda=.95, ent_coef=.01,
                     policy_kwargs={'net_arch': [128, 128]}, seed=args.seed,
                     verbose=1, device='cpu'))
        model.learn(total_timesteps=args.steps, reset_num_timesteps=not bool(args.resume),
                    callback=CheckpointCallback(save_freq=1000, save_path=str(out/'checkpoints'), name_prefix='ppo'))
        model.save(str(out/'final'))
    except KeyboardInterrupt:
        if model is not None:
            model.save(str(out/'interrupted'))
        print('Stopped; interrupted checkpoint may contain a partially collected rollout.')
    except Exception:
        if model is not None:
            model.save(str(out/'emergency'))
        raise
    finally:
        env.close()


if __name__ == '__main__':
    main()
