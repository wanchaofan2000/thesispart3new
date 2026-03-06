from __future__ import annotations

import argparse
from pathlib import Path

import quadrotor  # noqa: F401
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.env_util import make_vec_env


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PPO on quadrotor point-goal task.")
    parser.add_argument("--env-id", type=str, default="pointgoal-v0")
    parser.add_argument("--total-timesteps", type=int, default=1_000_000)
    parser.add_argument("--n-envs", type=int, default=64)
    parser.add_argument("--episode-steps", type=int, default=800)
    parser.add_argument("--goal-range", type=float, default=1.2)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--n-steps", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--log-dir", type=str, default="models/ppo_pointgoal_box")
    parser.add_argument("--eval-freq", type=int, default=20_000)
    parser.add_argument("--eval-episodes", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    env_kwargs = {
        "max_episode_steps": args.episode_steps,
        "goal_position_range": args.goal_range,
    }

    train_env = make_vec_env(
        args.env_id,
        n_envs=args.n_envs,
        env_kwargs=env_kwargs,
    )

    eval_env = make_vec_env(
        args.env_id,
        n_envs=1,
        env_kwargs=env_kwargs,
    )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(log_dir / "best"),
        log_path=str(log_dir / "eval"),
        eval_freq=max(args.eval_freq // args.n_envs, 1),
        n_eval_episodes=args.eval_episodes,
        deterministic=True,
        render=False,
    )

    model = PPO(
        policy="MlpPolicy",
        env=train_env,
        learning_rate=args.learning_rate,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        tensorboard_log=str(log_dir / "tb"),
        verbose=1,
        device=args.device,
    )
    model.learn(total_timesteps=args.total_timesteps, callback=eval_callback)
    model.save(str(log_dir / "final_model"))

    train_env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
