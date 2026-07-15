from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("SUMO_HOME", "H:\\SUMO")

import gymnasium as gym
import stable_baselines3
import sumolib
import torch
import traci
from stable_baselines3 import PPO


def main() -> None:
    print("stable_baselines3", stable_baselines3.__version__)
    print("torch", torch.__version__)
    print("gymnasium", gym.__version__)
    print("sumolib", getattr(sumolib, "__version__", "ok"))
    print("traci import ok")

    env = gym.make("CartPole-v1")
    model = PPO(
        "MlpPolicy",
        env,
        n_steps=64,
        batch_size=32,
        n_epochs=1,
        learning_rate=0.001,
        verbose=0,
    )
    model.learn(total_timesteps=128)
    env.close()
    print("SB3 PPO smoke test passed.")


if __name__ == "__main__":
    main()
