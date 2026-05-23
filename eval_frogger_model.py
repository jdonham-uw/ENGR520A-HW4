import argparse
import random
import time

import ale_py
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from gymnasium.wrappers import AtariPreprocessing, FrameStackObservation


gym.register_envs(ale_py)


def make_env(render_mode=None):
    env = gym.make(
        "ALE/Frogger-v5",
        render_mode=render_mode,
        frameskip=1,
    )

    env = AtariPreprocessing(
        env,
        screen_size=84,
        grayscale_obs=True,
        frame_skip=4,
        scale_obs=False,
        terminal_on_life_loss=True
    )

    env = FrameStackObservation(env, stack_size=4)

    return env


class DQN(nn.Module):
    def __init__(self, num_actions):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=8, stride=4),
            nn.ReLU(),

            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),

            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),

            nn.Flatten(),

            nn.Linear(64 * 7 * 7, 512),
            nn.ReLU(),

            nn.Linear(512, num_actions),
        )

    def forward(self, x):
        return self.net(x)


class PPOActorCritic(nn.Module):
    def __init__(self, num_actions):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=8, stride=4),
            nn.ReLU(),

            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),

            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),

            nn.Flatten(),
        )

        self.shared = nn.Sequential(
            nn.Linear(64 * 7 * 7, 512),
            nn.ReLU(),
        )

        self.policy_head = nn.Linear(512, num_actions)
        self.value_head = nn.Linear(512, 1)

    def forward(self, x):
        x = x.float() / 255.0

        features = self.cnn(x)
        features = self.shared(features)

        logits = self.policy_head(features)
        value = self.value_head(features).squeeze(-1)

        return logits, value


def load_model(model_path, algo, device, num_actions):
    if algo == "dqn":
        model = DQN(num_actions).to(device)
    elif algo == "ppo":
        model = PPOActorCritic(num_actions).to(device)
    else:
        raise ValueError(f"Unknown algo: {algo}")

    state_dict = torch.load(model_path, map_location=device)

    # Handles either a plain state_dict or a checkpoint dictionary.
    if isinstance(state_dict, dict):
        if "online_net" in state_dict:
            state_dict = state_dict["online_net"]
        elif "model" in state_dict:
            state_dict = state_dict["model"]

    model.load_state_dict(state_dict)
    model.eval()

    return model


def choose_action(model, state, algo, device, epsilon=0.0):
    if random.random() < epsilon:
        # This gets overridden by caller if needed.
        return None

    state_tensor = torch.from_numpy(np.array(state)).to(device).unsqueeze(0)

    with torch.inference_mode():
        if algo == "dqn":
            # DQN model expects normalized float input.
            state_tensor = state_tensor.float() / 255.0
            q_values = model(state_tensor)
            action = int(torch.argmax(q_values, dim=1).item())

        elif algo == "ppo":
            # PPO model handles /255.0 internally.
            logits, value = model(state_tensor)

            # sampled
            dist = Categorical(logits=logits)
            action = int(dist.sample().item())

            #greedy
            # action = int(torch.argmax(logits, dim=1).item())

        else:
            raise ValueError(f"Unknown algo: {algo}")

    return action


def run_episode(model, algo, device, render_mode=None, epsilon=0.0, sleep=0.0):
    env = make_env(render_mode=render_mode)

    state, info = env.reset()
    done = False
    total_reward = 0.0
    steps = 0

    while not done:
        action = choose_action(model, state, algo, device, epsilon=epsilon)

        if action is None:
            action = env.action_space.sample()

        state, reward, terminated, truncated, info = env.step(action)

        done = terminated or truncated
        total_reward += reward
        steps += 1

        if sleep > 0:
            time.sleep(sleep)

    env.close()

    return total_reward, steps


def evaluate_unrendered(model, algo, device, num_episodes, epsilon=0.0):
    rewards = []
    steps_list = []

    for i in range(num_episodes):
        reward, steps = run_episode(
            model=model,
            algo=algo,
            device=device,
            render_mode=None,
            epsilon=epsilon,
        )

        rewards.append(reward)
        steps_list.append(steps)

        print(
            f"Eval episode {i + 1:02d}/{num_episodes} | "
            f"Reward: {reward:.2f} | "
            f"Steps: {steps}"
        )

    rewards = np.array(rewards, dtype=np.float32)
    steps_list = np.array(steps_list, dtype=np.float32)

    stats = {
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "min_reward": float(np.min(rewards)),
        "max_reward": float(np.max(rewards)),
        "median_reward": float(np.median(rewards)),
        "mean_steps": float(np.mean(steps_list)),
        "std_steps": float(np.std(steps_list)),
    }

    return rewards, steps_list, stats


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to .pt model file, e.g. frogger_dqn3.pt",
    )

    parser.add_argument(
        "--algo",
        type=str,
        choices=["dqn", "ppo"],
        default="dqn",
        help="Which model architecture to load.",
    )

    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=20,
        help="Number of unrendered evaluation episodes.",
    )

    parser.add_argument(
        "--skip-visual",
        action="store_true",
        help="Skip the rendered visual evaluation episode.",
    )

    parser.add_argument(
        "--epsilon",
        type=float,
        default=0.0,
        help="Optional epsilon-randomness during eval. For pure greedy, use 0.0.",
    )

    parser.add_argument(
        "--sleep",
        type=float,
        default=0.0,
        help="Optional delay between rendered visual steps.",
    )

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Make a temp env only to get action count.
    temp_env = make_env(render_mode=None)
    num_actions = temp_env.action_space.n
    temp_env.close()

    print(f"Using device: {device}")
    print(f"Action count: {num_actions}")
    print(f"Loading model: {args.model}")
    print(f"Algorithm: {args.algo}")

    model = load_model(
        model_path=args.model,
        algo=args.algo,
        device=device,
        num_actions=num_actions,
    )

    if not args.skip_visual:
        print("\nRunning one rendered visual evaluation...")
        visual_reward, visual_steps = run_episode(
            model=model,
            algo=args.algo,
            device=device,
            render_mode="human",
            epsilon=args.epsilon,
            sleep=args.sleep,
        )

        print(
            f"Visual eval result | "
            f"Reward: {visual_reward:.2f} | "
            f"Steps: {visual_steps}"
        )

    print(f"\nRunning {args.eval_episodes} unrendered eval episodes...")
    rewards, steps_list, stats = evaluate_unrendered(
        model=model,
        algo=args.algo,
        device=device,
        num_episodes=args.eval_episodes,
        epsilon=args.epsilon,
    )

    print("\nEvaluation stats")
    print("----------------")
    print(f"Mean reward:   {stats['mean_reward']:.2f}")
    print(f"Std reward:    {stats['std_reward']:.2f}")
    print(f"Median reward: {stats['median_reward']:.2f}")
    print(f"Min reward:    {stats['min_reward']:.2f}")
    print(f"Max reward:    {stats['max_reward']:.2f}")
    print(f"Mean steps:    {stats['mean_steps']:.2f}")
    print(f"Std steps:     {stats['std_steps']:.2f}")

    print("\nRaw rewards:")
    print(rewards.tolist())


if __name__ == "__main__":
    main()