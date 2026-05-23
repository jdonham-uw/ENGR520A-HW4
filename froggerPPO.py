import ale_py
import gymnasium as gym
import numpy as np

from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim

from gymnasium.wrappers import AtariPreprocessing, FrameStackObservation

gym.register_envs(ale_py)
torch.backends.cudnn.benchmark = True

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
    )

    env = FrameStackObservation(env, stack_size=4)

    return env

class PPOActorCritic(nn.Module):
    def __init__(self, num_actions):
        super().__init__()

        self.cnn = nn.Sequential(
            # Input: 4 x 84 x 84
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

        # Actor head: outputs action logits
        self.policy_head = nn.Linear(512, num_actions)

        # Critic head: outputs scalar state value
        self.value_head = nn.Linear(512, 1)

    def forward(self, x):
        x = x.float() / 255.0

        features = self.cnn(x)
        features = self.shared(features)

        logits = self.policy_head(features)
        value = self.value_head(features).squeeze(-1)

        return logits, value

    def get_action_and_value(self, x, action=None):
        logits, value = self.forward(x)

        dist = Categorical(logits=logits)

        if action is None:
            action = dist.sample()

        log_prob = dist.log_prob(action)
        entropy = dist.entropy()

        return action, log_prob, entropy, value
    
class PPORolloutBuffer:
    def __init__(self, rollout_steps, obs_shape, device):
        self.rollout_steps = rollout_steps
        self.obs_shape = obs_shape
        self.device = device

        self.states = np.zeros((rollout_steps, *obs_shape), dtype=np.uint8)
        self.actions = np.zeros(rollout_steps, dtype=np.int64)
        self.log_probs = np.zeros(rollout_steps, dtype=np.float32)
        self.rewards = np.zeros(rollout_steps, dtype=np.float32)
        self.dones = np.zeros(rollout_steps, dtype=np.float32)
        self.values = np.zeros(rollout_steps, dtype=np.float32)

        self.advantages = np.zeros(rollout_steps, dtype=np.float32)
        self.returns = np.zeros(rollout_steps, dtype=np.float32)

        self.ptr = 0

    def add(self, state, action, log_prob, reward, done, value):
        self.states[self.ptr] = np.array(state, dtype=np.uint8)
        self.actions[self.ptr] = action
        self.log_probs[self.ptr] = log_prob
        self.rewards[self.ptr] = reward
        self.dones[self.ptr] = float(done)
        self.values[self.ptr] = value

        self.ptr += 1

    def compute_advantages(self, last_value, gamma=0.99, gae_lambda=0.95):
        gae = 0.0

        for t in reversed(range(self.rollout_steps)):
            if t == self.rollout_steps - 1:
                next_nonterminal = 1.0 - self.dones[t]
                next_value = last_value
            else:
                next_nonterminal = 1.0 - self.dones[t]
                next_value = self.values[t + 1]

            delta = (
                self.rewards[t]
                + gamma * next_value * next_nonterminal
                - self.values[t]
            )

            gae = delta + gamma * gae_lambda * next_nonterminal * gae
            self.advantages[t] = gae

        self.returns = self.advantages + self.values

    def get_batches(self, batch_size):
        indices = np.arange(self.rollout_steps)
        np.random.shuffle(indices)

        for start in range(0, self.rollout_steps, batch_size):
            batch_idx = indices[start:start + batch_size]

            states = torch.from_numpy(self.states[batch_idx]).to(self.device)
            actions = torch.from_numpy(self.actions[batch_idx]).to(self.device)
            old_log_probs = torch.from_numpy(self.log_probs[batch_idx]).to(self.device)
            advantages = torch.from_numpy(self.advantages[batch_idx]).to(self.device)
            returns = torch.from_numpy(self.returns[batch_idx]).to(self.device)

            yield states, actions, old_log_probs, advantages, returns

    def reset(self):
        self.ptr = 0

class PPOAgent:
    def __init__(
        self,
        env,
        learning_rate=2.5e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_coef=0.1,
        value_coef=0.5,
        entropy_coef=0.01,
        max_grad_norm=0.5,
        rollout_steps=2048,
        batch_size=256,
        update_epochs=4,
        device=None,
    ):
        self.env = env
        self.num_actions = env.action_space.n

        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_coef = clip_coef
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm

        self.rollout_steps = rollout_steps
        self.batch_size = batch_size
        self.update_epochs = update_epochs

        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.model = PPOActorCritic(self.num_actions).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate, eps=1e-5)

        obs_shape = env.observation_space.shape
        self.buffer = PPORolloutBuffer(
            rollout_steps=rollout_steps,
            obs_shape=obs_shape,
            device=self.device,
        )

        self.total_steps = 0
        self.episode_rewards = []
        self.losses = []

    def get_action(self, state):

        state_tensor = torch.from_numpy(np.array(state)).to(self.device).unsqueeze(0)

        with torch.inference_mode():
            action, log_prob, entropy, value = self.model.get_action_and_value(
                state_tensor
            )

        return (
            int(action.item()),
            float(log_prob.item()),
            float(value.item()),
        )

    def update(self):
        advantages_tensor = torch.from_numpy(self.buffer.advantages).to(self.device)

        # Normalize advantages for more stable updates
        adv_mean = advantages_tensor.mean().item()
        adv_std = advantages_tensor.std().item() + 1e-8

        self.buffer.advantages = (
            (self.buffer.advantages - adv_mean) / adv_std
        ).astype(np.float32)

        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        num_batches = 0

        for _ in range(self.update_epochs):
            for states, actions, old_log_probs, advantages, returns in self.buffer.get_batches(
                self.batch_size
            ):
                _, new_log_probs, entropy, new_values = self.model.get_action_and_value(
                    states,
                    actions,
                )

                # Probability ratio:
                # exp(new_log_prob - old_log_prob)
                ratio = torch.exp(new_log_probs - old_log_probs)

                unclipped_policy_loss = -advantages * ratio
                clipped_policy_loss = -advantages * torch.clamp(
                    ratio,
                    1.0 - self.clip_coef,
                    1.0 + self.clip_coef,
                )

                policy_loss = torch.max(
                    unclipped_policy_loss,
                    clipped_policy_loss,
                ).mean()

                value_loss = 0.5 * ((new_values - returns) ** 2).mean()

                entropy_loss = entropy.mean()

                loss = (
                    policy_loss
                    + self.value_coef * value_loss
                    - self.entropy_coef * entropy_loss
                )

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.max_grad_norm,
                )
                self.optimizer.step()

                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += entropy_loss.item()
                num_batches += 1

        avg_policy_loss = total_policy_loss / max(1, num_batches)
        avg_value_loss = total_value_loss / max(1, num_batches)
        avg_entropy = total_entropy / max(1, num_batches)

        self.losses.append(
            {
                "policy_loss": avg_policy_loss,
                "value_loss": avg_value_loss,
                "entropy": avg_entropy,
            }
        )

        if len(self.losses) > 10_000:
            self.losses = self.losses[-10_000:]

class DQN(nn.Module):
    def __init__(self, num_actions):
        super().__init__()

        self.net = nn.Sequential(
            # Input: 4 x 84 x 84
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
    



env = make_env(render_mode=None)

agent = PPOAgent(
    env=env,
    learning_rate=2.5e-4,
    gamma=0.99,
    gae_lambda=0.95,
    clip_coef=0.1,
    value_coef=0.5,
    entropy_coef=0.01,
    max_grad_norm=0.5,
    rollout_steps=2048,
    batch_size=256,
    update_epochs=4,
)

print("Using device:", agent.device)

max_steps = 500_000

state, info = env.reset()
episode_reward = 0.0
episode = 0

pbar = tqdm(total=max_steps)
pbar_update_freq = 100

while agent.total_steps < max_steps:
    agent.buffer.reset()

    # Collect one rollout
    for step in range(agent.rollout_steps):
        action, log_prob, value = agent.get_action(state)

        next_state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        clipped_reward = np.sign(reward)

        agent.buffer.add(
            state=state,
            action=action,
            log_prob=log_prob,
            reward=clipped_reward,
            done=done,
            value=value,
        )

        state = next_state
        episode_reward += reward
        agent.total_steps += 1

        if agent.total_steps % pbar_update_freq == 0:
            pbar.update(pbar_update_freq)

        if done:
            agent.episode_rewards.append(episode_reward)
            episode += 1

            state, info = env.reset()
            episode_reward = 0.0

            if episode % 10 == 0:
                avg_reward = np.mean(agent.episode_rewards[-10:])
                print(
                    f"Episode {episode} | "
                    f"Steps: {agent.total_steps} | "
                    f"Avg reward: {avg_reward:.2f}"
                )

        if agent.total_steps >= max_steps:
            break

    # Bootstrap from last state for GAE
    state_tensor = torch.from_numpy(np.array(state)).to(agent.device).unsqueeze(0)

    with torch.inference_mode():
        _, last_value = agent.model.forward(state_tensor)

    last_value = float(last_value.item())

    agent.buffer.compute_advantages(
        last_value=last_value,
        gamma=agent.gamma,
        gae_lambda=agent.gae_lambda,
    )

    agent.update()

pbar.close()
env.close()

torch.save(agent.model.state_dict(), "frogger_PPO.pt")

eval_env = make_env(render_mode="human")

agent.model.eval()

state, info = eval_env.reset()
done = False
total_reward = 0.0

while not done:
    state_tensor = torch.from_numpy(np.array(state)).to(agent.device).unsqueeze(0)

    with torch.inference_mode():
        logits, value = agent.model(state_tensor)
        action = int(torch.argmax(logits, dim=1).item())

    state, reward, terminated, truncated, info = eval_env.step(action)

    done = terminated or truncated
    total_reward += reward

print("Evaluation reward:", total_reward)

eval_env.close()