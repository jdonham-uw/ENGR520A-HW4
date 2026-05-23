import ale_py
import gymnasium as gym
import numpy as np
import random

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
        scale_obs=False,  # Converts observations to floats in [0, 1]
        terminal_on_life_loss=True
    )
 
    env = FrameStackObservation(env, stack_size=4)

    return env


class ReplayBuffer:
    def __init__(self, capacity, obs_shape):
        self.capacity = capacity
        self.obs_shape = obs_shape

        self.states = np.zeros((capacity, *obs_shape), dtype=np.uint8)
        self.next_states = np.zeros((capacity, *obs_shape), dtype=np.uint8)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)

        self.idx = 0
        self.size = 0

    def push(self, state, action, reward, next_state, done):
        self.states[self.idx] = state
        self.next_states[self.idx] = next_state
        self.actions[self.idx] = action
        self.rewards[self.idx] = reward
        self.dones[self.idx] = float(done)

        self.idx = (self.idx + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, device):
        indices = np.random.randint(0, self.size, size=batch_size)

        states = torch.from_numpy(self.states[indices]).to(device).float() / 255.0
        next_states = torch.from_numpy(self.next_states[indices]).to(device).float() / 255.0

        actions = torch.from_numpy(self.actions[indices]).to(device)
        rewards = torch.from_numpy(self.rewards[indices]).to(device)
        dones = torch.from_numpy(self.dones[indices]).to(device)

        return states, actions, rewards, next_states, dones

    def __len__(self):
        return self.size
    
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
    
class DQNAgent:
    def __init__(
        self,
        env,
        learning_rate=1e-4,
        gamma=0.99,
        initial_epsilon=1.0,
        final_epsilon=0.05,
        epsilon_decay_steps=100_000,
        buffer_size=100_000,
        batch_size=32,
        min_replay_size=10_000,
        target_update_frequency=1_000,
        device=None,
    ):
        self.env = env
        self.num_actions = env.action_space.n

        self.gamma = gamma
        self.batch_size = batch_size
        self.min_replay_size = min_replay_size
        self.target_update_frequency = target_update_frequency

        self.epsilon = initial_epsilon
        self.initial_epsilon = initial_epsilon
        self.final_epsilon = final_epsilon
        self.epsilon_decay_steps = epsilon_decay_steps

        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.online_net = DQN(self.num_actions).to(self.device)
        self.target_net = DQN(self.num_actions).to(self.device)

        # Start target network with same weights as online network
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.online_net.parameters(), lr=learning_rate)

        self.loss_fn = nn.SmoothL1Loss()

        obs_shape = env.observation_space.shape
        self.replay_buffer = ReplayBuffer(buffer_size, obs_shape)

        self.total_steps = 0
        self.losses = []
        self.episode_rewards = []

    def get_action(self, state):
        if random.random() < self.epsilon:
            return self.env.action_space.sample()

        state_tensor = torch.from_numpy(np.array(state)).to(self.device)

        state_tensor = state_tensor.float() / 255.0

        state_tensor = state_tensor.unsqueeze(0)

        with torch.inference_mode():
            q_values = self.online_net(state_tensor)

        return int(torch.argmax(q_values, dim=1).item())

    def update_epsilon(self):
        fraction = min(1.0, self.total_steps / self.epsilon_decay_steps)

        self.epsilon = self.initial_epsilon + fraction * (
            self.final_epsilon - self.initial_epsilon
        )

    def train_step(self):
        if len(self.replay_buffer) < self.min_replay_size:
            return None

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(
            self.batch_size,
            self.device,
        )

        # Q(s, a) from online network
        q_values = self.online_net(states)

        # Select Q-value 
        current_q = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            # Online network chooses best next action
            next_q_values_online = self.online_net(next_states)
            next_actions = next_q_values_online.argmax(dim=1)

            # Target network evaluates 
            next_q_values_target = self.target_net(next_states)
            selected_next_q = next_q_values_target.gather(
                1,
                next_actions.unsqueeze(1)
            ).squeeze(1)

            # Bellman 
            target_q = rewards + self.gamma * selected_next_q * (1.0 - dones)

        loss = self.loss_fn(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()

        # Gradient clipping helps stability
        torch.nn.utils.clip_grad_norm_(self.online_net.parameters(), max_norm=10.0)

        self.optimizer.step()

        self.losses.append(loss.item())

        if len(self.losses) > 10_000:
            self.losses = self.losses[-10_000:]
        
        return loss.item()

    def update_target_network(self):
        self.target_net.load_state_dict(self.online_net.state_dict())



env = make_env(render_mode=None)

agent = DQNAgent(
    env=env,
    learning_rate=1e-4,
    gamma=0.99,
    initial_epsilon=1.0,
    final_epsilon=0.01,
    epsilon_decay_steps=1_000_000,
    buffer_size=100_000,
    batch_size=32,
    min_replay_size=10_000,
    target_update_frequency=2_500,
)


train_frequency = 4

max_steps = 1_000_000
episode = 0

pbar = tqdm(total=max_steps)
pbar_update_freq = 100

while agent.total_steps < max_steps:
    state, info = env.reset()
    done = False
    episode_reward = 0.0

    while not done and agent.total_steps < max_steps:
        action = agent.get_action(state)

        next_state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        clipped_reward = np.sign(reward)

        agent.replay_buffer.push(
            np.array(state),
            action,
            clipped_reward,
            np.array(next_state),
            done,
        )

        if agent.total_steps % train_frequency == 0:
            loss = agent.train_step()

        state = next_state
        episode_reward += reward

        agent.total_steps += 1
        agent.update_epsilon()

        if agent.total_steps % agent.target_update_frequency == 0:
            agent.update_target_network()

        if agent.total_steps % pbar_update_freq == 0:
            pbar.update(pbar_update_freq)

    agent.episode_rewards.append(episode_reward)
    episode += 1

    if episode % 10 == 0:
        avg_reward = np.mean(agent.episode_rewards[-10:])
        print(
            f"Episode {episode} | "
            f"Steps: {agent.total_steps} | "
            f"Avg reward: {avg_reward:.2f} | "
            f"Epsilon: {agent.epsilon:.3f} | "
            f"Replay size: {len(agent.replay_buffer)}"
        )

pbar.close()

eval_env = make_env(render_mode="human")

state, info = eval_env.reset()
done = False
total_reward = 0.0

while not done:
    state_tensor = torch.from_numpy(np.array(state)).to(agent.device).float() / 255.0
    state_tensor = state_tensor.unsqueeze(0)

    with torch.inference_mode():
        q_values = agent.online_net(state_tensor)

    action = int(torch.argmax(q_values, dim=1).item())

    state, reward, terminated, truncated, info = eval_env.step(action)

    done = terminated or truncated
    total_reward += reward

print("Evaluation reward:", total_reward)

eval_env.close()

torch.save(agent.online_net.state_dict(), "frogger_dqn6.pt")