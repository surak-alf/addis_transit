import torch
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import random

from dqn_model import DQN
from replay_buffer import ReplayBuffer
from config import (
    STATE_SIZE,
    ACTION_SIZE,
    GAMMA,
    LEARNING_RATE,
    BATCH_SIZE,
    BUFFER_CAPACITY,
    EPSILON_START,
    EPSILON_END,
    EPSILON_DECAY
)


class DQNAgent:

    def __init__(self):

        # ------------------------------------------------
        # Device
        # ------------------------------------------------
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # ------------------------------------------------
        # Networks
        # ------------------------------------------------
        self.policy_net = DQN(STATE_SIZE, ACTION_SIZE).to(self.device)
        self.target_net = DQN(STATE_SIZE, ACTION_SIZE).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        # ------------------------------------------------
        # Optimizer
        # ------------------------------------------------
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=LEARNING_RATE)

        # ------------------------------------------------
        # Replay Buffer
        # ------------------------------------------------
        self.buffer = ReplayBuffer(BUFFER_CAPACITY)
        self.batch_size = BATCH_SIZE

        # ------------------------------------------------
        # Exploration Parameters
        # ------------------------------------------------
        self.epsilon = EPSILON_START
        self.epsilon_min = EPSILON_END
        self.epsilon_decay = EPSILON_DECAY

        # ------------------------------------------------
        # Training Counters
        # ------------------------------------------------
        self.learn_step_counter = 0

    # =====================================================
    # Action Selection (Epsilon-Greedy)
    # =====================================================

    def select_action(self, state):

        if random.random() < self.epsilon:
            return random.randrange(ACTION_SIZE)

        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)

        with torch.no_grad():
            q_values = self.policy_net(state)

        return q_values.argmax().item()

    # =====================================================
    # Training Step
    # =====================================================

    def train(self):

        if len(self.buffer) < self.batch_size:
            return

        states, actions, rewards, next_states, dones = \
            self.buffer.sample(self.batch_size)

        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).unsqueeze(1).to(self.device)

        # Current Q values
        q_values = self.policy_net(states).gather(1, actions)

        # Target Q values
        with torch.no_grad():
            next_q_values = self.target_net(next_states).max(1)[0].unsqueeze(1)
            target_q = rewards + GAMMA * next_q_values * (1 - dones)

        # Loss
        loss = F.mse_loss(q_values, target_q)

        # Backprop
        self.optimizer.zero_grad()
        loss.backward()

        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 10)

        self.optimizer.step()

        # Decay epsilon
        self.epsilon = max(self.epsilon_min,
                           self.epsilon * self.epsilon_decay)

    # =====================================================
    # Target Network Update
    # =====================================================

    def update_target_network(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())
