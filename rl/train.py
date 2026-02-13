import os
import torch
import random
import numpy as np

from agent import DQNAgent
from sumo_env import SumoEnv
from config import EPISODES, MODEL_SAVE_PATH


# ==========================================
# Reproducibility
# ==========================================

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)


# ==========================================
# Ensure model directory exists
# ==========================================

os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)


# ==========================================
# Training Loop
# ==========================================

def train():

    env = SumoEnv()
    agent = DQNAgent()

    reward_history = []   # ← NEW: store rewards

    try:
        print("Starting SUMO...")
        env.start()

        for episode in range(EPISODES):

            state = env.reset()
            done = False
            total_reward = 0
            step_count = 0

            while not done:

                action = agent.select_action(state)

                next_state, reward, done = env.step(action)

                # Store transition
                agent.buffer.push(state, action, reward, next_state, done)

                # Train only if buffer has enough samples
                if len(agent.buffer) > agent.batch_size:
                    agent.train()

                state = next_state
                total_reward += reward
                step_count += 1

            # Store episode reward
            reward_history.append(total_reward)

            # Update target network periodically
            if episode % 5 == 0:
                agent.update_target_network()

            # Compute moving average (last 10 episodes)
            if episode >= 9:
                avg_reward = np.mean(reward_history[-10:])
                avg_text = f"{avg_reward:.2f}"
            else:
                avg_text = "N/A"

            print(f"Episode {episode+1}/{EPISODES} | "
                  f"Steps: {step_count} | "
                  f"Reward: {total_reward:.2f} | "
                  f"MovingAvg(10): {avg_text} | "
                  f"Epsilon: {agent.epsilon:.3f}")

        # Save final model
        torch.save(agent.policy_net.state_dict(), MODEL_SAVE_PATH)
        print(f"\nModel saved to: {MODEL_SAVE_PATH}")

    except Exception as e:
        print("\nTraining crashed with error:")
        print(e)

    finally:
        print("Closing SUMO safely...")
        env.close()


# ==========================================

if __name__ == "__main__":
    train()
