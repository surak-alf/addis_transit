import os
import csv
import torch
import numpy as np
from datetime import datetime

from agent import DQNAgent
from sumo_env import SumoEnv
from config import MODEL_SAVE_PATH

# ============================
# Evaluation Configuration
# ============================

EVAL_EPISODES = 20
OUTPUT_DIR = "../outputs/metrics"
DETERMINISTIC = True  # disable exploration


# ============================
# Helper Functions
# ============================

def ensure_output_dir():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)


def save_metrics_to_csv(results):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = os.path.join(OUTPUT_DIR, f"evaluation_{timestamp}.csv")

    with open(filepath, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow([
            "Episode",
            "TotalReward",
            "AvgWaitTime",
            "TotalCO2",
            "HeadwayDeviation"
        ])

        for i, row in enumerate(results):
            writer.writerow([i] + list(row))

    print(f"\nEvaluation results saved to: {filepath}")


def compute_summary_statistics(results):
    results = np.array(results)

    mean_vals = np.mean(results, axis=0)
    std_vals = np.std(results, axis=0)

    print("\n===== EVALUATION SUMMARY =====")
    print(f"Mean Reward: {mean_vals[0]:.3f} ± {std_vals[0]:.3f}")
    print(f"Mean Avg Wait Time: {mean_vals[1]:.3f} ± {std_vals[1]:.3f}")
    print(f"Mean Total CO2: {mean_vals[2]:.3f} ± {std_vals[2]:.3f}")
    print(f"Mean Headway Dev: {mean_vals[3]:.3f} ± {std_vals[3]:.3f}")
    print("================================\n")


# ============================
# Main Evaluation Function
# ============================

def evaluate():

    ensure_output_dir()

    # Initialize environment
    env = SumoEnv()
    env.start()

    # Load trained model
    agent = DQNAgent()
    agent.policy_net.load_state_dict(torch.load(MODEL_SAVE_PATH))
    agent.policy_net.eval()

    results = []

    print("Starting evaluation...")

    for episode in range(EVAL_EPISODES):

        state = env.reset()
        done = False

        total_reward = 0
        cumulative_wait = 0
        cumulative_emissions = 0
        cumulative_headway_dev = 0
        steps = 0

        while not done:

            if DETERMINISTIC:
                with torch.no_grad():
                    state_tensor = torch.FloatTensor(state).unsqueeze(0).to(agent.device)
                    action = agent.policy_net(state_tensor).argmax().item()
            else:
                action = agent.select_action(state)

            next_state, reward, done = env.step(action)

            # Extract KPIs from environment
            wait_time = env.get_total_wait_time()
            emissions = env.get_total_emissions()
            headway_dev = env.get_headway_deviation()

            total_reward += reward
            cumulative_wait += wait_time
            cumulative_emissions += emissions
            cumulative_headway_dev += headway_dev
            steps += 1

            state = next_state

        avg_wait = cumulative_wait / max(steps, 1)

        results.append((
            total_reward,
            avg_wait,
            cumulative_emissions,
            cumulative_headway_dev
        ))

        print(f"Episode {episode+1}/{EVAL_EPISODES} completed.")

    env.close()

    save_metrics_to_csv(results)
    compute_summary_statistics(results)


# ============================
# Entry Point
# ============================

if __name__ == "__main__":
    evaluate()
