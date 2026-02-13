import os
import csv
import numpy as np
from datetime import datetime

from sumo_env import SumoEnv

# ======================================
# Configuration
# ======================================

EVAL_EPISODES = 20
OUTPUT_DIR = "../outputs/metrics"

# Rule-Based thresholds
QUEUE_THRESHOLD = 20
HEADWAY_THRESHOLD = 120  # seconds


# ======================================
# Utility Functions
# ======================================

def ensure_output_dir():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)


def save_results(results, name):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = os.path.join(OUTPUT_DIR, f"{name}_{timestamp}.csv")

    with open(filepath, mode="w", newline="") as file:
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

    print(f"{name} results saved to: {filepath}")


def print_summary(results, name):
    results = np.array(results)
    mean_vals = np.mean(results, axis=0)
    std_vals = np.std(results, axis=0)

    print(f"\n===== {name} SUMMARY =====")
    print(f"Mean Reward: {mean_vals[0]:.3f} ± {std_vals[0]:.3f}")
    print(f"Mean Avg Wait: {mean_vals[1]:.3f} ± {std_vals[1]:.3f}")
    print(f"Mean Total CO2: {mean_vals[2]:.3f} ± {std_vals[2]:.3f}")
    print(f"Mean Headway Dev: {mean_vals[3]:.3f} ± {std_vals[3]:.3f}")
    print("================================\n")


# ======================================
# STATIC SCHEDULE BASELINE
# ======================================

def static_schedule_action():
    """
    Static baseline:
    Always choose neutral action (no headway or dwell adjustment).
    Action index assumed to represent:
    - headway = 0
    - dwell = 0
    """
    return 13  # middle of 27-action space


def run_static_baseline():
    print("\nRunning Static Schedule Baseline...")

    env = SumoEnv()
    env.start()

    results = []

    for episode in range(EVAL_EPISODES):
        state = env.reset()
        done = False

        total_reward = 0
        cumulative_wait = 0
        cumulative_emissions = 0
        cumulative_headway_dev = 0
        steps = 0

        while not done:
            action = static_schedule_action()
            next_state, reward, done = env.step(action)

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

        print(f"Static Episode {episode+1}/{EVAL_EPISODES} done.")

    env.close()

    save_results(results, "Static_Schedule")
    print_summary(results, "STATIC SCHEDULE")

    return results


# ======================================
# RULE-BASED REACTIVE CONTROL
# ======================================

def rule_based_action(env):
    """
    Heuristic control logic:
    - If queue > threshold → reduce headway
    - If headway deviation large → adjust
    - Otherwise maintain neutral
    """

    total_queue = 0
    for stop in env.get_stop_ids():
        total_queue += env.get_stop_queue(stop)

    headway_dev = env.get_headway_deviation()

    if total_queue > QUEUE_THRESHOLD:
        return 0  # decrease headway

    if headway_dev > HEADWAY_THRESHOLD:
        return 20  # adjust dwell/headway differently

    return 13  # neutral


def run_rule_based_baseline():
    print("\nRunning Rule-Based Baseline...")

    env = SumoEnv()
    env.start()

    results = []

    for episode in range(EVAL_EPISODES):
        state = env.reset()
        done = False

        total_reward = 0
        cumulative_wait = 0
        cumulative_emissions = 0
        cumulative_headway_dev = 0
        steps = 0

        while not done:
            action = rule_based_action(env)
            next_state, reward, done = env.step(action)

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

        print(f"Rule-Based Episode {episode+1}/{EVAL_EPISODES} done.")

    env.close()

    save_results(results, "Rule_Based")
    print_summary(results, "RULE-BASED CONTROL")

    return results


# ======================================
# Main
# ======================================

if __name__ == "__main__":
    ensure_output_dir()
    run_static_baseline()
    run_rule_based_baseline()
