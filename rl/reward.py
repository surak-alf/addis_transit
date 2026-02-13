def compute_reward(wait_time, emissions, headway_dev):
    # Normalize externally if needed
    w1, w2, w3 = 0.5, 0.3, 0.2
    reward = -(w1 * wait_time + w2 * emissions + w3 * headway_dev)
    return reward
