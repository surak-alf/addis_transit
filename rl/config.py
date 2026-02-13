import os

# ==================================================
# SUMO Configuration
# ==================================================

# Use GUI for debugging, use "sumo" for faster training
SUMO_BINARY = "sumo-gui"   # change to "sumo" for headless training

# Path to SUMO config file (adjust if needed)
SUMO_CONFIG = os.path.join("..", "simulation.sumocfg")

# Decision interval (seconds between RL actions)
DECISION_INTERVAL = 30


# ==================================================
# RL Hyperparameters
# ==================================================

ACTION_DIM = 3
STATE_SIZE = 10          # adjust if your state vector size differs
ACTION_SIZE = 27         # 3x3x3 action design from earlier

GAMMA = 0.99
LEARNING_RATE = 1e-3
BATCH_SIZE = 64
BUFFER_CAPACITY = 100000
TARGET_UPDATE_FREQ = 1000

EPSILON_START = 1.0
EPSILON_END = 0.05
EPSILON_DECAY = 0.995

NUM_EPISODES = 100
EPISODES = NUM_EPISODES

MODEL_SAVE_PATH = "../outputs/models/dqn_model.pth"
