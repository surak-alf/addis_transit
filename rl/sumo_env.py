import traci
import numpy as np
from config import SUMO_BINARY, SUMO_CONFIG, DECISION_INTERVAL


class SumoEnv:

    def __init__(self):
        self.sumo_binary = SUMO_BINARY
        self.sumo_config = SUMO_CONFIG
        self.decision_interval = DECISION_INTERVAL
        self.sumo_process_started = False

    # =====================================================
    # SUMO CONTROL
    # =====================================================

    def start(self):
        if not self.sumo_process_started:
            traci.start([
                self.sumo_binary,
                "-c", self.sumo_config,
                "--start"
            ])
            self.sumo_process_started = True

    def reset(self):
        traci.load([
            "-c", self.sumo_config,
            "--start"
        ])
        return self.get_state()

    def close(self):
        if self.sumo_process_started:
            traci.close()
            self.sumo_process_started = False

    # =====================================================
    # STEP FUNCTION
    # =====================================================

    def step(self, action):

        buses = self.get_bus_ids()

        # Apply action
        for bus in buses:
            try:
                if action == 1:
                    traci.vehicle.setStop(
                        bus,
                        edgeID=traci.vehicle.getRoadID(bus),
                        pos=traci.vehicle.getLanePosition(bus),
                        duration=10
                    )
                elif action == 2:
                    traci.vehicle.setStop(
                        bus,
                        edgeID=traci.vehicle.getRoadID(bus),
                        pos=traci.vehicle.getLanePosition(bus),
                        duration=20
                    )
            except:
                continue

        # Advance simulation
        for _ in range(self.decision_interval):
            traci.simulationStep()

        next_state = self.get_state()
        reward = self.compute_reward()
        done = traci.simulation.getMinExpectedNumber() == 0

        return next_state, reward, done

    # =====================================================
    # STATE REPRESENTATION
    # =====================================================

    def get_state(self):

        total_wait = self.get_total_wait_time()
        total_emissions = self.get_total_emissions()
        headway_dev = self.get_headway_deviation()
        num_buses = len(self.get_bus_ids())

        state = [
            total_wait / 1000.0,
            total_emissions / 10000.0,
            headway_dev / 100.0,
            num_buses / 10.0,
        ]

        # Pad to length 10
        while len(state) < 10:
            state.append(0.0)

        return state

    # =====================================================
    # REWARD FUNCTION
    # =====================================================

    def compute_reward(self):

        total_wait = self.get_total_wait_time()
        total_emissions = self.get_total_emissions()
        headway_dev = self.get_headway_deviation()

        reward = (
            -0.001 * total_wait
            -0.0001 * total_emissions
            -0.01 * headway_dev
        )

        return reward

    # =====================================================
    # KPI FUNCTIONS
    # =====================================================

    def get_bus_ids(self):
        return [
            v for v in traci.vehicle.getIDList()
            if "bus" in traci.vehicle.getTypeID(v)
        ]

    def get_total_wait_time(self):
        total = 0
        for stop in traci.busstop.getIDList():
            total += traci.busstop.getPersonCount(stop)
        return total

    def get_total_emissions(self):
        total = 0
        for veh in traci.vehicle.getIDList():
            total += traci.vehicle.getCO2Emission(veh)
        return total

    def get_headway_deviation(self):

        buses = self.get_bus_ids()

        if len(buses) < 2:
            return 0

        positions = []
        for bus in buses:
            try:
                positions.append(traci.vehicle.getLanePosition(bus))
            except:
                continue

        if len(positions) < 2:
            return 0

        positions.sort()
        diffs = np.diff(positions)

        return np.std(diffs)
