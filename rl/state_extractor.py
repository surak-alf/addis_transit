import traci
import numpy as np

def extract_state():
    state = []

    # Stop-level features
    stops = traci.busstop.getIDList()
    for stop in stops:
        waiting = traci.busstop.getPersonCount(stop)
        state.append(waiting)

    # Vehicle-level features
    vehicles = traci.vehicle.getIDList()
    for veh in vehicles:
        speed = traci.vehicle.getSpeed(veh)
        load = traci.vehicle.getPersonNumber(veh)
        state.extend([speed, load])

    # Pad or truncate to 112 dims
    if len(state) < 112:
        state += [0] * (112 - len(state))
    else:
        state = state[:112]

    return np.array(state, dtype=np.float32)
