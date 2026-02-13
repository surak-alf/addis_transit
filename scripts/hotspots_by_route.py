import xml.etree.ElementTree as ET
from collections import defaultdict

# ----------------------------
# LOAD EDGE DELAY DATA
# ----------------------------
edge_tree = ET.parse("../outputs/edge_delay.xml")
edge_root = edge_tree.getroot()

edge_wait = defaultdict(float)

for interval in edge_root.findall("interval"):
    for e in interval.findall("edge"):
        edge_id = e.get("id")
        waiting = float(e.get("waitingTime", 0))
        edge_wait[edge_id] += waiting

# ----------------------------
# LOAD VEHICLE ROUTES
# ----------------------------
veh_tree = ET.parse("../outputs/vehroute.xml")
veh_root = veh_tree.getroot()

route_edges = defaultdict(list)

for veh in veh_root.findall("vehicle"):
    vid = veh.get("id")

    # extract route key from vehicle id
    route_key = vid.split("_")[0]

    route = veh.find("route")
    if route is not None:
        edges = route.get("edges").split()
        route_edges[route_key].extend(edges)

# ----------------------------
# COMPUTE HOTSPOTS PER ROUTE
# ----------------------------
print("\n=== HOTSPOTS BY TRANSIT ROUTE ===")

for r, edges in route_edges.items():

    scores = defaultdict(float)

    for e in edges:
        if e in edge_wait:
            scores[e] += edge_wait[e]

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    print(f"\nROUTE {r} — TOP DELAY EDGES")

    for edge_id, wait in ranked[:10]:
        print(f"  {edge_id:>12}   total_wait={wait:.1f}s")
