import xml.etree.ElementTree as ET
from collections import defaultdict

tree = ET.parse("../outputs/tripinfo.xml")
root = tree.getroot()

by_route = defaultdict(list)

for trip in root.findall("tripinfo"):
    vid = trip.get("id")
    dur = float(trip.get("duration"))
    loss = float(trip.get("timeLoss"))
    length = float(trip.get("routeLength"))

    route_key = vid.split("_")[0]   # adjust if needed
    by_route[route_key].append((dur, loss, length))

for r, vals in by_route.items():
    durs = [v[0] for v in vals]
    losses = [v[1] for v in vals]
    lens = [v[2] for v in vals]

    print("\nRoute:", r)
    print(" trips:", len(vals))
    print(" avg dur (min):", sum(durs)/len(durs)/60)
    print(" avg loss (min):", sum(losses)/len(losses)/60)
    print(" avg len (km):", sum(lens)/len(lens)/1000)
