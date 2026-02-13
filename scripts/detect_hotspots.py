import xml.etree.ElementTree as ET

tree = ET.parse("../outputs/edge_delay.xml")
root = tree.getroot()

edges = []

for interval in root.findall("interval"):
    for e in interval.findall("edge"):
        edge_id = e.get("id")
        speed = float(e.get("speed", 0))
        traveltime = float(e.get("traveltime", 0))
        waiting = float(e.get("waitingTime", 0))
        entered = float(e.get("entered", 0))

        if entered > 0:
            edges.append((edge_id, speed, traveltime, waiting, entered))

# rank by waiting time
edges.sort(key=lambda x: x[3], reverse=True)

print("\n=== TOP DELAY HOTSPOTS ===")
for e in edges[:15]:
    print(f"edge={e[0]}  waiting={e[3]:.1f}s  speed={e[1]:.2f}  vehicles={e[4]}")
