import xml.etree.ElementTree as ET

tree = ET.parse("../outputs/edge_delay.xml")
root = tree.getroot()

#edges = []
records = []

for interval in root.findall("interval"):
    for e in interval.findall("edge"):
        edge_id = e.get("id")
        waiting = float(e.get("waitingTime", 0))
        speed = float(e.get("speed", 0))
        entered = float(e.get("entered", 0))
        traveltime = float(e.get("traveltime", 0))

        # keep only edges actually used by vehicles
        if entered > 0:
            records.append((edge_id, waiting, speed, traveltime, entered))

# sort by waiting time (delay indicator)
records.sort(key=lambda x: x[1], reverse=True)

print("\n=== TOP BUS DELAY HOTSPOTS ===\n")

for r in records[:20]:
    print(
        f"edge={r[0]:>12} | waiting={r[1]:7.1f}s | "
        f"speed={r[2]:5.2f} m/s | travelTime={r[3]:6.1f}s | vehicles={int(r[4])}"
    )
