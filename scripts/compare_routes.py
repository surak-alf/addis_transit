import xml.etree.ElementTree as ET
from collections import defaultdict

tree = ET.parse("../outputs/tripinfo.xml")
root = tree.getroot()

routes = defaultdict(list)

for trip in root.findall("tripinfo"):
    vid = trip.get("id")
    dur = float(trip.get("duration"))
    loss = float(trip.get("timeLoss"))
    length = float(trip.get("routeLength"))

    # -------- route name extraction ----------
    # gtfs2pt usually embeds route id in vehicle id
    # adjust split if needed after first run
    route_key = vid.split("_")[0]
    routes[route_key].append((dur, loss, length))

print("\n=== ROUTE PERFORMANCE COMPARISON ===")

for r, vals in routes.items():
    durs = [v[0] for v in vals]
    losses = [v[1] for v in vals]
    lens = [v[2] for v in vals]

    avg_dur = sum(durs)/len(durs)
    avg_loss = sum(losses)/len(losses)
    avg_len = sum(lens)/len(lens)

    avg_speed_kmh = (avg_len/1000) / (avg_dur/3600)
    loss_pct = (avg_loss / avg_dur) * 100

    print(f"\nRoute: {r}")
    print(f" trips: {len(vals)}")
    print(f" avg duration: {avg_dur/60:.1f} min")
    print(f" avg length: {avg_len/1000:.2f} km")
    print(f" avg speed: {avg_speed_kmh:.1f} km/h")
    print(f" timeLoss: {avg_loss/60:.1f} min ({loss_pct:.1f}%)")

# -------- ranking --------

ranking = sorted(
    routes.items(),
    key=lambda x: sum(v[0] for v in x[1]) / len(x[1])
)

print("\n=== FASTEST ROUTES (by avg duration) ===")
for r, _ in ranking:
    avg = sum(v[0] for v in routes[r]) / len(routes[r])
    print(f"{r}: {avg/60:.1f} min")
