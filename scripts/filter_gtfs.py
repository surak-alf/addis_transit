import pandas as pd
from pathlib import Path

RAW = Path("data/raw_gtfs")
OUT = Path("data/filtered_gtfs")
OUT.mkdir(parents=True, exist_ok=True)

# We filter using route_short_name (correct for your GTFS)
TARGET_SHORT_NAMES = ["AB097", "AB101", "AB049"]

# -------------------
# 1. ROUTES
# -------------------
routes = pd.read_csv(RAW / "routes.txt")

filtered_routes = routes[
    routes["route_short_name"].isin(TARGET_SHORT_NAMES)
]

route_ids = filtered_routes["route_id"].unique()
print("Selected route_ids:", route_ids)

filtered_routes.to_csv(OUT / "routes.txt", index=False)

# -------------------
# 2. TRIPS
# -------------------
trips = pd.read_csv(RAW / "trips.txt")
filtered_trips = trips[trips["route_id"].isin(route_ids)]
trip_ids = filtered_trips["trip_id"].unique()

filtered_trips.to_csv(OUT / "trips.txt", index=False)

# -------------------
# 3. STOP TIMES
# -------------------
stop_times = pd.read_csv(RAW / "stop_times.txt")
filtered_stop_times = stop_times[stop_times["trip_id"].isin(trip_ids)]
stop_ids = filtered_stop_times["stop_id"].unique()

filtered_stop_times.to_csv(OUT / "stop_times.txt", index=False)

# -------------------
# 4. STOPS
# -------------------
stops = pd.read_csv(RAW / "stops.txt")
filtered_stops = stops[stops["stop_id"].isin(stop_ids)]

filtered_stops.to_csv(OUT / "stops.txt", index=False)

# -------------------
# 5. SHAPES (if exists)
# -------------------
shapes_file = RAW / "shapes.txt"
if shapes_file.exists():
    shapes = pd.read_csv(shapes_file)
    shape_ids = filtered_trips["shape_id"].dropna().unique()
    filtered_shapes = shapes[shapes["shape_id"].isin(shape_ids)]
    filtered_shapes.to_csv(OUT / "shapes.txt", index=False)

print("✅ GTFS filtering complete.")
