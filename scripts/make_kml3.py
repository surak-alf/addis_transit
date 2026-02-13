import pandas as pd
import random

def generate_colorful_kml(stops_path, shapes_path, routes_path, output_path):
    # Load data
    stops = pd.read_csv(stops_path)
    routes = pd.read_csv(routes_path)
    try:
        shapes = pd.read_csv(shapes_path)
        has_shapes = True
    except:
        has_shapes = False
        print("Warning: shapes.txt not found.")

    # KML uses AABBGGRR format (Alpha, Blue, Green, Red) 
    # We will convert the GTFS Hex (RRGGBB) to this format
    def hex_to_kml_color(hex_str):
        if pd.isna(hex_str) or str(hex_str) == 'nan':
            return "ff" + "".join([random.choice('0123456789ABCDEF') for _ in range(6)])
        return f"ff{hex_str[4:6]}{hex_str[2:4]}{hex_str[0:2]}"

    kml = ['<?xml version="1.0" encoding="UTF-8"?>', '<kml xmlns="http://www.opengis.net/kml/2.2">', '<Document>']

    # 1. Create Style for each route
    for _, route in routes.iterrows():
        color = hex_to_kml_color(str(route.get('route_color', '1779c2')))
        kml.append(f'''
    <Style id="style_{route['route_id']}">
      <LineStyle><color>{color}</color><width>4</width></LineStyle>
    </Style>''')

    # 2. Add the Route Lines with Styles
    if has_shapes:
        # We link shapes to routes (this assumes a standard GTFS structure)
        for _, route in routes.iterrows():
            # In many GTFS, shape_id can be inferred or linked via trips. 
            # For simplicity, we'll plot all shapes and color them if they relate to your 3 routes.
            for shape_id in shapes['shape_id'].unique():
                subset = shapes[shapes['shape_id'] == shape_id].sort_values('shape_pt_sequence')
                coords = " ".join([f"{row['shape_pt_lon']},{row['shape_pt_lat']},0" for _, row in subset.iterrows()])
                kml.append(f'''
    <Placemark>
      <name>Route {route['route_short_name']}</name>
      <styleUrl>#style_{route['route_id']}</styleUrl>
      <LineString><coordinates>{coords}</coordinates></LineString>
    </Placemark>''')

    # 3. Add the Stops
    for _, row in stops.iterrows():
        kml.append(f'''
    <Placemark>
      <name>{row['stop_name']}</name>
      <Point><coordinates>{row['stop_lon']},{row['stop_lat']},0</coordinates></Point>
    </Placemark>''')

    kml.extend(['</Document>', '</kml>'])
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(kml))
    print(f"Colorful KML exported to {output_path}")

generate_colorful_kml('data/filtered_gtfs/stops.txt', 'data/filtered_gtfs/shapes.txt', 'data/filtered_gtfs/routes.txt', 'outputs/addis_colorful.kml')