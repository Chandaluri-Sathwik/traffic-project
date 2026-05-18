import requests
import csv
import sys

# --- Configuration ---
# Your local OSRM server URL
OSRM_URL = "http://localhost:5000/match/v1/driving/" 
# Assumes 'longitude' and 'latitude' columns in your input CSV
INPUT_CSV_FILE = "GpswithDocker.csv"  
OUTPUT_CSV_FILE = "snapped_coords.csv"
# OSRM typically limits requests to 100 coordinates
BATCH_SIZE = 100 
# Default search radius (in meters) for each point
SEARCH_RADIUS_METERS = 30 
# --- End Configuration ---


def read_coords_from_csv(filepath):
    """Reads coordinates from the input CSV file."""
    coords = []
    try:
        with open(filepath, mode='r', encoding='utf-8') as f:
            # Use DictReader to read based on column headers
            reader = csv.DictReader(f)
            if 'longitude' not in reader.fieldnames or 'latitude' not in reader.fieldnames:
                print(f"Error: CSV must contain 'longitude' and 'latitude' columns.")
                sys.exit(1)
                
            for row in reader:
                try:
                    # Append as a (lon, lat) tuple
                    coords.append((row['longitude'], row['latitude']))
                except KeyError:
                    print(f"Skipping row with missing data: {row}")
            print(f"Successfully read {len(coords)} coordinates from {filepath}")
            return coords
            
    except FileNotFoundError:
        print(f"Error: Input file not found at {filepath}")
        print("Please create this file and populate it with your coordinates.")
        # Create a dummy file for the user
        print("Creating a dummy 'input_coords.csv' for you...")
        with open(filepath, mode='w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['longitude', 'latitude'])
            writer.writerow(['80.270378', '13.083735'])
            writer.writerow(['80.270811', '13.083729'])
            writer.writerow(['80.271000', '13.083700'])
        sys.exit(1) # Exit so user can add their 200 points
    except Exception as e:
        print(f"An error occurred while reading the CSV: {e}")
        sys.exit(1)


def process_in_batches(all_coords):
    """Sends coordinates to OSRM in batches and collects snapped points."""
    all_snapped_points = []
    
    # Process in chunks of BATCH_SIZE
    for i in range(0, len(all_coords), BATCH_SIZE):
        batch_coords = all_coords[i:i + BATCH_SIZE]
        
        # OSRM needs at least 2 points for matching
        if len(batch_coords) < 2:
            print(f"Skipping final batch with {len(batch_coords)} point(s).")
            continue
            
        print(f"Processing batch {i // BATCH_SIZE + 1} ({len(batch_coords)} points)...")

        # Format for OSRM URL: lon1,lat1;lon2,lat2;...
        coords_str = ";".join([f"{lon},{lat}" for lon, lat in batch_coords])
        
        # Format for 'radiuses' param: r1;r2;r3;...
        # We'll use the same radius for all points in the batch
        radiuses_str = ";".join([str(SEARCH_RADIUS_METERS)] * len(batch_coords))

        # Set up the request parameters
        params = {
            'steps': 'false', # Set to true if you need turn-by-turn
            'geometries': 'geojson',
            'annotations': 'false', # Set to true if you need speed, duration, etc.
            'overview': 'full',
            'radiuses': radiuses_str
        }

        try:
            # Construct the full URL
            request_url = OSRM_URL + coords_str
            response = requests.get(request_url, params=params)
            data = response.json()

            if data.get('code') == 'Ok':
                print(f"Batch {i // BATCH_SIZE + 1} successfully matched!")
                
                # Extract the 1-to-1 snapped points from 'tracepoints'
                tracepoints = data.get('tracepoints', [])
                batch_snapped = []
                
                for point in tracepoints:
                    if point and 'location' in point:
                        # point['location'] is [longitude, latitude]
                        batch_snapped.append(point['location'])
                    else:
                        # This happens if a point could not be matched
                        batch_snapped.append(['NULL', 'NULL'])
                
                all_snapped_points.extend(batch_snapped)
                
            else:
                # OSRM returned an error (e.g., "NoSegment")
                print(f"Error from OSRM for batch {i // BATCH_SIZE + 1}: {data.get('message')}")
                # Add nulls for this batch to keep row count consistent
                all_snapped_points.extend([['ERROR', 'ERROR']] * len(batch_coords))

        except requests.exceptions.ConnectionError:
            print("\n" + "="*50)
            print("Error: Could not connect to the OSRM server.")
            print("Is it running? (Did you run the 'docker run ... osrm-routed' command?)")
            print("="*50)
            sys.exit(1) # Stop the script if we can't connect
        except Exception as e:
            print(f"An unexpected error occurred during batch {i // BATCH_SIZE + 1}: {e}")
            all_snapped_points.extend([['ERROR', 'ERROR']] * len(batch_coords))
            
    return all_snapped_points


def write_snapped_to_csv(filepath, snapped_points):
    """Writes the list of snapped points to the output CSV."""
    if not snapped_points:
        print("No snapped points to write.")
        return

    try:
        with open(filepath, mode='w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            # Write header
            writer.writerow(['snapped_lon', 'snapped_lat'])
            # Write data
            writer.writerows(snapped_points)
        print(f"\nSuccessfully wrote {len(snapped_points)} snapped points to {filepath}")
    except Exception as e:
        print(f"An error occurred while writing the output CSV: {e}")


# --- Main execution ---
if __name__ == "__main__":
    gps_coordinates = read_coords_from_csv(INPUT_CSV_FILE)
    if gps_coordinates:
        snapped_results = process_in_batches(gps_coordinates)
        write_snapped_to_csv(OUTPUT_CSV_FILE, snapped_results)