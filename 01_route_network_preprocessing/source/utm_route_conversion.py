import asyncio
import httpx
import pandas as pd
from datetime import datetime
import csv
import os

API_KEY = "AIzaSyDP0NKmvAQJx-uKAg0bZo1bzuLxh6sOLKE"
merged_segments = pd.read_csv("final routes 125.csv")

def log_to_csv(name, current_time, usual_time, route_code, sent_for_confirmation, filename='final125log.csv'):
    congestion_ratio = current_time / usual_time if usual_time > 0 else 0
    file_exists = os.path.isfile(filename)
    with open(filename, 'a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow([
                'timestamp',
                'road_name',
                'current_time',
                'usual_time',
                'congestion_ratio',
                'route_code',
                'sentForConfirmation'
            ])
        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            name,
            f"{current_time:.2f}",
            f"{usual_time:.2f}",
            f"{congestion_ratio:.2f}",
            route_code,
            sent_for_confirmation
        ])

async def get_travel_times(client, startlat, startlon, endlat, endlon):
    url = "https://maps.googleapis.com/maps/api/distancematrix/json"
    params = {
        'origins': f"{startlat},{startlon}",
        'destinations': f"{endlat},{endlon}",
        'departure_time': 'now',
        'key': API_KEY
    }
    try:
        response = await client.get(url, params=params, timeout=30)
        data = response.json()
        if data['status'] == 'OK' and data['rows'][0]['elements'][0]['status'] == 'OK':
            element = data['rows'][0]['elements'][0]
            return element["duration_in_traffic"]["value"] / 60, element["duration"]["value"] / 60
        else:
            print(f"API returned error for {startlat},{startlon} → {endlat},{endlon}: {data}")
        return None, None
    except Exception as e:
        print(f"Error getting travel times: {e}")
        return None, None

async def process_segment(client, segment):
    startlat = segment['start_lat']
    startlon = segment['start_lon']
    endlat = segment['end_lat']
    endlon = segment['end_lon']
    name = segment['name']
    route_code = segment['route_id']

    current_time, usual_time = await get_travel_times(client, startlat, startlon, endlat, endlon)
    if current_time and usual_time:
        log_to_csv(name, current_time, usual_time, route_code, sent_for_confirmation=0)
        if current_time > usual_time * 1.5:
            print(f"🔍 {name}: potential congestion detected, starting 3-minute confirmation...")
            confirm_count = 0
            for i in range(3):
                await asyncio.sleep(60)
                c_time, u_time = await get_travel_times(client, startlat, startlon, endlat, endlon)
                if c_time and u_time:
                    # Write to both logs, marking as confirmation
                    log_to_csv(name, c_time, u_time, route_code, sent_for_confirmation=1)
                    log_to_csv(name, c_time, u_time, route_code, sent_for_confirmation=1, filename='congestiondatapoints.csv')
                    if c_time > u_time * 1.5:
                        confirm_count += 1
                print(f"🔄 {name}: confirmation check {i+1}/3 done (current ratio: {c_time/u_time:.2f} if available)")

            if confirm_count >= 2:
                print(f"🚨 Confirmed congestion on {name} (Confirmed {confirm_count}/3 times)")

async def main():
    async with httpx.AsyncClient() as client:
        while True:
            start_time = datetime.now()
            print(f"\n⏰ Starting polling cycle at {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
            tasks = [process_segment(client, segment) for _, segment in merged_segments.iterrows()]
            await asyncio.gather(*tasks)
            end_time = datetime.now()
            elapsed = (end_time - start_time).total_seconds()
            sleep_time = max(0, 900 - elapsed)
            print(f"✅ Polling cycle completed at {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"🕒 Sleeping for {sleep_time:.2f} seconds to align to 15-minute cycles..\n")
            await asyncio.sleep(sleep_time)

if __name__ == "__main__":
    asyncio.run(main())
