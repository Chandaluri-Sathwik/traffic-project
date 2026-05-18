import cv2
import json
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
import math
import time
import csv

# -------------------------------
# CONFIGURATION
# -------------------------------
VIDEO_PATH = "hp_petrol_recording_20250915_085909.mp4"
POLYGON_JSON = "polygon_count.json"
OUTPUT_VIDEO = "output_final_analysis.mp4" 
OUTPUT_CSV_PATH = "congestion_data_final.csv"
HOMOGRAPHY_PATH = "homography_matrix.npy"

# --- MODEL SETTINGS ---
# Using Extra Large model for maximum accuracy on powerful PC
MODEL_PATH = "yolov8x.pt" 
CONF_THRESHOLD = 0.35        # Lower threshold to catch small objects

# --- PERFORMANCE SETTINGS ---
# Process EVERY frame for maximum accuracy since you have a fast PC
PROCESS_EVERY_N_FRAMES = 1   
AGGREGATE_EVERY_N_SECONDS = 1 # Write to CSV every 1 second
STOPPED_SPEED_THRESHOLD = 5  # Below 5 km/h is "Stopped"

# --- REAL WORLD CALIBRATION (USER MUST VERIFY) ---
ROAD_SEGMENT_LENGTH_KM = 0.04  # 40 meters
POLYGON_AREA_PIXELS = 158961   # From getArea.py

# --- TRAFFIC CONSTANTS ---
PCU_FACTORS = {
    "car": 1.0, "motorcycle": 0.5, "bus": 3.5, "truck": 3.5, "vehicle": 1.0
}
VEHICLE_CLASSES = ["car", "truck", "bus", "motorcycle", "vehicle"]

# -------------------------------
# INITIALIZATION
# -------------------------------
print(f"Loading model: {MODEL_PATH}...")
model = YOLO(MODEL_PATH)

try:
    with open(POLYGON_JSON, "r") as f:
        polygons = json.load(f)
    H = np.load(HOMOGRAPHY_PATH)
    print("Config files loaded successfully.")
except FileNotFoundError as e:
    print(f"FATAL ERROR: Missing file. {e}")
    exit()

# --- Helper Functions ---
mask = None
def create_polygon_mask(frame_shape):
    global mask
    if mask is None:
        h, w = frame_shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        for poly in polygons:
            pts = np.array(poly, np.int32)
            cv2.fillPoly(mask, [pts], 255)
    return mask

def convert_pixel_to_real(pixel_coord, matrix):
    pixel_point_3d = np.array([[pixel_coord]], dtype='float32')
    real_world_point_3d = cv2.perspectiveTransform(pixel_point_3d, matrix)
    return real_world_point_3d[0][0] if real_world_point_3d is not None else (None, None)

# --- Tracker Setup ---
tracker = DeepSort(max_age=30, max_iou_distance=0.7, n_init=3)

# --- Video Setup ---
cap = cv2.VideoCapture(VIDEO_PATH)
fps = cap.get(cv2.CAP_PROP_FPS)
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# --- Video Writer ---
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (frame_width, frame_height))

# --- CSV Setup ---
csv_file = open(OUTPUT_CSV_PATH, 'w', newline='')
csv_writer = csv.writer(csv_file)
csv_headers = [
    "Timestamp_s", 
    "Space_Mean_Speed_kmh", 
    "Speed_Variance",        # <--- NEW PARAMETER
    "Avg_Dwell_Time_s",      # <--- NEW PARAMETER
    "Total_Vehicle_Count", 
    "PCU_Count", 
    "PCU_Density_per_km", 
    "Percent_Vehicles_Stopped", 
    "Pixel_Occupancy_Percent"
]
for v_class in VEHICLE_CLASSES:
    csv_headers.append(f"{v_class}_Count")
csv_writer.writerow(csv_headers)
print(f"Saving data to {OUTPUT_CSV_PATH}...")

# --- STATE VARIABLES ---
track_history = {} 
track_speeds = {} 
track_dwell_times = {} # Stores cumulative stopped time for each track ID
last_aggregation_time = 0.0
current_frame_vehicle_data = [] 
frame_count = 0
start_time = time.time()

print("Starting processing... Press 'Ctrl+C' to stop.")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("End of video.")
            break

        frame_count += 1
        current_time_seconds = frame_count / fps

        # --- Frame Skipping Logic (Currently set to 1 = No Skipping) ---
        if frame_count % PROCESS_EVERY_N_FRAMES != 0:
            continue 

        # --- PROCESSING START ---
        current_frame_vehicle_data = [] 
        
        # 1. Masking
        mask = create_polygon_mask(frame.shape)
        frame_masked = cv2.bitwise_and(frame, frame, mask=mask)
        
        # 2. Detection
        results = model.predict(source=frame_masked, conf=CONF_THRESHOLD, verbose=False)

        tracker_inputs = []
        if results[0].boxes is not None:
            for box in results[0].boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf, cls = float(box.conf[0]), int(box.cls[0])
                label = model.names[cls]
                if label in VEHICLE_CLASSES:
                    w, h = x2 - x1, y2 - y1
                    tracker_inputs.append(([x1, y1, w, h], conf, label))

        # 3. Tracking
        tracks = tracker.update_tracks(tracker_inputs, frame=frame)

        # --- MODULE 1: PARAMETER EXTRACTION ---
        for track in tracks:
            if not track.is_confirmed():
                continue
                
            track_id = track.track_id
            ltrb = track.to_ltrb()
            x1, y1, x2, y2 = map(int, ltrb)
            label = track.get_det_class()
            
            ground_point_pixel = (int((x1 + x2) / 2), y2)
            real_world_coord = convert_pixel_to_real(ground_point_pixel, H)
            
            # --- Speed & Dwell Time Calculation ---
            current_speed_kmh = 0.0
            time_elapsed_seconds = 0.0
            
            if track_id in track_history:
                prev_data = track_history[track_id][-1]
                prev_frame, prev_real_x, prev_real_y = prev_data
                time_elapsed_seconds = (frame_count - prev_frame) / fps
                
                if time_elapsed_seconds > 0:
                    if real_world_coord[0] is not None and prev_real_x is not None:
                        dist = math.sqrt((real_world_coord[0] - prev_real_x)**2 + 
                                         (real_world_coord[1] - prev_real_y)**2)
                        
                        # Basic sanity check: Car didn't warp 50m in 1 frame
                        if dist < 50:
                            speed_ms = dist / time_elapsed_seconds
                            current_speed_kmh = speed_ms * 3.6
                            
                            # Smoothing
                            if track_id in track_speeds:
                                current_speed_kmh = (0.8 * track_speeds[track_id]) + (0.2 * current_speed_kmh)
                            track_speeds[track_id] = current_speed_kmh

            # Update History
            if track_id not in track_history: track_history[track_id] = []
            track_history[track_id].append((frame_count, real_world_coord[0], real_world_coord[1]))
            if len(track_history[track_id]) > 30: track_history[track_id].pop(0)
            
            # Update Dwell Time (If stopped)
            current_speed = track_speeds.get(track_id, 0.0)
            if current_speed < STOPPED_SPEED_THRESHOLD:
                # Add time elapsed since last check to dwell time
                dt = time_elapsed_seconds if time_elapsed_seconds > 0 else (PROCESS_EVERY_N_FRAMES / fps)
                track_dwell_times[track_id] = track_dwell_times.get(track_id, 0.0) + dt
            
            # Store data for aggregation
            pixel_area = (x2 - x1) * (y2 - y1)
            current_dwell = track_dwell_times.get(track_id, 0.0)
            current_frame_vehicle_data.append((label, current_speed, pixel_area, current_dwell))

            # Draw visualization
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{label} {current_speed:.1f}km/h", (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # --- MODULE 2: DATA AGGREGATION ---
        if current_time_seconds - last_aggregation_time >= AGGREGATE_EVERY_N_SECONDS:
            last_aggregation_time = current_time_seconds
            total_count = len(current_frame_vehicle_data)
            
            if total_count > 0:
                sum_of_inverse_speeds = 0
                count_stopped = 0
                total_pcu = 0
                total_pixel_area = 0
                sum_dwell_time = 0
                speed_list = []
                class_counts = {v_class: 0 for v_class in VEHICLE_CLASSES}
                
                for (v_class, speed, pixel_area, dwell) in current_frame_vehicle_data:
                    if v_class in class_counts: class_counts[v_class] += 1
                    total_pcu += PCU_FACTORS.get(v_class, 1.0)
                    total_pixel_area += pixel_area
                    sum_dwell_time += dwell
                    speed_list.append(speed)
                    
                    if speed < STOPPED_SPEED_THRESHOLD:
                        count_stopped += 1
                    if speed > 0.1: 
                        sum_of_inverse_speeds += (1.0 / speed)
                
                # Calculations
                moving_vehicles = total_count - count_stopped
                # 1. Space-Mean Speed
                space_mean_speed = moving_vehicles / sum_of_inverse_speeds if moving_vehicles > 0 else 0.0
                
                # 2. Speed Variance (New)
                speed_variance = np.var(speed_list) if speed_list else 0.0
                
                # 3. Avg Dwell Time (New)
                avg_dwell_time = sum_dwell_time / total_count
                
                # 4. Density & Occupancy
                pcu_density = total_pcu / ROAD_SEGMENT_LENGTH_KM if ROAD_SEGMENT_LENGTH_KM > 0 else 0
                percent_stopped = (count_stopped / total_count) * 100
                occupancy = (total_pixel_area / POLYGON_AREA_PIXELS) * 100 if POLYGON_AREA_PIXELS > 0 else 0

                # Write CSV
                csv_row = [
                    f"{current_time_seconds:.2f}", 
                    f"{space_mean_speed:.2f}",
                    f"{speed_variance:.2f}",    # Var
                    f"{avg_dwell_time:.2f}",    # Dwell
                    total_count, 
                    f"{total_pcu:.1f}", 
                    f"{pcu_density:.2f}",
                    f"{percent_stopped:.1f}", 
                    f"{occupancy:.2f}"
                ]
                for v_class in VEHICLE_CLASSES:
                    csv_row.append(class_counts.get(v_class, 0))
                csv_writer.writerow(csv_row)
                csv_file.flush()
            
            else:
                # Empty frame
                csv_row = [f"{current_time_seconds:.2f}"] + ['0.0'] * (len(csv_headers) - 1)
                csv_writer.writerow(csv_row)
                csv_file.flush()

        # --- Video Output ---
        out.write(frame)
        
        # Display (Resize for convenience)
        display_frame = cv2.resize(frame, (1280, 720))
        cv2.imshow("Traffic Analysis Pro", display_frame)

        # --- Progress Update ---
        if frame_count % 30 == 0:
            elapsed = time.time() - start_time
            print(f"Processed {frame_count} frames. Speed: {frame_count/elapsed:.1f} FPS")
            
        if cv2.waitKey(1) & 0xFF == 27: # ESC key
            break

except KeyboardInterrupt:
    print("\nStopped by user.")

finally:
    cap.release()
    out.release()
    csv_file.close()
    cv2.destroyAllWindows()
    print(f"Complete. Data saved to {OUTPUT_CSV_PATH}")