import cv2
import json
import numpy as np
from ultralytics import YOLO
from collections import deque
import csv
from datetime import timedelta


VIDEO_PATH = "C:/Users/Hp/Desktop/traffic/cctv/Recordings stream-20250915T065209Z-1-007/Recordings stream/hp_petrol_recording_20250915_085909.mp4"
POLYGON_JSON = "C:/Users/Hp/Desktop/traffic/count_trafic/count_trafic/polygon_count.json"
CONF_THRESHOLD = 0.3
OUTPUT_VIDEO = "vehicle_detection_output.mp4"
OUTPUT_CSV = "C:/Users/Hp/Desktop/traffic/count_trafic/count_trafic/OUTPUT-hpPetrol.csv"

# --- Model and Polygon Initialization ---
model = YOLO("yolov8l.pt")
with open(POLYGON_JSON, "r") as f:
    polygons = json.load(f)

# --- Vehicle Classes ---
vehicle_classes = ["car", "truck", "bus", "motorcycle"]

# --- NEW: Define average area in SQUARE METERS for each vehicle class ---
# !!! IMPORTANT: You MUST measure and update these placeholder values!!!
# These are typical real-world values (length * width)
AVG_VEHICLE_AREAS_SQ_METERS = {
    "car": 4.5 * 1.8,        # approx 8.1 m^2
    "truck": 7.0 * 2.5,      # approx 17.5 m^2
    "bus": 12.0 * 2.6,       # approx 31.2 m^2
    "motorcycle": 2.0 * 0.8  # approx 1.6 m^2
}
print("Using average vehicle areas (in Square Meters):")
for v_class, area in AVG_VEHICLE_AREAS_SQ_METERS.items():
    if v_class in vehicle_classes:
        print(f"- {v_class}: {area:.2f} m^2")

# --- NEW: Define the TOTAL REAL-WORLD area of your polygon(s) ---
# !!! IMPORTANT: You MUST calculate this value based on your road segment!!!
# Example: If your polygon covers two lanes (3.5m each) for 50m long:
# Area = (2 * 3.5) * 50 = 350 m^2
TOTAL_ROI_AREA_M2 = 350.0  # <--- UPDATE THIS VALUE (in square meters)
print(f"Total ROI Area defined as: {TOTAL_ROI_AREA_M2} m^2")


# --- Video Capture and Writers ---
cap = cv2.VideoCapture(VIDEO_PATH)
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (width, height))

# --- CSV File Setup ---
csv_file = open(OUTPUT_CSV, 'w', newline='')
csv_writer = csv.writer(csv_file)
# --- MODIFIED: CSV Header now reflects meters ---
csv_headers = ['Timestamp', 'TotalVehicleCount', 'TotalEstimatedArea_m2', 'Occupancy_Percentage'] + [f"{cls}_count" for cls in vehicle_classes]
csv_writer.writerow(csv_headers)

# --- Function Definition ---
def create_mask(frame_shape):
    h, w = frame_shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    for poly in polygons:
        pts = np.array(poly, np.int32)
        cv2.fillPoly(mask, [pts], 255)
    return mask

# --- Buffers and State Variables ---
mask = None
frame_window = fps * 10
count_buffer = deque(maxlen=frame_window)

last_processed_time_msec = -1000
last_vehicle_count = 0
last_avg_count = 0.0
last_occupancy_percentage = 0.0
last_boxes_and_labels = []
last_vehicle_class_counts = {cls: 0 for cls in vehicle_classes}
last_total_estimated_area_m2 = 0.0

# --- Main Processing Loop ---
while True:
    ret, frame = cap.read()
    if not ret:
        break

    current_time_msec = cap.get(cv2.CAP_PROP_POS_MSEC)

    # --- Check if 1 second has passed ---
    if (current_time_msec - last_processed_time_msec) >= 1000:
        last_processed_time_msec = current_time_msec
        timestamp = str(timedelta(milliseconds=current_time_msec)).split('.')[0]

        if mask is None:
            mask = create_mask(frame.shape)

        frame_masked = cv2.bitwise_and(frame, frame, mask=mask)
        results = model.predict(source=frame_masked, conf=CONF_THRESHOLD, verbose=False)

        # --- Reset counts for this processing frame ---
        vehicle_count = 0
        vehicle_class_counts = {cls: 0 for cls in vehicle_classes} 
        total_estimated_area_m2 = 0.0  # --- MODIFIED: This is now in meters ---
        last_boxes_and_labels.clear()

        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                label = model.names[cls]

                if label not in vehicle_classes:
                    continue

                # We still use the PIXEL polygon to check if the vehicle is in the ROI
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                inside = False
                for poly in polygons:
                    pts = np.array(poly, np.int32)
                    if cv2.pointPolygonTest(pts, (cx, cy), False) >= 0:
                        inside = True
                        break
                if not inside:
                    continue
                
                # --- Increment total count and per-class count ---
                vehicle_count += 1
                if label in vehicle_class_counts:
                    vehicle_class_counts[label] += 1
                
                last_boxes_and_labels.append((x1, y1, x2, y2, label, conf))

        # --- NEW: Calculate total estimated area based on class counts and SQUARE METER averages ---
        for v_class, count in vehicle_class_counts.items():
            if v_class in AVG_VEHICLE_AREAS_SQ_METERS:
                total_estimated_area_m2 += count * AVG_VEHICLE_AREAS_SQ_METERS[v_class]

        # --- MODIFIED: Calculate occupancy using the new real-world areas ---
        occupancy_percentage = (total_estimated_area_m2 / TOTAL_ROI_AREA_M2) * 100 if TOTAL_ROI_AREA_M2 > 0 else 0

        # --- MODIFIED: Update the "last" state variables ---
        last_vehicle_count = vehicle_count
        last_occupancy_percentage = occupancy_percentage
        last_total_estimated_area_m2 = total_estimated_area_m2
        last_vehicle_class_counts = vehicle_class_counts.copy()
        
        count_buffer.append(last_vehicle_count)
        last_avg_count = np.mean(count_buffer) if count_buffer else 0.0

        # --- MODIFIED: CSV writing now includes meter-based data ---
        row_data = [timestamp, last_vehicle_count, f"{last_total_estimated_area_m2:.2f}", f"{last_occupancy_percentage:.2f}"]
        for v_class in vehicle_classes:
            row_data.append(last_vehicle_class_counts.get(v_class, 0))
        csv_writer.writerow(row_data)


    # --- All drawing happens on EVERY frame, using the "last_" variables ---
    
    # Draw polygons
    for poly in polygons:
        pts = np.array(poly, np.int32)
        cv2.polylines(frame, [pts], isClosed=True, color=(0, 0, 255), thickness=2)

    # Draw the last known bounding boxes
    for (x1, y1, x2, y2, label, conf) in last_boxes_and_labels:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # --- MODIFIED: Display text updated to reflect new calculation ---
    cv2.putText(frame, f"Instant Count: {last_vehicle_count}", (530, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(frame, f"10s Avg Count: {last_avg_count:.2f}", (530, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(frame, f"Occupancy (m^2): {last_occupancy_percentage:.2f}%", (530, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 255), 3, cv2.LINE_AA)

    # --- Video writing and display happens on EVERY frame ---
    out.write(frame)
    cv2.imshow("YOLOv8 Vehicle Detection & Counting", frame)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC to quit
        break

# --- Cleanup ---
cap.release()
out.release()
csv_file.close()
cv2.destroyAllWindows()
print(f"Processing complete. Output video saved to: {OUTPUT_VIDEO}")
print(f"Data log saved to: {OUTPUT_CSV}")