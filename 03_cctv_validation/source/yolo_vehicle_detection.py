import cv2
import json
import numpy as np
from ultralytics import YOLO
from collections import deque
import csv
from datetime import datetime

# --- CONFIGURATION ---
VIDEO_PATH = "C:/Users/Hp/Desktop/traffic/count_trafic/count_trafic/vimkn19thSep.mp4"
POLYGON_JSON = "C:/Users/Hp/Desktop/traffic/count_trafic/count_trafic/polygon_count.json"
CONF_THRESHOLD = 0.3
OUTPUT_VIDEO = "vehicle_detection_output.mp4"
OUTPUT_CSV = "vehicle_log.csv"  # New: CSV file for logging data

# --- INITIALIZATION ---
# Load the YOLO model
model = YOLO("yolov8x.pt")

# Load polygon coordinates from the JSON file
with open(POLYGON_JSON, "r") as f:
    polygons = json.load(f)

# Initialize video capture
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print(f"Error: Could not open video file {VIDEO_PATH}")
    exit()

# Get video properties
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Initialize video writer for the output video
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (width, height))

# Define the classes of vehicles to be detected
vehicle_classes = ["car", "truck", "bus", "motorcycle"]

# Function to create a mask from polygons
def create_mask(frame_shape):
    h, w = frame_shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    for poly in polygons:
        pts = np.array(poly, np.int32)
        cv2.fillPoly(mask, [pts], 255)
    return mask

# Initialize mask and buffer for averaging counts
mask = None
frame_window = fps * 10  # 10-second window for averaging
count_buffer = deque(maxlen=frame_window)

# --- CSV FILE SETUP ---
# Open the CSV file in write mode and create a writer object
# We use a try...finally block to ensure the file is closed properly
try:
    csv_file = open(OUTPUT_CSV, 'w', newline='')
    csv_writer = csv.writer(csv_file)
    # Write the header row to the CSV file
    csv_writer.writerow(['Timestamp', 'VehicleCount'])

    # --- MAIN PROCESSING LOOP ---
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Finished processing video.")
            break

        # Create the mask once based on the first frame's dimensions
        if mask is None:
            mask = create_mask(frame.shape)

        # Apply the mask to the frame to focus on the region of interest
        frame_masked = cv2.bitwise_and(frame, frame, mask=mask)

        # Run YOLO prediction on the masked frame
        results = model.predict(source=frame_masked, conf=CONF_THRESHOLD, verbose=False)

        # Draw the polygons on the original frame for visualization
        for poly in polygons:
            pts = np.array(poly, np.int32)
            cv2.polylines(frame, [pts], isClosed=True, color=(0, 0, 255), thickness=2)

        # Reset vehicle count for the current frame
        vehicle_count = 0
        
        # Process detection results
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                label = model.names[cls]

                # Skip if the detected object is not in our list of vehicle classes
                if label not in vehicle_classes:
                    continue

                # Calculate the center of the bounding box
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                
                # Check if the center of the vehicle is inside any of the polygons
                inside = False
                for poly in polygons:
                    pts = np.array(poly, np.int32)
                    if cv2.pointPolygonTest(pts, (cx, cy), False) >= 0:
                        inside = True
                        break
                
                # If the vehicle is not inside any polygon, skip it
                if not inside:
                    continue

                # Increment vehicle count and draw visuals
                vehicle_count += 1
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        # --- DATA LOGGING AND DISPLAY ---
        # Add the current count to the buffer for the moving average
        count_buffer.append(vehicle_count)
        avg_count = np.mean(count_buffer) if count_buffer else 0

        # New: Get current timestamp and write data to the CSV file
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        csv_writer.writerow([timestamp, vehicle_count])

        # Display the counts on the frame
        cv2.putText(frame, f"Instant Count: {vehicle_count}", (530, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(frame, f"10s Avg Count: {avg_count:.2f}", (530, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3, cv2.LINE_AA)
        
        # Write the processed frame to the output video file
        out.write(frame)

        # Display the frame in a window
        cv2.imshow("YOLOv8 Vehicle Detection & Counting", frame)

        # Break the loop if the 'ESC' key is pressed
        if cv2.waitKey(1) & 0xFF == 27:
            print("Exiting...")
            break

finally:
    # --- CLEANUP ---
    print("Releasing resources...")
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    # New: Close the CSV file
    if 'csv_file' in locals() and not csv_file.closed:
        csv_file.close()
        print(f"Data successfully logged to {OUTPUT_CSV}")