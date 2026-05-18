import cv2
import numpy as np
import json

drawing = False
current_points = []
polygons = []
scale = 1  

def mouse_callback(event, x, y, flags, param):
    global current_points, polygons

    if event == cv2.EVENT_LBUTTONDOWN:  # Left click adds point
        current_points.append((x, y))

    elif event == cv2.EVENT_RBUTTONDOWN:  # Right click closes polygon
        if len(current_points) > 2:
            polygons.append(np.array(current_points, np.int32))
        current_points = []

# Load video
cap = cv2.VideoCapture("C:/Users/Hp/Desktop/traffic/cctv/Recordings stream-20250915T065209Z-1-007/Recordings stream/hp_petrol_recording_20250915_085909.mp4")
ret, frame = cap.read()
cap.release()

if not ret:
    raise ValueError("Could not read frame from video!")


h, w = frame.shape[:2]
display = cv2.resize(frame, (w // scale, h // scale))

cv2.namedWindow("Draw Polygons")
cv2.setMouseCallback("Draw Polygons", mouse_callback)

while True:
    temp_display = display.copy()

   
    if len(current_points) > 1:
        cv2.polylines(temp_display, [np.array(current_points, np.int32)], False, (0, 255, 0), 2)
        for pt in current_points:
            cv2.circle(temp_display, pt, 3, (0, 255, 0), -1)

    # Draw saved polygons
    for poly in polygons:
        cv2.polylines(temp_display, [poly], True, (0, 0, 255), 2)

    cv2.imshow("Draw Polygons", temp_display)
    key = cv2.waitKey(1) & 0xFF

    if key == 13:  # Enter key -> save and exit
        break
    elif key == 27:  # Esc -> quit without saving
        polygons = []
        break
    elif key == ord("u"):  # Undo last point
        if current_points:
            current_points.pop()

cv2.destroyAllWindows()


scaled_polygons = []
for poly in polygons:
    scaled = (poly * scale).astype(int).tolist() 
    scaled_polygons.append(scaled)

# Save polygons as JSON
with open("polygon_count.json", "w") as f:
    json.dump(scaled_polygons, f)

print("Saved polygons to polygons.json")
