import cv2
from ultralytics import YOLO
import easyocr
import pandas as pd

# --- CONFIGURATION ---
VIDEO_PATH = 'data/match_video.mp4'
MODEL_PATH = 'models/scoreboard_model.pt'
OUTPUT_CSV = 'data/match_data.csv'
SKIP_SECONDS = 5  # Check only every 5 seconds

# 1. LOAD MODELS
print("Loading AI Models...")
detector = YOLO(MODEL_PATH)
reader = easyocr.Reader(['en'], gpu=False) 

cap = cv2.VideoCapture(VIDEO_PATH)
fps = cap.get(cv2.CAP_PROP_FPS) # Get exact FPS of video
skip_frames = int(fps * SKIP_SECONDS)

data_log = []
frame_count = 0

print(f"Starting TURBO analysis (checking every {SKIP_SECONDS}s)...")
print("Video windows are disabled for speed. Watch the terminal.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    
    # OPTIMIZATION: Skip huge chunks of video
    if frame_count % skip_frames != 0:
        continue

    # 3. DETECT SCOREBOARD
    results = detector(frame, verbose=False)
    
    for result in results:
        boxes = result.boxes
        for box in boxes:
            if box.conf[0] < 0.5:
                continue

            # Get Coordinates
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Expand Box (Padding)
            h_img, w_img, _ = frame.shape
            y1 = max(0, y1 - 40)
            y2 = min(h_img, y2 + 40)
            x1 = max(0, x1 - 20)
            x2 = min(w_img, x2 + 20)
            
            # Crop & Grayscale
            scoreboard_crop = frame[y1:y2, x1:x2]
            gray = cv2.cvtColor(scoreboard_crop, cv2.COLOR_BGR2GRAY)

            # 4. READ TEXT
            text_list = reader.readtext(gray, detail=0)
            full_text = " ".join(text_list)
            
            timestamp = frame_count / fps
            print(f"Video Time: {timestamp:.0f}s | Read: {full_text}")

            data_log.append({
                "timestamp": timestamp,
                "text": full_text
            })

cap.release()
# No destroyAllWindows() needed since we didn't open any!

# SAVE
df = pd.DataFrame(data_log)
df.to_csv(OUTPUT_CSV, index=False)
print("Analysis Complete. CSV saved.")