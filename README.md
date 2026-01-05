# Scoreboard Goal Notifier 

A Computer Vision pipeline that tracks football match scores by detecting and reading the TV scoreboard.

**Note:** This project does not track the ball or players to detect goals. Instead, it uses a custom YOLOv8 model to find the on-screen scoreboard and EasyOCR to monitor the score digits in real-time.

## Tech Stack
* **YOLOv8:** Custom trained model to detect scoreboard regions.
* **EasyOCR:** Extracts text (time and score) from the video.
* **Pandas/Logic:** Filters OCR noise to detect confirmed goal events.

## Project Structure
* `main_pipeline.py`: Runs the visual analysis (YOLO + OCR) on the video.
* `find_goals.py`: Parses the raw text data to find "Score Change" events.
* `models/`: Contains the custom `.pt` weights.
* `data/`: Stores input videos and output CSV logs.

## How to Run
1. Place your video in `data/match_video.mp4`.
2. Run the pipeline:
   ```bash
   python main_pipeline.py
