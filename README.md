# Football Goal Detector ⚽

An AI-powered pipeline that automatically detects goals in football match footage using Computer Vision.

## How It Works
1. **Detection:** Uses a custom YOLOv8 model to locate the scoreboard.
2. **Reading:** Uses EasyOCR to read the game clock and score.
3. **Logic:** Analyzes the score data to filter noise and detect exactly when a goal occurs.

## Installation
```bash
pip install -r requirements.txt