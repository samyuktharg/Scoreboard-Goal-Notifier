import pandas as pd
import re

# CONFIGURATION
TEAM_1_NAME = "POR"
TEAM_2_NAME = "ESP"

# Load your data
df = pd.read_csv('data/match_data.csv')

def clean_score(text):
    """ Finds '1-0', '1 0', '0-0' inside the text """
    # FIX 1: Removed ':' from the allowed characters. 
    # Now it only accepts hyphens, spaces, or pipes.
    match = re.search(r'(\d+)\s*[-| ]\s*(\d+)', str(text))
    if match:
        return f"{match.group(1)}-{match.group(2)}"
    return None

def get_match_time(text):
    """ Finds '12:34' or '12.34' pattern """
    match = re.search(r'(\d{1,2})[:.](\d{2})', str(text))
    if match:
        return f"{match.group(1)}:{match.group(2)}"
    return "Unknown"

print("Analyzing Match Data...")

# 1. CLEAN DATA
df['score'] = df['text'].apply(clean_score)
df['match_time'] = df['text'].apply(get_match_time)

# 2. FILL GAPS
df['score'] = df['score'].ffill()
df['match_time'] = df['match_time'].replace("Unknown", pd.NA).ffill()

# 3. DETECT CHANGES
df['prev_score'] = df['score'].shift(1)

# Filter: Find rows where score changed
goals = df[
    (df['score'] != df['prev_score']) & 
    (df['prev_score'].notna())
].dropna(subset=['score']) 

print(f"\nFound {len(goals)} potential events. Filtering errors...\n")

for index, row in goals.iterrows():
    current_score = row['score']
    prev_score = row['prev_score']
    
    # Parse scores
    try:
        curr_home, curr_away = map(int, current_score.split('-'))
        prev_home, prev_away = map(int, prev_score.split('-'))
    except:
        continue 

    # FIX 2: SANITY CHECK (The "Impossible Goal" Rule)
    # A team cannot score 2 goals in 1 second.
    # If the score jumps by more than 1, it's an error.
    diff_home = curr_home - prev_home
    diff_away = curr_away - prev_away

    if diff_home > 1 or diff_away > 1:
        # This catches the "1-0" --> "11-5" error
        continue

    # WHO SCORED?
    scorer = "Unknown"
    if diff_home == 1:
        scorer = TEAM_1_NAME
    elif diff_away == 1:
        scorer = TEAM_2_NAME
    else:
        continue

    print("=" * 40)
    print(f"⚽ GOAL DETECTED! ({scorer})")
    print(f"   Video Timestamp : {row['timestamp']:.1f}s")
    print(f"   Match Clock     : {row['match_time']}")
    print(f"   Score Change    : {prev_score}  -->  {current_score}")
    print("=" * 40)
    print("")