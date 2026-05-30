import pandas as pd
import numpy as np
import random
import os

# ============================================================
# 1. CREATE DATA DIRECTORY IF MISSING
# ============================================================
os.makedirs('data', exist_ok=True)

# ============================================================
# 2. IPL 2026 TEAM STATS (as per your points table)
# ============================================================
teams_stats = {
    'RCB': {'wins': 9, 'losses': 5, 'nrr': 0.783, 'last5': [2], 'pts': 18},
    'GT': {'wins': 9, 'losses': 5, 'nrr': 0.695, 'last5': [2], 'pts': 18},
    'SRH': {'wins': 9, 'losses': 5, 'nrr': 0.524, 'last5': [2], 'pts': 18},
    'RR': {'wins': 8, 'losses': 6, 'nrr': 0.189, 'last5': [2], 'pts': 16},
    'PBKS': {'wins': 7, 'losses': 6, 'nrr': 0.309, 'last5': [2], 'pts': 15},
    'DC': {'wins': 7, 'losses': 7, 'nrr': -0.651, 'last5': [2], 'pts': 14},
    'KKR': {'wins': 6, 'losses': 7, 'nrr': -0.147, 'last5': [2], 'pts': 13},
    'CSK': {'wins': 6, 'losses': 8, 'nrr': -0.345, 'last5': [2], 'pts': 12},
    'MI': {'wins': 4, 'losses': 10, 'nrr': -0.584, 'last5': [2], 'pts': 8},
    'LSG': {'wins': 4, 'losses': 10, 'nrr': -0.740, 'last5': [2], 'pts': 8}
}

team_list = list(teams_stats.keys())

# Helper: team strength value (points + NRR impact)
def team_strength(team):
    stats = teams_stats[team]
    return stats['pts'] + stats['nrr'] * 10

# Toss winner prediction (slight bias to stronger team)
def predict_toss_winner(team1, team2):
    s1 = team_strength(team1)
    s2 = team_strength(team2)
    prob1 = 0.5 + (s1 - s2) / 40   # small bias, stays between ~0.4–0.6
    prob1 = max(0.4, min(0.6, prob1))
    return team1 if random.random() < prob1 else team2

# Toss decision: 52% bat first, 48% field
def predict_toss_decision():
    return 'bat' if random.random() < 0.52 else 'field'

# Match winner (realistic simulation using strengths, toss, venue)
def predict_match_winner(team1, team2, toss_winner, toss_decision, venue):
    base_prob = 0.5
    s1 = team_strength(team1)
    s2 = team_strength(team2)
    strength_diff = (s1 - s2) / 50
    base_prob += strength_diff
    
    # Toss advantage
    if toss_winner == team1 and toss_decision == 'bat':
        base_prob += 0.10
    elif toss_winner == team2 and toss_decision == 'bat':
        base_prob -= 0.10
    elif toss_winner == team1 and toss_decision == 'field':
        base_prob += 0.05
    elif toss_winner == team2 and toss_decision == 'field':
        base_prob -= 0.05
    
    # Venue advantage (home team ~5% boost)
    # For simulation, assume venue is one of the two teams' home ground
    home_team = random.choice([team1, team2])
    if home_team == team1:
        base_prob += 0.05
    else:
        base_prob -= 0.05
    
    base_prob = max(0.1, min(0.9, base_prob))
    return team1 if random.random() < base_prob else team2

# ============================================================
# 3. GENERATE HISTORICAL MATCHES (2008-2025 simulation)
# ============================================================
num_matches = 5000
matches = []
venues = ['Mumbai', 'Delhi', 'Bangalore', 'Ahmedabad', 'Chennai', 'Kolkata', 'Hyderabad']

for _ in range(num_matches):
    team1, team2 = random.sample(team_list, 2)
    toss_winner = predict_toss_winner(team1, team2)
    toss_decision = predict_toss_decision()
    venue = random.choice(venues)
    winner = predict_match_winner(team1, team2, toss_winner, toss_decision, venue)
    matches.append({
        'team1': team1,
        'team2': team2,
        'toss_winner': toss_winner,
        'toss_decision': toss_decision,
        'venue': venue,
        'winner': winner
    })

df = pd.DataFrame(matches)
df.to_csv('data/ipl_matches.csv', index=False)

print(f"✅ Dataset generated successfully!")
print(f"   Location: data/ipl_matches.csv")
print(f"   Total matches: {len(df)}")
print(f"   Columns: {list(df.columns)}")
print("\nSample data (first 5 rows):")
print(df.head())