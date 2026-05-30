from flask import Flask, render_template, request, jsonify
import os
import random
import joblib
import numpy as np

app = Flask(__name__)

# ============================================================
# PATHS
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR = os.path.join(BASE_DIR, "data")

MODEL_PATH = os.path.join(MODEL_DIR, "match_winner_model.pkl")
ENCODERS_PATH = os.path.join(MODEL_DIR, "label_encoders.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")

# ============================================================
# MODEL LOAD
# ============================================================
model = None
le_team = None
le_venue = None
scaler = None
feature_columns = None
MODEL_LOADED = False

try:
    model = joblib.load(MODEL_PATH)
    encoders = joblib.load(ENCODERS_PATH)
    scaler = joblib.load(SCALER_PATH)

    le_team = encoders.get("team_encoder")
    le_venue = encoders.get("venue_encoder")
    feature_columns = encoders.get("feature_columns")

    MODEL_LOADED = True
    print("✅ Model loaded successfully from models/")
except Exception as e:
    print(f"⚠️ Model loading failed: {e}")
    print("⚠️ Running in demo mode (fallback predictions).")

# ============================================================
# TEAM / VENUE BASE DATA
# ============================================================
team_strength_dict = {
    "RCB": 18.783, "GT": 18.695, "SRH": 18.524, "RR": 16.189,
    "PBKS": 15.309, "DC": 13.349, "KKR": 12.853, "CSK": 11.655,
    "MI": 7.416, "LSG": 7.260
}

toss_win_prob = {
    "RCB": 0.52, "GT": 0.51, "SRH": 0.53, "RR": 0.50,
    "PBKS": 0.48, "DC": 0.49, "KKR": 0.47, "CSK": 0.55,
    "MI": 0.45, "LSG": 0.44
}

venue_toss_bias_map = {
    "Ahmedabad": 0.51,
    "Bangalore": 0.53,
    "Mumbai": 0.49,
    "Delhi": 0.50,
    "Chennai": 0.52,
    "Kolkata": 0.48,
    "Hyderabad": 0.50,
    "Jaipur": 0.49
}

venue_avg_score_map = {
    "Ahmedabad": 186,
    "Bangalore": 192,
    "Mumbai": 180,
    "Delhi": 184,
    "Chennai": 172,
    "Kolkata": 178,
    "Hyderabad": 175,
    "Jaipur": 176
}

home_advantage = {
    "RCB": "Bangalore",
    "MI": "Mumbai",
    "CSK": "Chennai",
    "GT": "Ahmedabad",
    "KKR": "Kolkata",
    "DC": "Delhi",
    "RR": "Jaipur",
    "SRH": "Hyderabad",
    "PBKS": "Mohali",
    "LSG": "Lucknow"
}

# ============================================================
# HELPERS
# ============================================================
def clamp(value, low, high):
    return max(low, min(high, value))

def safe_round(value, digits=1):
    return round(float(value), digits)

def get_strength(team):
    return float(team_strength_dict.get(team, 15.0))

def read_payload():
    data = request.get_json(silent=True)
    if data and isinstance(data, dict):
        return data
    return request.form.to_dict()

def normalize_match_inputs(payload):
    team1 = payload.get("team1", "RCB").upper()
    team2 = payload.get("team2", "GT").upper()
    venue = payload.get("venue", "Ahmedabad")
    toss_winner = payload.get("toss_winner", team1).upper()
    toss_decision = payload.get("toss_decision", "field").lower()

    if toss_decision not in ("bat", "field"):
        toss_decision = "field"

    return team1, team2, venue, toss_winner, toss_decision

def estimate_toss(team1, team2, venue):
    p1 = toss_win_prob.get(team1, 0.5)
    p2 = toss_win_prob.get(team2, 0.5)
    venue_bias = venue_toss_bias_map.get(venue, 0.50)

    prob_team1 = p1 / (p1 + p2)
    prob_team1 = prob_team1 * 0.75 + venue_bias * 0.25
    prob_team1 = clamp(prob_team1, 0.40, 0.60)

    prob_team2 = 1 - prob_team1
    toss_winner = team1 if prob_team1 >= prob_team2 else team2
    confidence = clamp(abs(prob_team1 - 0.5) * 2 * 100, 50, 99.9)

    return toss_winner, safe_round(confidence), safe_round(prob_team1 * 100), safe_round(prob_team2 * 100)

def estimate_toss_decision(venue):
    batting_first_venues = {"Chennai", "Kolkata", "Delhi"}
    fielding_first_venues = {"Ahmedabad", "Bangalore", "Mumbai", "Hyderabad"}

    if venue in fielding_first_venues:
        return "field"
    if venue in batting_first_venues:
        return "bat"
    return "field" if random.random() < 0.55 else "bat"

def fallback_prediction(team1, team2, toss_winner, toss_decision, venue):
    s1 = get_strength(team1)
    s2 = get_strength(team2)
    base_prob = s1 / (s1 + s2)

    if toss_winner == team1 and toss_decision == "bat":
        base_prob += 0.05
    elif toss_winner == team1 and toss_decision == "field":
        base_prob += 0.02
    elif toss_winner == team2 and toss_decision == "bat":
        base_prob -= 0.05
    elif toss_winner == team2 and toss_decision == "field":
        base_prob -= 0.02

    if home_advantage.get(team1) == venue:
        base_prob += 0.04
    elif home_advantage.get(team2) == venue:
        base_prob -= 0.04

    return clamp(base_prob, 0.25, 0.75)

def estimate_match_probability(team1, team2, venue, toss_winner, toss_decision):
    if MODEL_LOADED and le_team is not None and le_venue is not None and scaler is not None and feature_columns:
        try:
            team1_enc = le_team.transform([team1])[0]
            team2_enc = le_team.transform([team2])[0]
            venue_enc = le_venue.transform([venue])[0]

            toss_winner_is_team1 = 1 if toss_winner == team1 else 0
            toss_decision_bat = 1 if toss_decision == "bat" else 0

            strength_diff = get_strength(team1) - get_strength(team2)
            venue_toss_bias = venue_toss_bias_map.get(venue, 0.5)

            team1_recent_form = clamp(0.5 + (get_strength(team1) - 15) / 40, 0.40, 0.95)
            team2_recent_form = clamp(0.5 + (get_strength(team2) - 15) / 40, 0.40, 0.95)

            h2h_streak = 0
            toss_x_venue = toss_winner_is_team1 * venue_toss_bias
            strength_x_form = strength_diff * (team1_recent_form - team2_recent_form)

            feature_dict = {
                "team1_enc": team1_enc,
                "team2_enc": team2_enc,
                "venue_enc": venue_enc,
                "toss_winner_is_team1": toss_winner_is_team1,
                "toss_decision_bat": toss_decision_bat,
                "strength_diff": strength_diff,
                "venue_toss_bias": venue_toss_bias,
                "team1_recent_form": team1_recent_form,
                "team2_recent_form": team2_recent_form,
                "h2h_streak": h2h_streak,
                "toss_x_venue": toss_x_venue,
                "strength_x_form": strength_x_form
            }

            features = np.array([[feature_dict[col] for col in feature_columns]])
            features_scaled = scaler.transform(features)
            prob_team1 = float(model.predict_proba(features_scaled)[0][1])
            return clamp(prob_team1, 0.01, 0.99)

        except Exception as e:
            print(f"Advanced model prediction error: {e}. Falling back to heuristic mode.")

    return fallback_prediction(team1, team2, toss_winner, toss_decision, venue)

def build_team_analysis(team1, team2, venue):
    s1 = get_strength(team1)
    s2 = get_strength(team2)
    total = s1 + s2

    batting_strength = clamp((s1 / total) * 100 + random.uniform(2, 6), 0, 100)
    bowling_strength = clamp((s2 / total) * 100 + random.uniform(10, 18), 0, 100)
    recent_form = clamp(((s1 + s2) / 2) * 4 + random.uniform(5, 15), 0, 100)
    head_to_head = clamp(50 + (s1 - s2) * 1.8 + random.uniform(-6, 6), 0, 100)
    venue_performance = clamp(55 + (get_strength(team1) - 15) * 1.2 + random.uniform(-5, 5), 0, 100)
    pressure_handling = clamp(60 + (s1 - s2) * 1.3 + random.uniform(-4, 4), 0, 100)

    return {
        "batting_strength": safe_round(batting_strength),
        "bowling_strength": safe_round(bowling_strength),
        "recent_form": safe_round(recent_form),
        "head_to_head": safe_round(head_to_head),
        "venue_performance": safe_round(venue_performance),
        "pressure_handling": safe_round(pressure_handling)
    }

def estimate_innings_projection(team1, team2, venue, toss_decision):
    base = venue_avg_score_map.get(venue, 180)
    strength_gap = get_strength(team1) - get_strength(team2)
    decision_adjust = 6 if toss_decision == "bat" else -3
    venue_adjust = 4 if venue in {"Bangalore", "Ahmedabad"} else 0

    target = int(clamp(base + (strength_gap * 1.5) + decision_adjust + venue_adjust, 150, 230))
    low = max(140, target - random.randint(10, 15))
    high = min(240, target + random.randint(10, 18))
    powerplay = int(clamp(target * 0.29 + random.randint(-4, 4), 35, 75))
    score_10 = int(clamp(target * 0.56 + random.randint(-5, 5), 70, 150))
    wickets = int(clamp(7 - (strength_gap / 8) + random.randint(-1, 2), 3, 10))

    return {
        "predicted_target": target,
        "target_range_low": low,
        "target_range_high": high,
        "powerplay_score": powerplay,
        "score_10_overs": score_10,
        "score_20_overs": target,
        "wickets": wickets
    }

def build_summary(team1, team2, toss_winner, toss_decision, winner, winner_prob, target):
    recommended = "field" if toss_decision == "field" else "bat"
    return {
        "predicted_toss_winner": toss_winner,
        "recommended_decision": recommended,
        "expected_score": target,
        "predicted_winner": winner,
        "winning_probability": safe_round(winner_prob * 100)
    }

# ============================================================
# ROUTES
# ============================================================
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": MODEL_LOADED,
        "model_path": MODEL_PATH,
        "encoders_path": ENCODERS_PATH,
        "scaler_path": SCALER_PATH
    })

@app.route("/predict_toss", methods=["POST"])
def predict_toss():
    payload = read_payload()
    team1, team2, venue, _, _ = normalize_match_inputs(payload)

    toss_winner, confidence, p1, p2 = estimate_toss(team1, team2, venue)
    toss_decision = estimate_toss_decision(venue)

    reason = (
        f"Based on team prior strength and venue influence, {toss_winner} has the edge. "
        f"At {venue}, the model leans toward {('fielding first' if toss_decision == 'field' else 'batting first')}."
    )

    return jsonify({
        "toss_winner": toss_winner,
        "toss_decision": toss_decision,
        "confidence": confidence,
        "probability_team1": p1,
        "probability_team2": p2,
        "reason": reason
    })

@app.route("/predict_match", methods=["POST"])
def predict_match():
    payload = read_payload()
    team1, team2, venue, toss_winner, toss_decision = normalize_match_inputs(payload)

    prob_team1 = estimate_match_probability(team1, team2, venue, toss_winner, toss_decision)
    winner = team1 if prob_team1 >= 0.5 else team2
    confidence = safe_round(max(prob_team1, 1 - prob_team1) * 100)

    return jsonify({
        "winner": winner,
        "confidence": confidence,
        "probability_team1": safe_round(prob_team1 * 100),
        "probability_team2": safe_round((1 - prob_team1) * 100),
        "analysis": (
            f"{winner} is projected to win with {confidence}%. "
            f"Toss winner {toss_winner} chose to {toss_decision} first at {venue}."
        )
    })

@app.route("/final_prediction", methods=["POST"])
def final_prediction():
    payload = read_payload()
    team1, team2, venue, _, _ = normalize_match_inputs(payload)

    toss_winner, toss_confidence, toss_p1, toss_p2 = estimate_toss(team1, team2, venue)
    toss_decision = estimate_toss_decision(venue)

    prob_team1 = estimate_match_probability(team1, team2, venue, toss_winner, toss_decision)
    winner = team1 if prob_team1 >= 0.5 else team2
    loser = team2 if winner == team1 else team1

    winner_probability = safe_round(max(prob_team1, 1 - prob_team1) * 100)
    loser_probability = safe_round(100 - winner_probability)

    fielding_win_probability = safe_round(clamp(winner_probability + 6.2, 0, 99.9))
    batting_win_probability = safe_round(clamp(winner_probability - 4.1, 0, 99.9))

    innings = estimate_innings_projection(team1, team2, venue, toss_decision)
    analysis = build_team_analysis(team1, team2, venue)

    summary = build_summary(
        team1=team1,
        team2=team2,
        toss_winner=toss_winner,
        toss_decision=toss_decision,
        winner=winner,
        winner_prob=winner_probability / 100.0,
        target=innings["predicted_target"]
    )

    response = {
        "match": f"{team1} vs {team2}",
        "venue": venue,

        "toss_winner": toss_winner,
        "toss_confidence": toss_confidence,
        "toss_probability_team1": toss_p1,
        "toss_probability_team2": toss_p2,
        "toss_decision": toss_decision,

        "fielding_win_probability": fielding_win_probability,
        "batting_win_probability": batting_win_probability,

        "predicted_target": innings["predicted_target"],
        "target_range_low": innings["target_range_low"],
        "target_range_high": innings["target_range_high"],
        "powerplay_score": innings["powerplay_score"],
        "score_10_overs": innings["score_10_overs"],
        "score_20_overs": innings["score_20_overs"],
        "wickets": innings["wickets"],

        "winner": winner,
        "loser": loser,
        "winner_probability": winner_probability,
        "loser_probability": loser_probability,

        "batting_strength": analysis["batting_strength"],
        "bowling_strength": analysis["bowling_strength"],
        "recent_form": analysis["recent_form"],
        "head_to_head": analysis["head_to_head"],
        "venue_performance": analysis["venue_performance"],
        "pressure_handling": analysis["pressure_handling"],

        "summary": summary,
        "analysis": (
            f"{winner} is projected to win with {winner_probability}%. "
            f"{toss_winner} won the toss and chose to {toss_decision}. "
            f"Expected first innings target: {innings['predicted_target']}."
        )
    }

    return jsonify(response)

# ============================================================
# RUN
# ============================================================
if __name__ == "__main__":
    
    app.run(debug=True, host="0.0.0.0", port=5000)