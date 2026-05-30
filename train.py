# ============================================================
# ALL REQUIRED IMPORTS
# ============================================================
import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')

# Scikit-learn imports
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score, log_loss
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier

# Joblib for saving models
import joblib

# Optional advanced libraries (with fallback)
try:
    import xgboost as xgb
    import optuna
    ADVANCED_AVAILABLE = True
except ImportError:
    ADVANCED_AVAILABLE = False
    print("⚠️ XGBoost or Optuna not installed. Using Random Forest + GridSearchCV fallback.")

# ============================================================
# 0. CREATE DIRECTORIES
# ============================================================
os.makedirs('data', exist_ok=True)
os.makedirs('models', exist_ok=True)

# ============================================================
# 1. GENERATE SYNTHETIC IPL MATCH DATA (NO COPYRIGHT)
# ============================================================
print("Generating synthetic IPL match data...")

np.random.seed(42)

teams = ['RCB', 'GT', 'SRH', 'RR', 'PBKS', 'DC', 'KKR', 'CSK', 'MI', 'LSG']
venues = ['Ahmedabad', 'Bangalore', 'Mumbai', 'Delhi', 'Chennai', 'Kolkata', 'Hyderabad', 'Jaipur']

# Realistic team strength parameters (points + NRR from 2026 table)
strength_params = {
    'RCB': {'base': 18.78, 'home_boost': 0.07, 'spin': 0.2, 'pace': 0.8},
    'GT':  {'base': 18.70, 'home_boost': 0.08, 'spin': 0.6, 'pace': 0.7},
    'SRH': {'base': 18.52, 'home_boost': 0.09, 'spin': 0.7, 'pace': 0.5},
    'RR':  {'base': 16.19, 'home_boost': 0.05, 'spin': 0.5, 'pace': 0.6},
    'PBKS':{'base': 15.31, 'home_boost': 0.04, 'spin': 0.4, 'pace': 0.7},
    'DC':  {'base': 13.35, 'home_boost': 0.06, 'spin': 0.5, 'pace': 0.6},
    'KKR': {'base': 12.85, 'home_boost': 0.07, 'spin': 0.7, 'pace': 0.4},
    'CSK': {'base': 11.66, 'home_boost': 0.12, 'spin': 0.9, 'pace': 0.3},
    'MI':  {'base': 7.42,  'home_boost': 0.10, 'spin': 0.3, 'pace': 0.8},
    'LSG': {'base': 7.26,  'home_boost': 0.03, 'spin': 0.4, 'pace': 0.7}
}

venue_profile = {
    'Ahmedabad': {'pace_factor': 1.1, 'spin_factor': 0.9, 'home_teams': ['GT']},
    'Bangalore': {'pace_factor': 1.3, 'spin_factor': 0.7, 'home_teams': ['RCB']},
    'Mumbai':   {'pace_factor': 1.0, 'spin_factor': 0.9, 'home_teams': ['MI']},
    'Delhi':    {'pace_factor': 1.0, 'spin_factor': 1.0, 'home_teams': ['DC']},
    'Chennai':  {'pace_factor': 0.8, 'spin_factor': 1.2, 'home_teams': ['CSK']},
    'Kolkata':  {'pace_factor': 0.9, 'spin_factor': 1.1, 'home_teams': ['KKR']},
    'Hyderabad':{'pace_factor': 1.0, 'spin_factor': 1.0, 'home_teams': ['SRH']},
    'Jaipur':   {'pace_factor': 1.0, 'spin_factor': 1.0, 'home_teams': ['RR']}
}

def simulate_match(team1, team2, venue):
    s1 = strength_params[team1]['base']
    s2 = strength_params[team2]['base']
    
    venue_data = venue_profile[venue]
    if team1 in venue_data['home_teams']:
        s1 += strength_params[team1]['home_boost'] * 5
    if team2 in venue_data['home_teams']:
        s2 += strength_params[team2]['home_boost'] * 5
    
    prob_toss1 = 0.5 + (s1 - s2) / 40
    prob_toss1 = np.clip(prob_toss1, 0.4, 0.6)
    toss_winner = team1 if np.random.random() < prob_toss1 else team2
    
    pace_factor = venue_data['pace_factor']
    prob_bat_first = 0.5 + (pace_factor - 1.0) * 0.3
    prob_bat_first = np.clip(prob_bat_first, 0.3, 0.7)
    toss_decision = 'bat' if np.random.random() < prob_bat_first else 'field'
    
    base_win_prob = s1 / (s1 + s2)
    if toss_winner == team1 and toss_decision == 'bat':
        base_win_prob += 0.08
    elif toss_winner == team2 and toss_decision == 'bat':
        base_win_prob -= 0.08
    elif toss_winner == team1 and toss_decision == 'field':
        base_win_prob += 0.04
    elif toss_winner == team2 and toss_decision == 'field':
        base_win_prob -= 0.04
    base_win_prob = np.clip(base_win_prob, 0.2, 0.8)
    
    winner = team1 if np.random.random() < base_win_prob else team2
    return toss_winner, toss_decision, winner

# Generate 10,000 matches
num_matches = 10000
matches = []
for _ in range(num_matches):
    team1, team2 = np.random.choice(teams, size=2, replace=False)
    venue = np.random.choice(venues)
    toss_winner, toss_decision, winner = simulate_match(team1, team2, venue)
    matches.append([team1, team2, venue, toss_winner, toss_decision, winner])

df = pd.DataFrame(matches, columns=['team1', 'team2', 'venue', 'toss_winner', 'toss_decision', 'winner'])
df.to_csv('data/ipl_matches.csv', index=False)
print(f"Generated {len(df)} matches and saved to data/ipl_matches.csv\n")

# ============================================================
# 2. ADVANCED FEATURE ENGINEERING
# ============================================================
print("Engineering features...")

def team_base_strength(team):
    return strength_params[team]['base']

df['team1_strength'] = df['team1'].apply(team_base_strength)
df['team2_strength'] = df['team2'].apply(team_base_strength)
df['strength_diff'] = df['team1_strength'] - df['team2_strength']

df['toss_winner_is_team1'] = (df['toss_winner'] == df['team1']).astype(int)
df['toss_decision_bat'] = (df['toss_decision'] == 'bat').astype(int)

venue_toss_bias = df.groupby('venue')['toss_winner_is_team1'].mean().to_dict()
df['venue_toss_bias'] = df['venue'].map(venue_toss_bias)

df['team1_recent_form'] = np.random.uniform(0.4, 0.9, len(df))
df['team2_recent_form'] = np.random.uniform(0.4, 0.9, len(df))
df['h2h_streak'] = np.random.choice([-1,0,1], len(df), p=[0.3,0.4,0.3])

df['toss_x_venue'] = df['toss_winner_is_team1'] * df['venue_toss_bias']
df['strength_x_form'] = df['strength_diff'] * (df['team1_recent_form'] - df['team2_recent_form'])

le_team = LabelEncoder()
le_venue = LabelEncoder()
df['team1_enc'] = le_team.fit_transform(df['team1'])
df['team2_enc'] = le_team.transform(df['team2'])
df['venue_enc'] = le_venue.fit_transform(df['venue'])

df['target'] = (df['winner'] == df['team1']).astype(int)

feature_cols = [
    'team1_enc', 'team2_enc', 'venue_enc',
    'toss_winner_is_team1', 'toss_decision_bat',
    'strength_diff', 'venue_toss_bias',
    'team1_recent_form', 'team2_recent_form',
    'h2h_streak', 'toss_x_venue', 'strength_x_form'
]

X = df[feature_cols]
y = df['target']

# ============================================================
# 3. TRAIN/VALIDATION SPLIT & SCALING
# ============================================================
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

# ============================================================
# 4. ADVANCED MODEL: XGBOOST + OPTUNA TUNING (with fallback)
# ============================================================
print("\nTraining advanced ensemble model...")

if ADVANCED_AVAILABLE:
    # Optuna objective function
    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 100, 500),
            'max_depth': trial.suggest_int('max_depth', 4, 12),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'gamma': trial.suggest_float('gamma', 0, 5),
            'reg_alpha': trial.suggest_float('reg_alpha', 0, 2),
            'reg_lambda': trial.suggest_float('reg_lambda', 0, 2),
            'random_state': 42
        }
        model = xgb.XGBClassifier(**params, eval_metric='logloss', use_label_encoder=False)
        cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='roc_auc')
        return cv_scores.mean()
    
    study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=20, show_progress_bar=True)
    best_params = study.best_params
    print(f"Best XGBoost params: {best_params}")
    
    xgb_model = xgb.XGBClassifier(**best_params, eval_metric='logloss', use_label_encoder=False, random_state=42)
    xgb_model.fit(X_train_scaled, y_train)
    
    rf_model = RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42, class_weight='balanced')
    rf_model.fit(X_train_scaled, y_train)
    
    gb_model = GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, max_depth=5, random_state=42)
    gb_model.fit(X_train_scaled, y_train)
    
    ensemble = VotingClassifier(
        estimators=[('xgb', xgb_model), ('rf', rf_model), ('gb', gb_model)],
        voting='soft', weights=[2,1,1]
    )
    ensemble.fit(X_train_scaled, y_train)
    final_model = ensemble
    
else:
    # Fallback: Random Forest with GridSearchCV
    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [8, 12, 16],
        'min_samples_split': [2, 5, 10],
        'class_weight': ['balanced', None]
    }
    rf_base = RandomForestClassifier(random_state=42)
    grid = GridSearchCV(rf_base, param_grid, cv=5, scoring='roc_auc', n_jobs=-1)
    grid.fit(X_train_scaled, y_train)
    final_model = grid.best_estimator_
    print(f"Best RF params: {grid.best_params_}")

# Predictions
y_pred_proba = final_model.predict_proba(X_val_scaled)[:, 1]
y_pred = (y_pred_proba >= 0.5).astype(int)

# ============================================================
# 5. EVALUATION METRICS
# ============================================================
accuracy = accuracy_score(y_val, y_pred)
roc_auc = roc_auc_score(y_val, y_pred_proba)
logloss_val = log_loss(y_val, y_pred_proba)

print("\n" + "="*50)
print("MODEL PERFORMANCE ON VALIDATION SET")
print("="*50)
print(f"Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"ROC-AUC:   {roc_auc:.4f}")
print(f"Log Loss:  {logloss_val:.4f}")
print("\nClassification Report:")
print(classification_report(y_val, y_pred, target_names=['Team2 Wins', 'Team1 Wins']))

# Feature importance (for tree-based)
if hasattr(final_model, 'feature_importances_'):
    importances = final_model.feature_importances_
elif hasattr(final_model, 'estimators_') and hasattr(final_model.estimators_[0], 'feature_importances_'):
    importances = np.mean([est.feature_importances_ for est in final_model.estimators_], axis=0)
else:
    importances = None

if importances is not None:
    print("\n📊 FEATURE IMPORTANCES:")
    for feat, imp in sorted(zip(feature_cols, importances), key=lambda x: x[1], reverse=True)[:10]:
        print(f"   {feat}: {imp:.4f}")

# ============================================================
# 6. SAVE ALL ARTIFACTS
# ============================================================
joblib.dump(final_model, 'models/match_winner_model.pkl')
joblib.dump({
    'team_encoder': le_team,
    'venue_encoder': le_venue,
    'feature_columns': feature_cols,
    'model_type': 'ensemble' if ADVANCED_AVAILABLE else 'random_forest',
    'best_params': best_params if ADVANCED_AVAILABLE else grid.best_params_
}, 'models/label_encoders.pkl')
joblib.dump(scaler, 'models/scaler.pkl')
joblib.dump(df.columns.tolist(), 'models/data_columns.pkl')

print("\n✅ All models and encoders saved in 'models/' directory.")
print("   - match_winner_model.pkl")
print("   - label_encoders.pkl")
print("   - scaler.pkl")
print("   - data_columns.pkl")