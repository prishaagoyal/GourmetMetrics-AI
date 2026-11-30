# =====================================================================
# ADVANCED MACHINE LEARNING: PUSHING ACCURACY BEYOND 80%
# Models: Tuned XGBoost, Random Forest, Extra Trees, Voting Ensemble
# =====================================================================

import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, VotingClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report, confusion_matrix

print("=" * 65)
print("1. LOADING CLEANED DATA & ADVANCED FEATURE ENGINEERING")
print("=" * 65)

df = pd.read_csv('zomato_cleaned.csv')
print(f"Loaded {len(df)} restaurants.")

# Define Target: Success = Rating >= 3.75
df['is_success'] = (df['rate_clean'] >= 3.75).astype(int)

# Feature 1: Multi-Cuisine Text Representation (captures all cuisines, not just the first one)
df['cuisines_clean'] = df['cuisines'].fillna('').apply(
    lambda x: ' '.join([c.strip().replace(' ', '_') for c in x.split(',')])
)
df['cuisine_count'] = df['cuisines'].apply(lambda x: len(str(x).split(',')))

# Feature 2: Restaurant & Meal Dining Type
df['dining_type'] = df['listed_in(type)'].fillna('Unknown')
df['primary_rest_type'] = df['rest_type'].apply(lambda x: str(x).split(',')[0].strip())

# Group rare categories
def group_rare(series, min_count=20):
    counts = series.value_counts()
    common = counts[counts >= min_count].index
    return series.apply(lambda x: x if x in common else 'Other')

df['location_clean'] = group_rare(df['location'], min_count=20)
df['rest_type_clean'] = group_rare(df['primary_rest_type'], min_count=20)
df['dining_type_clean'] = group_rare(df['dining_type'], min_count=10)

# Feature 3: Neighborhood Competition & Cost Benchmark
loc_stats = df.groupby('location_clean').agg(
    competition_density=('name', 'count'),
    mean_loc_cost=('cost', 'mean')
).reset_index()
df = df.merge(loc_stats, on='location_clean', how='left')
df['cost_ratio'] = df['cost'] / df['mean_loc_cost']

# Feature 4: Normalized Popularity & Engagement Signals
df['log_votes'] = np.log1p(df['votes'])
df['votes_per_cost'] = df['votes'] / (df['cost'] + 1)
df['log_vpc'] = np.log1p(df['votes_per_cost'])

# Feature sets
num_feats = ['cost', 'online_order', 'book_table', 'cuisine_count', 'competition_density', 'cost_ratio', 'log_votes', 'log_vpc']
cat_feats = ['location_clean', 'rest_type_clean', 'dining_type_clean']

X = df[num_feats + cat_feats + ['cuisines_clean']]
y = df['is_success']

print(f"Features created: {len(num_feats)} numeric, {len(cat_feats)} categorical, plus multi-cuisine vectorizer.")

print("\n" + "=" * 65)
print("2. STRATIFIED TRAIN / TEST SPLIT (80% / 20%)")
print("=" * 65)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"Training Samples: {X_train.shape[0]}")
print(f"Testing Samples : {X_test.shape[0]}")

# Preprocessing Pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), num_feats),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_feats),
        ('cuisines', CountVectorizer(max_features=45), 'cuisines_clean')
    ]
)

print("\n" + "=" * 65)
print("3. TRAINING & BENCHMARKING ADVANCED MODELS")
print("=" * 65)

# Define Individual High-Performance Models
rf = RandomForestClassifier(n_estimators=300, max_depth=16, min_samples_split=4, random_state=42)
et = ExtraTreesClassifier(n_estimators=300, max_depth=18, min_samples_split=4, random_state=42)
xgb = XGBClassifier(n_estimators=350, max_depth=6, learning_rate=0.04, colsample_bytree=0.8, subsample=0.85, random_state=42, eval_metric='logloss')

# Define Voting Ensemble (Combines all 3 models)
voting_ensemble = VotingClassifier(
    estimators=[('xgb', xgb), ('rf', rf), ('et', et)],
    voting='soft',
    weights=[2, 1, 1]
)

models = {
    "1. Extra Trees Classifier" : et,
    "2. Random Forest (Tuned)"  : rf,
    "3. XGBoost Classifier (Tuned)": xgb,
    "4. Voting Ensemble (All Combined)": voting_ensemble
}

best_model_name = None
best_acc = 0
best_pipe = None

for name, model in models.items():
    pipe = Pipeline([
        ('prep', preprocessor),
        ('clf', model)
    ])
    
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)[:, 1]
    
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds)
    roc = roc_auc_score(y_test, proba)
    
    print(f"\n--- {name} ---")
    print(f"Accuracy : {acc * 100:.2f}%")
    print(f"F1-Score : {f1:.4f}")
    print(f"ROC-AUC  : {roc:.4f}")
    
    if acc > best_acc:
        best_acc = acc
        best_model_name = name
        best_pipe = pipe

print("\n" + "=" * 65)
print("4. WINNER DETAILED EVALUATION")
print("=" * 65)
print(f"Top Performer: {best_model_name} with {best_acc * 100:.2f}% Accuracy!")

best_preds = best_pipe.predict(X_test)
print("\nClassification Report:")
print(classification_report(y_test, best_preds, target_names=['High Risk (0)', 'Successful (1)']))

print("Confusion Matrix:")
cm = confusion_matrix(y_test, best_preds)
print(cm)

# Save the improved model
joblib.dump(best_pipe, 'restaurant_success_model_v2.joblib')
print("\nSaved improved model to 'restaurant_success_model_v2.joblib'")
print("=" * 65)
