import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, roc_auc_score, accuracy_score, f1_score

print("=" * 60)
print("PHASE 1: LOADING & DE-DUPLICATING DATA")
print("=" * 60)

# 1. Load data
df = pd.read_csv('zomato.csv')
print(f"Total raw rows: {len(df)}")

# 2. De-duplicate across search cities
df = df.drop_duplicates(subset=['name', 'address']).copy()
print(f"Unique restaurants after de-duplication: {len(df)}")

# 3. Clean rating & filter unrated
df = df[~df['rate'].isin(['NEW', '-', None]) & df['rate'].notnull()].copy()
df['rate_clean'] = df['rate'].apply(lambda x: float(str(x).split('/')[0].strip()))
print(f"Restaurants with valid ratings: {len(df)}")

# 4. Clean approx cost
def clean_cost(val):
    if pd.isna(val):
        return np.nan
    val_str = str(val).replace(',', '').strip()
    try:
        return float(val_str)
    except ValueError:
        return np.nan

df['cost'] = df['approx_cost(for two people)'].apply(clean_cost)
# Drop records missing critical basic info
df = df.dropna(subset=['cost', 'location', 'cuisines', 'rest_type']).copy()

# 5. Clean binary flags
df['online_order'] = df['online_order'].map({'Yes': 1, 'No': 0}).fillna(0).astype(int)
df['book_table'] = df['book_table'].map({'Yes': 1, 'No': 0}).fillna(0).astype(int)

print("\n" + "=" * 60)
print("PHASE 2: FEATURE ENGINEERING")
print("=" * 60)

# A. Primary Cuisine & Cuisine Count
df['primary_cuisine'] = df['cuisines'].apply(lambda x: str(x).split(',')[0].strip())
df['cuisine_count'] = df['cuisines'].apply(lambda x: len(str(x).split(',')))

# B. Simplify Rest Type (use first if multiple)
df['primary_rest_type'] = df['rest_type'].apply(lambda x: str(x).split(',')[0].strip())

# C. Group rare categories to prevent overfitting
def group_rare(series, min_count=40):
    counts = series.value_counts()
    frequent = counts[counts >= min_count].index
    return series.apply(lambda x: x if x in frequent else 'Other')

df['location_clean'] = group_rare(df['location'], min_count=30)
df['cuisine_clean'] = group_rare(df['primary_cuisine'], min_count=40)
df['rest_type_clean'] = group_rare(df['primary_rest_type'], min_count=30)

# D. Neighborhood Competition & Relative Cost Ratio
loc_stats = df.groupby('location_clean').agg(
    competition_density=('name', 'count'),
    mean_loc_cost=('cost', 'mean')
).reset_index()

df = df.merge(loc_stats, on='location_clean', how='left')
df['cost_ratio'] = df['cost'] / df['mean_loc_cost']

# E. Target Definition: Success = Rating >= 3.75
df['is_success'] = (df['rate_clean'] >= 3.75).astype(int)
success_rate = df['is_success'].mean() * 100
print(f"Target distribution -> Successful (>=3.75): {success_rate:.1f}%, High Risk (<3.75): {100-success_rate:.1f}%")

# Select final features
feature_cols_num = ['cost', 'online_order', 'book_table', 'cuisine_count', 'competition_density', 'cost_ratio']
feature_cols_cat = ['location_clean', 'cuisine_clean', 'rest_type_clean']
X = df[feature_cols_num + feature_cols_cat]
y = df['is_success']

print("\n" + "=" * 60)
print("PHASE 3: TRAIN / TEST SPLIT & PIPELINE SETUP")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"Training set: {X_train.shape[0]} samples")
print(f"Testing set:  {X_test.shape[0]} samples")

# Preprocessing Pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), feature_cols_num),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), feature_cols_cat)
    ]
)

print("\n" + "=" * 60)
print("PHASE 4: MODEL TRAINING & BENCHMARKING")
print("=" * 60)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=12, random_state=42),
    "XGBoost": XGBClassifier(n_estimators=150, max_depth=6, learning_rate=0.08, random_state=42, eval_metric='logloss')
}

results = {}
best_model_name = None
best_f1 = 0
best_pipeline = None

for name, clf in models.items():
    pipe = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', clf)
    ])
    
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]
    
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_proba)
    
    results[name] = {"Accuracy": acc, "F1-Score": f1, "ROC-AUC": roc}
    print(f"\n--- {name} ---")
    print(f"Accuracy : {acc:.4f}")
    print(f"F1-Score : {f1:.4f}")
    print(f"ROC-AUC  : {roc:.4f}")
    
    if f1 > best_f1:
        best_f1 = f1
        best_model_name = name
        best_pipeline = pipe

print("\n" + "=" * 60)
print("PHASE 5: SAVING ARTIFACTS FOR DEPLOYMENT")
print("=" * 60)

# Save the winning model
model_filename = "restaurant_success_model.joblib"
joblib.dump(best_pipeline, model_filename)
print(f"Best Model: '{best_model_name}' saved to {model_filename}")

# Save unique options for the UI
metadata = {
    "locations": sorted(df['location_clean'].unique().tolist()),
    "cuisines": sorted(df['cuisine_clean'].unique().tolist()),
    "rest_types": sorted(df['rest_type_clean'].unique().tolist()),
    "loc_stats": loc_stats.to_dict(orient='records')
}
joblib.dump(metadata, "model_metadata.joblib")
print("UI Metadata saved to model_metadata.joblib")
print("Ready for dashboard integration!")
