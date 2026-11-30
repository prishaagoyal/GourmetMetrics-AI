# =====================================================================
# STEP 4: TRAINING & COMPARING MACHINE LEARNING MODELS
# =====================================================================

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

print("Step 4 is running... loading feature dataset...")
df = pd.read_csv('zomato_features.csv')

# 1. Separate Features (X) and Target (y)
num_features = ['cost', 'online_order', 'book_table', 'cuisine_count', 'competition_density', 'cost_ratio']
cat_features = ['location_clean', 'cuisine_clean', 'rest_type_clean']

X = df[num_features + cat_features]
y = df['is_success']

print("\n" + "=" * 55)
print("1. SPLITTING DATA (80% STUDY, 20% EXAM)")
print("=" * 55)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"Study / Training set: {X_train.shape[0]} restaurants")
print(f"Exam / Testing set  : {X_test.shape[0]} restaurants (unseen by model)")

print("\n" + "=" * 55)
print("2. BUILDING PREPROCESSING PIPELINE")
print("=" * 55)
# Numbers are scaled, categories (like 'Indiranagar') are converted to 1s and 0s
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), num_features),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_features)
    ]
)
print("Pipeline configured: scales numbers and one-hot encodes categories.")

print("\n" + "=" * 55)
print("3. TRAINING & EVALUATING 3 MODELS")
print("=" * 55)

models = {
    "1. Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "2. Random Forest"      : RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42),
    "3. XGBoost Classifier" : XGBClassifier(n_estimators=120, max_depth=5, learning_rate=0.08, random_state=42, eval_metric='logloss')
}

best_model_name = None
best_acc = 0
best_pipeline = None

for name, clf in models.items():
    print(f"\nTraining {name}...")
    pipeline = Pipeline([
        ('prep', preprocessor),
        ('model', clf)
    ])
    
    # Train model on 80% data
    pipeline.fit(X_train, y_train)
    
    # Test model on 20% unseen data
    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]
    
    acc = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)
    roc = roc_auc_score(y_test, probabilities)
    
    print(f" -> Accuracy : {acc * 100:.2f}% (How many it got right)")
    print(f" -> F1-Score : {f1:.4f} (Balance between Precision & Recall)")
    print(f" -> ROC-AUC  : {roc:.4f} (Ability to distinguish Success vs Risk)")
    
    if acc > best_acc:
        best_acc = acc
        best_model_name = name
        best_pipeline = pipeline

print("\n" + "=" * 55)
print("4. SAVING THE WINNING MODEL FOR APPLICATION USE")
print("=" * 55)
print(f"The winner is: {best_model_name} with {best_acc * 100:.2f}% Accuracy!")

# Save the trained model to a file
joblib.dump(best_pipeline, 'restaurant_success_model.joblib')
print("Model saved to 'restaurant_success_model.joblib'")

# Save helper dropdown options for the website
metadata = {
    'locations': sorted(df['location_clean'].unique().tolist()),
    'cuisines': sorted(df['cuisine_clean'].unique().tolist()),
    'rest_types': sorted(df['rest_type_clean'].unique().tolist()),
    'neighborhood_stats': df.groupby('location_clean').agg(
        competition_density=('name', 'count'),
        mean_loc_cost=('cost', 'mean')
    ).to_dict(orient='index')
}
joblib.dump(metadata, 'model_metadata.joblib')
print("Dropdown options saved to 'model_metadata.joblib'")
print("\n" + "=" * 55)
print("ALL DONE! Your machine learning model is trained and ready.")
print("=" * 55)
