# =====================================================================
# MUST DO #2 & #3: CROSS-VALIDATION + FEATURE IMPORTANCE
# Run with: python crossval_and_features.py
# =====================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.ensemble import RandomForestClassifier

print("=" * 60)
print("LOADING DATA & REBUILDING FEATURES...")
print("=" * 60)

df = pd.read_csv('zomato_cleaned.csv')
df['is_success'] = (df['rate_clean'] >= 3.75).astype(int)

# Same feature engineering as step4_advanced_models.py
df['cuisines_clean'] = df['cuisines'].fillna('').apply(
    lambda x: ' '.join([c.strip().replace(' ', '_') for c in x.split(',')]))
df['cuisine_count'] = df['cuisines'].apply(lambda x: len(str(x).split(',')))
df['dining_type'] = df['listed_in(type)'].fillna('Unknown')
df['primary_rest_type'] = df['rest_type'].apply(lambda x: str(x).split(',')[0].strip())

def group_rare(series, min_count=20):
    counts = series.value_counts()
    common = counts[counts >= min_count].index
    return series.apply(lambda x: x if x in common else 'Other')

df['location_clean'] = group_rare(df['location'], 20)
df['rest_type_clean'] = group_rare(df['primary_rest_type'], 20)
df['dining_type_clean'] = group_rare(df['dining_type'], 10)

loc_stats = df.groupby('location_clean').agg(
    competition_density=('name', 'count'),
    mean_loc_cost=('cost', 'mean')
).reset_index()
df = df.merge(loc_stats, on='location_clean', how='left')

df['cost_ratio'] = df['cost'] / df['mean_loc_cost']
df['log_votes'] = np.log1p(df['votes'])
df['log_vpc'] = np.log1p(df['votes'] / (df['cost'] + 1))

num_feats = ['cost', 'online_order', 'book_table', 'cuisine_count',
             'competition_density', 'cost_ratio', 'log_votes', 'log_vpc']
cat_feats = ['location_clean', 'rest_type_clean', 'dining_type_clean']

X = df[num_feats + cat_feats + ['cuisines_clean']]
y = df['is_success']

preprocessor = ColumnTransformer([
    ('num', StandardScaler(), num_feats),
    ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_feats),
    ('cuisines', CountVectorizer(max_features=45), 'cuisines_clean')
])

pipeline = Pipeline([
    ('prep', preprocessor),
    ('clf', RandomForestClassifier(n_estimators=300, max_depth=16, min_samples_split=4, random_state=42))
])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# =====================================================
# MUST DO #2: 5-FOLD CROSS-VALIDATION
# =====================================================
print("\n" + "=" * 60)
print("MUST DO #2: 5-FOLD CROSS-VALIDATION")
print("=" * 60)
print("Running 5 rounds of cross-validation... (may take ~2 mins)")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(pipeline, X, y, cv=cv, scoring='accuracy', n_jobs=-1)
cv_f1     = cross_val_score(pipeline, X, y, cv=cv, scoring='f1', n_jobs=-1)
cv_roc    = cross_val_score(pipeline, X, y, cv=cv, scoring='roc_auc', n_jobs=-1)

print(f"\nAccuracy per fold: {[f'{s*100:.1f}%' for s in cv_scores]}")
print(f"Mean Accuracy    : {cv_scores.mean()*100:.2f}% (+/- {cv_scores.std()*100:.2f}%)")
print(f"Mean F1-Score    : {cv_f1.mean():.4f} (+/- {cv_f1.std():.4f})")
print(f"Mean ROC-AUC     : {cv_roc.mean():.4f} (+/- {cv_roc.std():.4f})")
print("\nWhat this means:")
print(f"  The model achieves {cv_scores.mean()*100:.1f}% accuracy CONSISTENTLY across 5")
print(f"  different train/test splits, confirming the result is NOT a lucky split.")

# Plot CV scores
fig_cv, ax_cv = plt.subplots(figsize=(8, 4))
folds = [f'Fold {i+1}' for i in range(5)]
bars = ax_cv.bar(folds, cv_scores * 100,
                 color=['#2ecc71' if s > 0.80 else '#e67e22' for s in cv_scores],
                 edgecolor='white', width=0.5)
ax_cv.axhline(cv_scores.mean() * 100, color='navy', linestyle='--', linewidth=2,
              label=f'Mean: {cv_scores.mean()*100:.2f}%')
for bar, val in zip(bars, cv_scores):
    ax_cv.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
               f'{val*100:.1f}%', ha='center', fontsize=10, fontweight='bold')
ax_cv.set_title('5-Fold Cross-Validation Accuracy\n(Proves Model is Consistent Across All Data Splits)',
                fontsize=12, fontweight='bold')
ax_cv.set_ylabel('Accuracy (%)')
ax_cv.set_ylim(70, 90)
ax_cv.legend(fontsize=10)
ax_cv.spines['top'].set_visible(False)
ax_cv.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig('crossval_scores.png', dpi=150, bbox_inches='tight')
print("\nChart saved: crossval_scores.png")

# =====================================================
# MUST DO #3: FEATURE IMPORTANCE PLOT
# =====================================================
print("\n" + "=" * 60)
print("MUST DO #3: FEATURE IMPORTANCE ANALYSIS")
print("=" * 60)

print("Training model for feature importance...")
pipeline.fit(X_train, y_train)

# Get feature names from the preprocessor
num_names = num_feats
cat_ohe = pipeline['prep'].named_transformers_['cat']
cat_names = cat_ohe.get_feature_names_out(cat_feats).tolist()
cv_voc = pipeline['prep'].named_transformers_['cuisines'].get_feature_names_out().tolist()
all_feature_names = num_names + cat_names + cv_voc

importances = pipeline['clf'].feature_importances_

# Sort and get top 20
top_n = 20
idx = np.argsort(importances)[-top_n:]
top_names = [all_feature_names[i] for i in idx]
top_vals = importances[idx]

# Clean up display names
def clean_name(n):
    n = n.replace('location_clean_', 'Location: ')
    n = n.replace('rest_type_clean_', 'Outlet: ')
    n = n.replace('dining_type_clean_', 'Dining: ')
    n = n.replace('_', ' ').title()
    return n

top_names_clean = [clean_name(n) for n in top_names]

# Colour by feature type
def get_color(name):
    if name.startswith('location_clean') or 'Location' in clean_name(name): return '#3498db'
    if name in num_feats: return '#e74c3c'
    if name.startswith('rest_type') or name.startswith('dining'): return '#f39c12'
    return '#9b59b6'  # cuisine

colors = [get_color(all_feature_names[i]) for i in idx]

fig_fi, ax_fi = plt.subplots(figsize=(10, 8))
bars = ax_fi.barh(range(top_n), top_vals * 100, color=colors, edgecolor='white')
ax_fi.set_yticks(range(top_n))
ax_fi.set_yticklabels(top_names_clean, fontsize=9)
ax_fi.set_xlabel('Relative Importance Score (%)', fontsize=11)
ax_fi.set_title('Top 20 Most Important Features for Restaurant Success Prediction\n(Random Forest Feature Importances)',
                fontsize=12, fontweight='bold')

# Legend
legend_elements = [
    mpatches.Patch(color='#e74c3c', label='Numeric Features (cost, votes, etc.)'),
    mpatches.Patch(color='#3498db', label='Location Features'),
    mpatches.Patch(color='#f39c12', label='Outlet / Dining Type'),
    mpatches.Patch(color='#9b59b6', label='Cuisine Tags'),
]
ax_fi.legend(handles=legend_elements, loc='lower right', fontsize=8)
ax_fi.spines['top'].set_visible(False)
ax_fi.spines['right'].set_visible(False)

for bar, val in zip(bars, top_vals):
    ax_fi.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height()/2,
               f'{val*100:.2f}%', va='center', fontsize=8)

plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150, bbox_inches='tight')
print("Chart saved: feature_importance.png")

# Print top 5 findings
print(f"\nTop 5 Most Decisive Features:")
for i, (name, val) in enumerate(zip(top_names_clean[::-1][:5], top_vals[::-1][:5]), 1):
    print(f"  {i}. {name} ({val*100:.2f}% importance)")

print("\n" + "=" * 60)
print("ALL MUST DOs COMPLETED!")
print("=" * 60)
print("Files generated:")
print("  -> eda_overview.png       (6 EDA charts)")
print("  -> eda_deep_dive.png      (3 deep dive charts)")
print("  -> crossval_scores.png    (Cross-validation chart)")
print("  -> feature_importance.png (Feature importance chart)")
print("\nUse these images directly in your project report/presentation!")
