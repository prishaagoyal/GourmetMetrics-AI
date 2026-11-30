# =====================================================================
# STEP 3: CREATING THE TARGET AND SMART FEATURES
# =====================================================================

import pandas as pd

print("Step 3 is running... loading clean data...")
# Notice we load our fast, cleaned file now!
df = pd.read_csv('zomato_cleaned.csv')

print("\n" + "=" * 55)
print("1. DEFINING THE 'SUCCESS' TARGET (0 or 1)")
print("=" * 55)
# If rating >= 3.75 -> 1 (Success), else -> 0 (High Risk)
df['is_success'] = (df['rate_clean'] >= 3.75).astype(int)

successful_count = (df['is_success'] == 1).sum()
risky_count = (df['is_success'] == 0).sum()
print(f"Successful restaurants (Rating >= 3.75): {successful_count} ({(successful_count/len(df)*100):.1f}%)")
print(f"High-risk restaurants  (Rating < 3.75) : {risky_count} ({(risky_count/len(df)*100):.1f}%)")
print("This creates a great balance between Success and Risk!")

print("\n" + "=" * 55)
print("2. EXTRACTING PRIMARY CUISINE & VARIETY")
print("=" * 55)
# Take the first cuisine listed (e.g., 'North Indian, Chinese' -> 'North Indian')
df['primary_cuisine'] = df['cuisines'].apply(lambda x: str(x).split(',')[0].strip())
# Count how many total cuisines they offer
df['cuisine_count'] = df['cuisines'].apply(lambda x: len(str(x).split(',')))

print(f"Example restaurant cuisine : {df['cuisines'].iloc[0]}")
print(f"Extracted Primary Cuisine  : {df['primary_cuisine'].iloc[0]}")
print(f"Total Cuisines Offered     : {df['cuisine_count'].iloc[0]}")

print("\n" + "=" * 55)
print("3. GROUPING RARE LOCATIONS & CUISINES")
print("=" * 55)
# If a location has fewer than 30 restaurants, label it 'Other' so model doesn't get confused
def group_rare(series, min_count=30):
    counts = series.value_counts()
    common_items = counts[counts >= min_count].index
    return series.apply(lambda x: x if x in common_items else 'Other')

df['location_clean'] = group_rare(df['location'], min_count=30)
df['cuisine_clean'] = group_rare(df['primary_cuisine'], min_count=40)
df['rest_type_clean'] = group_rare(df['rest_type'].apply(lambda x: str(x).split(',')[0].strip()), min_count=30)

print(f"Cleaned unique locations: {df['location_clean'].nunique()} (rare ones grouped to 'Other')")
print(f"Cleaned unique cuisines : {df['cuisine_clean'].nunique()}")

print("\n" + "=" * 55)
print("4. NEIGHBORHOOD COMPETITION & PRICING RATIO")
print("=" * 55)
# Calculate competition count and average cost per neighborhood
neighborhood_stats = df.groupby('location_clean').agg(
    competition_density=('name', 'count'),
    mean_loc_cost=('cost', 'mean')
).reset_index()

df = df.merge(neighborhood_stats, on='location_clean', how='left')

# Cost ratio: Is this restaurant more expensive (ratio > 1.0) or cheaper (ratio < 1.0) than neighbor average?
df['cost_ratio'] = (df['cost'] / df['mean_loc_cost']).round(2)

print("Top 3 most competitive neighborhoods in Bangalore:")
for idx, row in neighborhood_stats.sort_values(by='competition_density', ascending=False).head(3).iterrows():
    print(f" - {row['location_clean']}: {row['competition_density']} restaurants (Avg cost: Rs. {row['mean_loc_cost']:.0f})")

# Save this feature-rich dataset ready for machine learning!
df.to_csv('zomato_features.csv', index=False)
print("\n" + "=" * 55)
print("SUCCESS: Features saved to 'zomato_features.csv'!")
print(f"Total rows ready for model training: {len(df)}")
print("=" * 55)
