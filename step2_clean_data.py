# =====================================================================
# STEP 2: DATA CLEANING (TURNING MESSY TEXT INTO CLEAN NUMBERS)
# =====================================================================

import pandas as pd
import numpy as np

print("Step 2 is running... loading data...")
df = pd.read_csv('zomato.csv')

print("\n" + "=" * 55)
print("1. REMOVING DUPLICATE RESTAURANTS")
print("=" * 55)
print(f"Total rows before: {len(df)}")
# If two rows have the same restaurant 'name' and 'address', keep only one
df = df.drop_duplicates(subset=['name', 'address']).copy()
print(f"Total rows after removing duplicates: {len(df)}")

print("\n" + "=" * 55)
print("2. CLEANING THE RATING COLUMN ('rate')")
print("=" * 55)
# Show an example before cleaning
print(f"Example rating before: {df['rate'].iloc[0]}  (Type: text)")

# Remove rows that have no rating, or say 'NEW' or '-'
df = df[~df['rate'].isin(['NEW', '-', None]) & df['rate'].notnull()].copy()

# Cut off the '/5' part and turn the text into a float decimal (e.g. '4.1/5' -> 4.1)
df['rate_clean'] = df['rate'].apply(lambda x: float(str(x).split('/')[0].strip()))

print(f"Example rating after : {df['rate_clean'].iloc[0]}  (Type: number)")
print(f"Lowest rating in data: {df['rate_clean'].min()}")
print(f"Highest rating in data: {df['rate_clean'].max()}")
print(f"Average rating in Bangalore: {df['rate_clean'].mean():.2f}")

print("\n" + "=" * 55)
print("3. CLEANING THE COST COLUMN ('approx_cost')")
print("=" * 55)
# Function to remove commas like '1,200' -> 1200.0
def clean_cost(val):
    if pd.isna(val):
        return np.nan
    val_str = str(val).replace(',', '').strip()
    try:
        return float(val_str)
    except:
        return np.nan

df['cost'] = df['approx_cost(for two people)'].apply(clean_cost)
# Remove any row that was missing a cost or location
df = df.dropna(subset=['cost', 'location', 'cuisines', 'rest_type']).copy()

print(f"Lowest cost for two : Rs. {df['cost'].min():.0f}")
print(f"Highest cost for two: Rs. {df['cost'].max():.0f}")
print(f"Average cost for two: Rs. {df['cost'].mean():.0f}")

print("\n" + "=" * 55)
print("4. CONVERTING YES / NO TO 1 / 0")
print("=" * 55)
# 1 = Yes, 0 = No
df['online_order'] = df['online_order'].map({'Yes': 1, 'No': 0}).fillna(0).astype(int)
df['book_table'] = df['book_table'].map({'Yes': 1, 'No': 0}).fillna(0).astype(int)

print(f"Restaurants with Online Ordering: {(df['online_order'] == 1).sum()} ({(df['online_order'].mean()*100):.1f}%)")
print(f"Restaurants with Table Booking  : {(df['book_table'] == 1).sum()} ({(df['book_table'].mean()*100):.1f}%)")

# Save this clean data into a smaller, fast file so we don't have to clean again!
df.to_csv('zomato_cleaned.csv', index=False)
print("\n" + "=" * 55)
print("SUCCESS: Cleaned data saved to 'zomato_cleaned.csv'!")
print(f"Final clean restaurants ready for training: {len(df)}")
print("=" * 55)
