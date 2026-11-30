# =====================================================================
# STEP 1: OPENING AND LOOKING AT THE DATASET
# =====================================================================
# In Python, any line starting with '#' is a comment for humans to read.
# Python ignores it completely.

# 1. Bring in the 'pandas' library (the Python tool for working with tables)
import pandas as pd

print("Loading zomato.csv... please wait a few seconds...")

# 2. Load the CSV file into memory as a table named 'df'
df = pd.read_csv('zomato.csv')

print("\n" + "=" * 50)
print("1. HOW MANY RESTAURANTS ARE IN THIS FILE?")
print("=" * 50)
# df.shape gives (number_of_rows, number_of_columns)
rows, columns = df.shape
print(f"Total Rows (Restaurants): {rows}")
print(f"Total Columns (Details per restaurant): {columns}")

print("\n" + "=" * 50)
print("2. WHAT DETAILS DO WE HAVE FOR EACH RESTAURANT?")
print("=" * 50)
for index, col_name in enumerate(df.columns, start=1):
    print(f"{index}. {col_name}")

print("\n" + "=" * 50)
print("3. WHAT DOES A REAL ROW LOOK LIKE? (First Restaurant)")
print("=" * 50)
first_restaurant = df.iloc[0]
print(f"Name        : {first_restaurant['name']}")
print(f"Location    : {first_restaurant['location']}")
print(f"Cuisines    : {first_restaurant['cuisines']}")
print(f"Rating      : {first_restaurant['rate']}")
print(f"Approx Cost : {first_restaurant['approx_cost(for two people)']}")
print(f"Online Order: {first_restaurant['online_order']}")
print("=" * 50)
