# =====================================================================
# STEP 5A: TESTING YOUR MODEL ON A BRAND NEW RESTAURANT IDEA
# =====================================================================

import joblib
import pandas as pd

# 1. Load the trained model and helper metadata
model = joblib.load('restaurant_success_model.joblib')
metadata = joblib.load('model_metadata.joblib')
neigh_stats = metadata['neighborhood_stats']

# 2. Enter a hypothetical restaurant idea:
my_restaurant = {
    'location_clean'   : 'Indiranagar',
    'cuisine_clean'    : 'Continental',
    'rest_type_clean'  : 'Cafe',
    'cost'             : 700,
    'online_order'     : 1,  # 1 = Yes, 0 = No
    'book_table'       : 1,  # 1 = Yes, 0 = No
    'cuisine_count'    : 2
}

# Automatically look up competition and neighborhood pricing
loc = my_restaurant['location_clean']
if loc in neigh_stats:
    comp_density = neigh_stats[loc]['competition_density']
    avg_cost = neigh_stats[loc]['mean_loc_cost']
else:
    comp_density = 50
    avg_cost = 500

my_restaurant['competition_density'] = comp_density
my_restaurant['cost_ratio'] = round(my_restaurant['cost'] / avg_cost, 2)

# Convert into a DataFrame row
input_df = pd.DataFrame([my_restaurant])

# Ask the model for prediction!
prediction = model.predict(input_df)[0]
probability = model.predict_proba(input_df)[0][1] * 100

print("=" * 55)
print("RESTAURANT SUCCESS PREDICTION REPORT")
print("=" * 55)
print(f"Location             : {my_restaurant['location_clean']}")
print(f"Cuisine              : {my_restaurant['cuisine_clean']}")
print(f"Cost for Two         : Rs. {my_restaurant['cost']} (Locality Avg: Rs. {avg_cost:.0f})")
print(f"Online Order Enabled : {'Yes' if my_restaurant['online_order'] == 1 else 'No'}")
print(f"Local Competitors    : {comp_density} restaurants nearby")
print("-" * 55)
print(f"SUCCESS PROBABILITY  : {probability:.1f}%")

if prediction == 1:
    print("VERDICT              : LIKELY TO SUCCEED! (High Customer Rating & Demand)")
else:
    print("VERDICT              : HIGH RISK (Consider adjusting pricing or cuisine)")
print("=" * 55)
