# =====================================================================
# MUST DO #1: EDA VISUAL REPORT
# Generates 8 charts covering your entire dataset visually
# Run with: python eda_visuals.py
# =====================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings('ignore')

# Set visual style
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False

print("Loading data for EDA visuals...")
df = pd.read_csv('zomato_cleaned.csv')
df['is_success'] = (df['rate_clean'] >= 3.75).astype(int)
df['primary_cuisine'] = df['cuisines'].apply(lambda x: str(x).split(',')[0].strip())
df['primary_rest_type'] = df['rest_type'].apply(lambda x: str(x).split(',')[0].strip())
df['listed_in(type)'] = df['listed_in(type)'].fillna('Unknown')

print(f"Dataset: {len(df):,} unique restaurants | {df['is_success'].mean()*100:.1f}% are successful")

# ============================
# FIGURE 1: Overview Dashboard
# ============================
fig1, axes = plt.subplots(2, 3, figsize=(18, 11))
fig1.suptitle('Zomato Bangalore — Restaurant Success Analysis\nExploratory Data Analysis Report',
              fontsize=16, fontweight='bold', y=1.01)

# --- Chart 1: Rating Distribution ---
ax = axes[0, 0]
n, bins, patches = ax.hist(df['rate_clean'], bins=28, color='steelblue', edgecolor='white', alpha=0.85)
ax.axvline(3.75, color='crimson', linestyle='--', linewidth=2, label='Success Threshold (3.75)')
ax.axvline(df['rate_clean'].mean(), color='orange', linestyle='--', linewidth=1.5,
           label=f'Mean Rating ({df["rate_clean"].mean():.2f})')
ax.set_title('Distribution of Restaurant Ratings', fontsize=12, fontweight='bold')
ax.set_xlabel('Rating (/5)')
ax.set_ylabel('Number of Restaurants')
ax.legend(fontsize=8)
# Colour bars red below threshold, green above
for patch, left_edge in zip(patches, bins[:-1]):
    patch.set_facecolor('#e74c3c' if left_edge < 3.75 else '#2ecc71')

# --- Chart 2: Success vs Risk Count ---
ax = axes[0, 1]
labels = ['High Risk\n(Rating < 3.75)', 'Successful\n(Rating >= 3.75)']
counts = [df['is_success'].eq(0).sum(), df['is_success'].eq(1).sum()]
colors = ['#e74c3c', '#2ecc71']
bars = ax.bar(labels, counts, color=colors, edgecolor='white', width=0.5)
for bar, count in zip(bars, counts):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
            f'{count:,}\n({count/len(df)*100:.1f}%)', ha='center', fontsize=10, fontweight='bold')
ax.set_title('Target Class Distribution\n(Success vs High Risk)', fontsize=12, fontweight='bold')
ax.set_ylabel('Number of Restaurants')
ax.set_ylim(0, max(counts) * 1.18)

# --- Chart 3: Online Order Impact ---
ax = axes[0, 2]
online_success = df.groupby('online_order')['is_success'].mean() * 100
bar_colors = ['#e74c3c', '#2ecc71']
xlabels = ['No Online\nDelivery', 'Has Online\nDelivery']
bars = ax.bar(xlabels, online_success.values, color=bar_colors, width=0.5, edgecolor='white')
for bar, val in zip(bars, online_success.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f'{val:.1f}%', ha='center', fontsize=12, fontweight='bold')
ax.set_title('Online Delivery vs Success Rate', fontsize=12, fontweight='bold')
ax.set_ylabel('Success Rate (%)')
ax.set_ylim(0, 70)

# --- Chart 4: Cost Distribution ---
ax = axes[1, 0]
ax.hist(df['cost'], bins=35, color='darkorange', edgecolor='white', alpha=0.85)
ax.axvline(df['cost'].median(), color='navy', linestyle='--', linewidth=2,
           label=f'Median: Rs. {df["cost"].median():.0f}')
ax.axvline(1050, color='crimson', linestyle='--', linewidth=1.5,
           label='Outlier Threshold: Rs. 1,050')
ax.set_title('Cost for Two Distribution', fontsize=12, fontweight='bold')
ax.set_xlabel('Approx Cost for Two (Rs.)')
ax.set_ylabel('Number of Restaurants')
ax.legend(fontsize=8)

# --- Chart 5: Top 10 Busiest Locations ---
ax = axes[1, 1]
top_locs = df['location'].value_counts().head(10)
colors_locs = plt.cm.Blues(np.linspace(0.4, 0.9, len(top_locs)))[::-1]
bars = ax.barh(top_locs.index[::-1], top_locs.values[::-1], color=colors_locs)
for bar, val in zip(bars, top_locs.values[::-1]):
    ax.text(bar.get_width() + 5, bar.get_y() + bar.get_height()/2,
            str(val), va='center', fontsize=8)
ax.set_title('Top 10 Busiest Neighborhoods\n(by Restaurant Count)', fontsize=12, fontweight='bold')
ax.set_xlabel('Number of Restaurants')

# --- Chart 6: Book Table Impact ---
ax = axes[1, 2]
book_success = df.groupby('book_table')['is_success'].mean() * 100
xlabels2 = ['No Table\nBooking', 'Accepts Table\nBooking']
bars = ax.bar(xlabels2, book_success.values, color=['#e67e22', '#3498db'], width=0.5, edgecolor='white')
for bar, val in zip(bars, book_success.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f'{val:.1f}%', ha='center', fontsize=12, fontweight='bold')
ax.set_title('Table Booking vs Success Rate', fontsize=12, fontweight='bold')
ax.set_ylabel('Success Rate (%)')
ax.set_ylim(0, 90)

plt.tight_layout()
fig1.savefig('eda_overview.png', dpi=150, bbox_inches='tight')
print("Chart 1/2 saved: eda_overview.png")

# ============================
# FIGURE 2: Deep Dive Dashboard
# ============================
fig2, axes2 = plt.subplots(1, 3, figsize=(18, 6))
fig2.suptitle('Zomato Bangalore — Cuisine, Outlet & Neighborhood Deep Dive',
              fontsize=15, fontweight='bold')

# --- Chart 7: Top 10 Cuisines by Count ---
ax = axes2[0]
top_cuis = df['primary_cuisine'].value_counts().head(10)
colors_c = plt.cm.Purples(np.linspace(0.4, 0.9, len(top_cuis)))[::-1]
bars = ax.barh(top_cuis.index[::-1], top_cuis.values[::-1], color=colors_c)
for bar, val in zip(bars, top_cuis.values[::-1]):
    ax.text(bar.get_width() + 5, bar.get_y() + bar.get_height()/2,
            str(val), va='center', fontsize=8)
ax.set_title('Top 10 Popular Cuisines', fontsize=12, fontweight='bold')
ax.set_xlabel('Number of Restaurants')

# --- Chart 8: Success Rate by Top Cuisines ---
ax = axes2[1]
cuisine_success = df.groupby('primary_cuisine')['is_success'].agg(['mean', 'count'])
cuisine_success = cuisine_success[cuisine_success['count'] >= 50]
cuisine_success['pct'] = cuisine_success['mean'] * 100
top_cuis_success = cuisine_success.sort_values('pct', ascending=False).head(10)
bar_vals = top_cuis_success['pct'].values
bar_colors2 = ['#2ecc71' if v >= 50 else '#e74c3c' for v in bar_vals]
bars = ax.bar(range(len(top_cuis_success)), bar_vals, color=bar_colors2, edgecolor='white')
ax.set_xticks(range(len(top_cuis_success)))
ax.set_xticklabels(top_cuis_success.index, rotation=35, ha='right', fontsize=8)
ax.axhline(50, color='navy', linestyle='--', linewidth=1, label='50% baseline')
ax.set_title('Success Rate % by Cuisine\n(min. 50 restaurants)', fontsize=12, fontweight='bold')
ax.set_ylabel('Success Rate (%)')
ax.legend(fontsize=8)
for bar, val in zip(bars, bar_vals):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f'{val:.0f}%', ha='center', fontsize=7)

# --- Chart 9: Votes distribution (log scale to show outliers) ---
ax = axes2[2]
ax.hist(np.log1p(df['votes']), bins=30, color='teal', edgecolor='white', alpha=0.85)
ax.set_title('Customer Votes Distribution\n(Log Scale — Shows Viral Outliers)', fontsize=12, fontweight='bold')
ax.set_xlabel('log(1 + Votes)')
ax.set_ylabel('Number of Restaurants')
ax.text(0.98, 0.95, f'Median: {df["votes"].median():.0f} votes\nMax: {df["votes"].max():,} votes',
        transform=ax.transAxes, ha='right', va='top', fontsize=9,
        bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

plt.tight_layout()
fig2.savefig('eda_deep_dive.png', dpi=150, bbox_inches='tight')
print("Chart 2/2 saved: eda_deep_dive.png")
print("\nAll EDA charts generated successfully!")
print("Files saved in your archive folder:")
print("  -> eda_overview.png  (6 charts)")
print("  -> eda_deep_dive.png (3 charts)")
