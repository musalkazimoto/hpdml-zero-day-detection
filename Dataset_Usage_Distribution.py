import matplotlib.pyplot as plt
import numpy as np
import os

# ============================================
# DATA
# ============================================
datasets = ['CICIDS2017', 'CSE-CIC-\nIDS2018', 'Custom/\nProprietary', 'UNSW-NB15', 
            'NSL-KDD', 'IoT-23', 'TON-IoT', 'Real-world\ntraffic', 'N-BaIoT', 'Edge-\nIIoTset']
usage_count = [7, 4, 5, 3, 3, 2, 2, 2, 1, 1]
percentages = [23.3, 13.3, 16.7, 10.0, 10.0, 6.7, 6.7, 6.7, 3.3, 3.3]

# ============================================
# SAVE PATH
# ============================================
save_path = r"G:\HPDML\zero-day-research\zeroday_Factors"
os.makedirs(save_path, exist_ok=True)

# ============================================
# CREATE LINE GRAPH
# ============================================
fig, ax = plt.subplots(figsize=(12, 6), dpi=300)

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 10

x_pos = np.arange(len(datasets))

# Line plot for usage count
line1 = ax.plot(x_pos, usage_count, marker='o', linewidth=2, markersize=8, 
                color='#2C3E50', label='Usage Count', markerfacecolor='white', 
                markeredgewidth=2, markeredgecolor='#2C3E50')

# Add value labels on markers
for i, (x, y) in enumerate(zip(x_pos, usage_count)):
    ax.annotate(str(y), xy=(x, y), xytext=(0, 10), 
                textcoords='offset points', ha='center', va='bottom',
                fontweight='bold', fontsize=9, color='#2C3E50')

# Create second y-axis for percentage
ax2 = ax.twinx()
line2 = ax2.plot(x_pos, percentages, marker='s', linewidth=2, markersize=8, 
                 color='#E74C3C', label='Percentage (%)', markerfacecolor='white',
                 markeredgewidth=2, markeredgecolor='#E74C3C', linestyle='--')

# Add value labels on markers
for i, (x, y) in enumerate(zip(x_pos, percentages)):
    ax2.annotate(f'{y}%', xy=(x, y), xytext=(0, -15), 
                 textcoords='offset points', ha='center', va='top',
                 fontweight='bold', fontsize=9, color='#E74C3C')

# Labels and title
ax.set_xlabel('Dataset', fontsize=12, fontweight='bold')
ax.set_ylabel('Usage Count (Number of Studies)', fontsize=12, fontweight='bold', color='#2C3E50')
ax2.set_ylabel('Percentage (%)', fontsize=12, fontweight='bold', color='#E74C3C')

ax.set_xticks(x_pos)
ax.set_xticklabels(datasets, rotation=45, ha='right', fontsize=9)
ax.set_ylim(0, 9)
ax2.set_ylim(0, 28)

# Colors for y-axis
ax.tick_params(axis='y', labelcolor='#2C3E50')
ax2.tick_params(axis='y', labelcolor='#E74C3C')

# Grid
ax.grid(axis='y', linestyle='--', alpha=0.5)

# Title
plt.title('Dataset Usage Distribution Across 30 Studies', fontsize=14, fontweight='bold', pad=20)

# Legend
lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, loc='upper right', fontsize=10)

plt.tight_layout()

# ============================================
# SAVE
# ============================================
jpeg_path = os.path.join(save_path, 'dataset_distribution_line.jpg')
plt.savefig(jpeg_path, dpi=300, bbox_inches='tight', facecolor='white', format='jpg')
print(f"✓ Line graph saved to: {jpeg_path}")

plt.close(fig)

print("\n" + "="*60)
print("LINE GRAPH GENERATED")
print("="*60)
print(f"Saved to: {save_path}")
print("  📊 dataset_distribution_line.jpg")
print("="*60)