import matplotlib.pyplot as plt
import numpy as np

# Save path
save_path = r"G:\HPDML\zero-day-research\dataset_usage_distribution_corrected.jpg"

# Data (sorted by number of studies - descending)
datasets = [
    'CICIDS2017', 'CSE-CIC-IDS2018', 'UNSW-NB15', 'NSL-KDD',
    'Real-World Traffic', 'N-BaIoT', 'CICIoT2023',
    'BoT-IoT', 'CICDDoS 2019', 'CIC-MalMem-2022', 'CICIoV2024',
    'DAPT 2020', 'EMBER', 'F2md Platform', 'ICI-ToN-IoT',
    'IoT-23', 'MQTT-IoT', 'Real 5G testbed', 'Raw Network Flows',
    'TON-IoT', 'X-IIoTID', 'Campus network'
]

# Number of studies
counts = [
    10, 4, 4, 4, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1
]

# Create figure
fig, ax = plt.subplots(figsize=(15, 7), dpi=300)

# Plot line graph
x_positions = range(len(datasets))
ax.plot(x_positions, counts, marker='o', linewidth=2, markersize=7,
        color='#3498db', markerfacecolor='#e74c3c', markeredgecolor='black',
        markeredgewidth=1)

# Fill area under the line
ax.fill_between(x_positions, counts, alpha=0.15, color='#3498db')

# Set x-axis labels
ax.set_xticks(x_positions)
ax.set_xticklabels(datasets, rotation=90, ha='right', fontsize=8)

# Set labels and title
ax.set_xlabel('Dataset', fontsize=12, fontweight='bold')
ax.set_ylabel('Number of Studies (n)', fontsize=12, fontweight='bold')
ax.set_title('Dataset Usage Distribution Across 31 Reviewed Studies',
             fontsize=14, fontweight='bold', pad=15)

# Set y-axis
ax.set_ylim(0, 12)
ax.set_yticks(range(0, 13, 1))
ax.grid(axis='y', alpha=0.3, linestyle='--')

# Add value labels on each point
for i, (x, count) in enumerate(zip(x_positions, counts)):
    if count > 0:
        ax.text(x, count + 0.25, str(count), ha='center', va='bottom',
                fontsize=7, fontweight='bold')

# CORRECTED: Arrow pointing to "Real-World Traffic" (index 4)
real_world_index = 4  # Position of 'Real-World Traffic' in the list
real_world_count = counts[real_world_index]

ax.annotate('Only 2 studies with\nreal-world traffic',
            xy=(real_world_index, real_world_count), 
            xytext=(real_world_index + 5, real_world_count + 4),
            arrowprops=dict(arrowstyle='->', color='#e74c3c', lw=2),
            fontsize=10, color='#e74c3c', fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='white', 
                      edgecolor='#e74c3c', alpha=0.9))

# Highlight the real-world traffic point
ax.scatter(real_world_index, real_world_count, s=200, c='#e74c3c', 
           marker='o', edgecolor='black', zorder=5)

# Add horizontal reference line at y=1
ax.axhline(y=1, color='#95a5a6', linestyle=':', linewidth=1, alpha=0.5)

plt.tight_layout()
plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
plt.close()

print(f"✓ Corrected line graph saved to: {save_path}")
print("\n" + "="*60)
print("DATASET USAGE SUMMARY")
print("="*60)
print(f"{'Dataset':<25} {'Studies (n)':<15}")
print("-"*60)
for d, c in zip(datasets, counts):
    print(f"{d:<25} {c:<15}")
print("="*60)
print(f"Real-World Traffic index: {real_world_index} (corrected)")
print(f"Arrow now correctly points to Real-World Traffic (2 studies)")
print("="*60)