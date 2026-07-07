import matplotlib.pyplot as plt

# Create figure
fig, ax = plt.subplots(figsize=(10, 5))

# Data
x_positions = [0, 1, 2, 3, 4]
counts = [3, 24, 2, 3, 2]
labels = ['Mixed / Unclear', 'Hold-out Attack Vectors', 'GANs (Synthetic Data)', 'Mixed / Unclear', 'Real-World Traffic']

# Plot line
ax.plot(x_positions, counts, marker='o', linewidth=2, markersize=8,
        color='#2E86AB', markerfacecolor='#F18F01')

# Add value labels above points
for i, (x, count) in enumerate(zip(x_positions, counts)):
    ax.text(x, count + 0.8, str(count), ha='center', va='bottom', 
            fontsize=11, fontweight='bold')

# Set x-axis tick labels
ax.set_xticks(x_positions)
ax.set_xticklabels(labels, fontsize=9, rotation=15, ha='right')

# Labels and title
ax.set_ylabel('Number of Studies (n)', fontsize=12, fontweight='bold')
ax.set_xlabel('Zero-Day Simulation Approach', fontsize=12, fontweight='bold')
ax.set_title('Zero-Day Simulation Approach Distribution Across 31 Studies', 
             fontsize=12, fontweight='bold')

# Y-axis
ax.set_ylim(0, 28)
ax.set_yticks(range(0, 29, 4))

# Grid
ax.grid(axis='y', linestyle='--', alpha=0.5)
ax.set_axisbelow(True)

# Remove top and right spines
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# Shadow effect
ax.fill_between(x_positions, counts, 0, alpha=0.1, color='#2E86AB')

# Adjust layout
plt.tight_layout()

# Save
plt.savefig('/mnt/g/HPDML/zero-day-research/zigzag_simple.jpg', dpi=300)
plt.savefig('/mnt/g/HPDML/zero-day-research/zigzag_simple.pdf')

plt.close()

print("File saved: /mnt/g/HPDML/zero-day-research/zigzag_simple.jpg")