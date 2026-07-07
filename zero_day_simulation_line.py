import matplotlib.pyplot as plt

# Data in your specified order
approaches = ['Mixed / Unclear', 'Hold-out Attack Vectors', 'GANs (Synthetic Data)', 'Real-World Traffic']
counts = [3, 24, 2, 2]

# Create figure
fig, ax = plt.subplots(figsize=(10, 6))

# Plot line graph
ax.plot(approaches, counts, marker='o', linewidth=2.5, markersize=10,
        color='#1B4965', markerfacecolor='#EE6C4D', markeredgecolor='white', markeredgewidth=1.5)

# Add value labels above each point
for i, count in enumerate(counts):
    ax.text(i, count + 0.8, str(count), ha='center', va='bottom', 
            fontsize=12, fontweight='bold', color='#1B4965')

# Labels and title
ax.set_ylabel('Number of Studies (n)', fontsize=12, fontweight='bold')
ax.set_xlabel('Zero-Day Simulation Approach', fontsize=12, fontweight='bold')
ax.set_title('Distribution of Zero-Day Simulation Approaches Across 31 Studies', 
             fontsize=14, fontweight='bold')

# Set y-axis
ax.set_ylim(0, 28)
ax.set_yticks(range(0, 29, 4))

# Add grid
ax.grid(axis='y', linestyle='--', alpha=0.4)
ax.set_axisbelow(True)

# Remove top and right spines
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# Add shadow under line
ax.fill_between(range(len(approaches)), counts, 0, alpha=0.1, color='#1B4965')

# Adjust layout
plt.tight_layout()

# Save
plt.savefig('/mnt/g/HPDML/zero-day-research/zero_day_simulation_line.jpg', dpi=300)
plt.close()

print("Line graph saved successfully!")