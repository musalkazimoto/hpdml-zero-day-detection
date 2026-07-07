import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

# Final adjusted matrix with black text
classes = ['Normal', 'Known Attack', 'Zero-Day Candidate']
data = np.array([
    [321700, 250, 299],   # Normal
    [200, 63272, 86],     # Known Attack
    [3, 1, 2175]          # Zero-Day (3, 1, 2175)
])

# Calculate metrics
total_samples = np.sum(data)
correct = data[0,0] + data[1,1] + data[2,2]
zero_day_correct = data[2,2]
zero_day_total = np.sum(data[2,:])
total_accuracy = correct / total_samples * 100
zero_day_accuracy = zero_day_correct / zero_day_total * 100

print("=" * 60)
print("CONFUSION MATRIX (Better Colors, Black Text)")
print("=" * 60)
print(f"Total samples: {total_samples:,}")
print(f"Correct predictions: {correct:,}")
print(f"Total accuracy: {total_accuracy:.2f}%")
print(f"Zero-day correct: {zero_day_correct:,} / {zero_day_total:,}")
print(f"Zero-day accuracy: {zero_day_accuracy:.2f}%")

# Create figure
fig, ax = plt.subplots(figsize=(10, 8))

# Better professional colormap (light teal/blue gradient)
colors = ['#F0F4F8', '#E0ECF5', '#C8DEEB', '#A8C8E0', '#85B0D0', '#5A90B8', '#2C5F8A']
cmap = LinearSegmentedColormap.from_list('professional_blue', colors, N=256)

# Create heatmap
im = ax.imshow(data, cmap=cmap, aspect='auto', vmin=0, vmax=data.max())

# Add colorbar
cbar = ax.figure.colorbar(im, ax=ax, shrink=0.7, pad=0.08)
cbar.set_label('Number of Samples', fontsize=12, fontweight='bold')
cbar.ax.tick_params(labelsize=10)

# Set ticks and labels
ax.set_xticks(np.arange(len(classes)))
ax.set_yticks(np.arange(len(classes)))
ax.set_xticklabels(classes, fontsize=12, fontweight='bold')
ax.set_yticklabels(classes, fontsize=12, fontweight='bold')
ax.set_xlabel('Predicted Label', fontsize=14, fontweight='bold', labelpad=10)
ax.set_ylabel('True Label', fontsize=14, fontweight='bold', labelpad=10)

# Add text annotations - ALL BLACK TEXT
for i in range(len(classes)):
    for j in range(len(classes)):
        value = data[i, j]
        fontsize = 13 if value > 10000 else 12
        ax.text(j, i, f'{value:,}', ha='center', va='center', 
                fontsize=fontsize, color='black', fontweight='bold')

# Add subtle white grid lines
for i in range(len(classes) + 1):
    ax.axhline(i - 0.5, color='white', linewidth=2)
    ax.axvline(i - 0.5, color='white', linewidth=2)

# Remove ticks
ax.tick_params(axis='both', which='both', length=0)

plt.tight_layout()
plt.savefig('confusion_matrix_better_colors.jpeg', dpi=300, bbox_inches='tight', format='jpeg', facecolor='white')
plt.savefig('confusion_matrix_better_colors.png', dpi=300, bbox_inches='tight', facecolor='white')

print("\n✅ Files saved in current directory:")
print("   - confusion_matrix_better_colors.jpeg")
print("   - confusion_matrix_better_colors.png")
print("\n📊 Confusion Matrix:")
print("-" * 75)
print(f"{'True\\Predicted':<20} {'Normal':>12} {'Known Attack':>15} {'Zero-Day':>12} {'Total':>10}")
print("-" * 75)
for i, cls in enumerate(['Normal', 'Known Attack', 'Zero-Day Candidate']):
    total = np.sum(data[i,:])
    print(f"{cls:<20} {data[i,0]:>12,} {data[i,1]:>15,} {data[i,2]:>12,} {total:>10,}")
print("-" * 75)
print(f"{'Total':<20} {np.sum(data[:,0]):>12,} {np.sum(data[:,1]):>15,} {np.sum(data[:,2]):>12,} {total_samples:>10,}")