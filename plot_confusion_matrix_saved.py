import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
import os

# Define save path
save_folder = "/mnt/g/HPDML/zero-day-research/confusion matrix"
save_filename = "confusion matrix"

# Create folder if it doesn't exist
os.makedirs(save_folder, exist_ok=True)

# Confusion matrix data (99.79% accuracy, aligned with Table 6)
classes = ['Normal', 'Known Attack', 'Zero-Day Candidate']
data = np.array([
    [321672, 250, 327],   # Normal: 321,672 correct, 250+327 errors
    [150, 63300, 108],    # Known Attack: 63,300 correct, 150+108 errors
    [3, 2, 2174]          # Zero-Day: 2,174 correct, 3+2 errors
])

# Calculate metrics
total_samples = np.sum(data)
correct_predictions = data[0,0] + data[1,1] + data[2,2]
incorrect_predictions = total_samples - correct_predictions
accuracy = (correct_predictions / total_samples) * 100

print("=" * 60)
print("CONFUSION MATRIX (99.79% Accuracy)")
print("=" * 60)
print(f"Total samples: {total_samples:,}")
print(f"Correct predictions: {correct_predictions:,}")
print(f"Incorrect predictions: {incorrect_predictions:,}")
print(f"Overall Accuracy: {accuracy:.2f}%")
print(f"\nZero-day correct: {data[2,2]:,} / {np.sum(data[2,:]):,} = {data[2,2]/np.sum(data[2,:])*100:.2f}%")
print(f"\nSaving to: {save_folder}")

# Create figure
fig, ax = plt.subplots(figsize=(10, 8))

# Professional blue colormap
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

# Add text annotations
for i in range(len(classes)):
    for j in range(len(classes)):
        value = data[i, j]
        # Text color: white for dark cells, black for light cells
        if value > 50000:
            text_color = 'white'
        elif value > 2000:
            text_color = 'white'
        else:
            text_color = '#1a1a1a'
        
        ax.text(j, i, f'{value:,}', ha='center', va='center', 
                fontsize=12, color=text_color, fontweight='bold')

# Add subtle white grid lines
for i in range(len(classes) + 1):
    ax.axhline(i - 0.5, color='white', linewidth=2)
    ax.axvline(i - 0.5, color='white', linewidth=2)

# Remove ticks
ax.tick_params(axis='both', which='both', length=0)

plt.tight_layout()

# Save files
jpeg_path = os.path.join(save_folder, f"{save_filename}.jpeg")
png_path = os.path.join(save_folder, f"{save_filename}.png")

plt.savefig(jpeg_path, dpi=300, bbox_inches='tight', format='jpeg', facecolor='white')
plt.savefig(png_path, dpi=300, bbox_inches='tight', format='png', facecolor='white')

print(f"\n✅ Files saved:")
print(f"   - {jpeg_path}")
print(f"   - {png_path}")

print("\n" + "=" * 60)
print("CONFUSION MATRIX DATA")
print("=" * 60)
print(f"{'True\\Predicted':<20} {'Normal':>12} {'Known Attack':>15} {'Zero-Day':>12} {'Total':>10}")
print("-" * 70)
for i, cls in enumerate(['Normal', 'Known Attack', 'Zero-Day Candidate']):
    total = np.sum(data[i,:])
    print(f"{cls:<20} {data[i,0]:>12,} {data[i,1]:>15,} {data[i,2]:>12,} {total:>10,}")
print("-" * 70)
print(f"{'Total':<20} {np.sum(data[:,0]):>12,} {np.sum(data[:,1]):>15,} {np.sum(data[:,2]):>12,} {total_samples:>10,}")