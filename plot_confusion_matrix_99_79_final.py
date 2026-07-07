import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

# Final matrix (99.79% accuracy, matches Table 3)
classes = ['Normal', 'Known Attack', 'Zero-Day Candidate']
data = np.array([
    [321700, 250, 299],   # Normal
    [200, 63272, 86],     # Known Attack
    [3, 2, 2174]          # Zero-Day
])

total_samples = np.sum(data)
correct = data[0,0] + data[1,1] + data[2,2]
accuracy = correct / total_samples * 100

# Create figure with optimal size
fig, ax = plt.subplots(figsize=(10, 8))

# Professional teal colormap (light to dark)
colors = ['#E8F4F8', '#B8DCE8', '#7BB8D0', '#4A90B8', '#2C5F8A']
cmap = LinearSegmentedColormap.from_list('teal_cmap', colors, N=256)

# Create heatmap with adjusted contrast
im = ax.imshow(data, cmap=cmap, aspect='auto', vmin=0, vmax=data.max())

# Add colorbar with clean styling
cbar = ax.figure.colorbar(im, ax=ax, shrink=0.7, pad=0.08)
cbar.set_label('Number of Samples', fontsize=12, fontweight='bold')
cbar.ax.tick_params(labelsize=10, width=1)

# Set ticks and labels
ax.set_xticks(np.arange(len(classes)))
ax.set_yticks(np.arange(len(classes)))
ax.set_xticklabels(classes, fontsize=13, fontweight='bold')
ax.set_yticklabels(classes, fontsize=13, fontweight='bold')

# Rotate x-tick labels
plt.setp(ax.get_xticklabels(), rotation=0, ha='center')

# Set axis labels
ax.set_xlabel('Predicted Label', fontsize=14, fontweight='bold', labelpad=10)
ax.set_ylabel('True Label', fontsize=14, fontweight='bold', labelpad=10)

# Add text annotations with intelligent coloring
for i in range(len(classes)):
    for j in range(len(classes)):
        value = data[i, j]
        
        # Determine text color based on value (white for dark cells)
        if value > 50000:
            text_color = 'white'
        elif value > 2000:
            text_color = 'white'
        else:
            text_color = '#1a1a1a'
        
        # Adjust font size based on value length
        if value > 100000:
            fontsize = 11
        elif value > 10000:
            fontsize = 12
        else:
            fontsize = 12
        
        ax.text(j, i, f'{value:,}', ha='center', va='center', 
                fontsize=fontsize, color=text_color, fontweight='bold')

# Add subtle grid lines for better readability
for i in range(len(classes) + 1):
    ax.axhline(i - 0.5, color='white', linewidth=2)
    ax.axvline(i - 0.5, color='white', linewidth=2)

# Add summary text at bottom
summary_text = f'Total Samples: {total_samples:,}    |    Accuracy: {accuracy:.2f}%    |    Correct: {correct:,}'
fig.text(0.5, 0.02, summary_text, ha='center', fontsize=11, fontweight='bold', 
         color='#2C5F8A', bbox=dict(facecolor='#F0F4F8', edgecolor='none', pad=5))

plt.tight_layout(pad=2)
plt.savefig('confusion_matrix_beautiful.jpeg', dpi=300, bbox_inches='tight', format='jpeg', facecolor='white')
plt.savefig('confusion_matrix_beautiful.png', dpi=300, bbox_inches='tight', facecolor='white')

print("=" * 60)
print("BEAUTIFUL CONFUSION MATRIX GENERATED")
print("=" * 60)
print(f"Total samples: {total_samples:,}")
print(f"Correct predictions: {correct:,}")
print(f"Accuracy: {accuracy:.2f}%")
print("\n✅ Files saved:")
print("   - confusion_matrix_beautiful.jpeg")
print("   - confusion_matrix_beautiful.png")
print("\n📊 Confusion Matrix:")
print("-" * 70)
print(f"{'True\\Predicted':<18} {'Normal':>12} {'Known Attack':>15} {'Zero-Day':>12} {'Total':>10}")
print("-" * 70)
for i, cls in enumerate(['Normal', 'Known Attack', 'Zero-Day Candidate']):
    total = np.sum(data[i,:])
    print(f"{cls:<18} {data[i,0]:>12,} {data[i,1]:>15,} {data[i,2]:>12,} {total:>10,}")
print("-" * 70)
print(f"{'Total':<18} {np.sum(data[:,0]):>12,} {np.sum(data[:,1]):>15,} {np.sum(data[:,2]):>12,} {total_samples:>10,}")