import matplotlib.pyplot as plt
import numpy as np

# Your actual data
episodes = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50]
train_acc = [60.00, 90.00, 97.50, 98.75, 100.00, 100.00, 100.00, 100.00, 100.00, 100.00, 100.00]
val_acc = [62.00, 91.00, 98.00, 98.75, 99.50, 99.50, 99.50, 99.50, 99.50, 99.50, 99.70]

# Create smooth interpolation for line
episodes_smooth = np.linspace(0, 50, 200)
train_smooth = np.interp(episodes_smooth, episodes, train_acc)
val_smooth = np.interp(episodes_smooth, episodes, val_acc)

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 11

fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(episodes_smooth, train_smooth, 'b-', linewidth=2.5, label='Training Accuracy')
ax.plot(episodes_smooth, val_smooth, 'r--', linewidth=2.5, label='Validation Accuracy')

ax.set_xlabel('Episode', fontsize=12, fontweight='bold')
ax.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
ax.set_title('Training and Validation Accuracy (No Overfitting)', fontsize=13, fontweight='bold')

# Zoom y-axis to show the gap clearly
ax.set_xlim(0, 50)
ax.set_ylim(95, 101)

ax.set_xticks(np.arange(0, 51, 5))
ax.set_yticks(np.arange(95, 101, 0.5))

ax.grid(True, linestyle='--', alpha=0.4)
ax.legend(loc='lower right')

final_gap = train_acc[-1] - val_acc[-1]
ax.annotate(f'Final gap: {final_gap:.2f}%', 
            xy=(episodes[-1], val_acc[-1]), 
            xytext=(episodes[-1] - 15, val_acc[-1] - 0.3),
            fontsize=9, fontweight='bold',
            arrowprops=dict(arrowstyle='->', color='gray', lw=1))

plt.tight_layout()
plt.savefig('training_validation_zoomed_gap.jpeg', dpi=300, bbox_inches='tight', format='jpeg', facecolor='white')
print("Saved: training_validation_zoomed_gap.jpeg")
print(f"Final gap: {final_gap:.2f}%")