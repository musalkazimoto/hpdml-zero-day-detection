import matplotlib.pyplot as plt
import numpy as np

# Save path
save_path = r"G:\HPDML\zero-day-research\framework_analysis.jpg"

# Data
frameworks = ['ML/AI-Based', 'Hybrid', 'Federated\nLearning', 'Anomaly-\nBased', 'Signature-\nBased']
studies = [19, 7, 4, 1, 0]
percentages = [61.3, 22.6, 12.9, 3.2, 0]
accuracy = [97.31, 98.39, 94.40, 60.60, 0]

# Create figure with two subplots
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), dpi=300)

# ===========================================
# (a) Studies Distribution - Bar Chart
# ===========================================
colors_studies = ['#3498db', '#2ecc71', '#e67e22', '#e74c3c', '#95a5a6']
bars1 = ax1.bar(frameworks, studies, color=colors_studies, edgecolor='black', linewidth=1.2)
ax1.set_ylabel('Number of Studies (n)', fontsize=12, fontweight='bold')
ax1.set_xlabel('Framework Type', fontsize=12, fontweight='bold')
ax1.set_title('(a) Distribution of Studies by Framework Type', fontsize=13, fontweight='bold')
ax1.set_ylim(0, 22)
ax1.grid(axis='y', alpha=0.3, linestyle='--')

# Add value labels on bars
for bar, study, pct in zip(bars1, studies, percentages):
    if study > 0:
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f'n={study}\n({pct}%)', ha='center', va='bottom', fontsize=10, fontweight='bold')
    else:
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                 f'n={study}', ha='center', va='bottom', fontsize=10, fontweight='bold', color='#7f8c8d')

# ===========================================
# (b) Average Accuracy - Bar Chart
# ===========================================
colors_acc = ['#3498db', '#2ecc71', '#e67e22', '#e74c3c', '#95a5a6']
bars2 = ax2.bar(frameworks, accuracy, color=colors_acc, edgecolor='black', linewidth=1.2)
ax2.set_ylabel('Average Detection Accuracy (%)', fontsize=12, fontweight='bold')
ax2.set_xlabel('Framework Type', fontsize=12, fontweight='bold')
ax2.set_title('(b) Average Accuracy by Framework Type', fontsize=13, fontweight='bold')
ax2.set_ylim(0, 110)
ax2.grid(axis='y', alpha=0.3, linestyle='--')

# Add value labels on bars
for bar, acc in zip(bars2, accuracy):
    if acc > 0:
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5,
                 f'{acc}%', ha='center', va='bottom', fontsize=11, fontweight='bold')
    else:
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5,
                 f'{acc}%', ha='center', va='bottom', fontsize=11, fontweight='bold', color='#7f8c8d')

# Add horizontal line for overall weighted average (91.82%)
overall_avg = 91.82
ax2.axhline(y=overall_avg, color='#9b59b6', linestyle='--', linewidth=1.5, 
            label=f'Overall Weighted Avg: {overall_avg}%')
ax2.legend(loc='upper right', fontsize=9)

# Adjust x-axis labels
for ax in [ax1, ax2]:
    ax.tick_params(axis='x', labelsize=9)

# Add total note
fig.text(0.5, 0.02, f'Total studies reviewed: 31 | Weighted average accuracy: 91.82%', 
         ha='center', fontsize=10, style='italic', 
         bbox=dict(boxstyle='round', facecolor='#f0f0f0', alpha=0.8))

plt.tight_layout()
plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
plt.close()

print(f"✓ Graph saved to: {save_path}")
print("\n" + "="*60)
print("FRAMEWORK ANALYSIS SUMMARY")
print("="*60)
print(f"{'Framework':<20} {'n':<6} {'%':<8} {'Avg Accuracy':<15}")
print("-"*60)
for f, n, pct, acc in zip(frameworks, studies, percentages, accuracy):
    print(f"{f:<20} {n:<6} {pct:<8.1f} {acc:<15.2f}")
print("-"*60)
print(f"{'Total':<20} {31:<6} {'100.0':<8} {'91.82 (weighted)':<15}")
print("="*60)