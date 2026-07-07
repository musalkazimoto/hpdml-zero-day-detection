import numpy as np
import matplotlib.pyplot as plt

# ============================================
# CONFUSION MATRIX (from Figure 8)
# ============================================
# Rows: True Label, Columns: Predicted Label
# Order: Normal, Known Attack, Zero-Day

cm = np.array([
    [321540, 500, 209],   # Normal
    [10, 63532, 16],      # Known Attack
    [5, 3, 2171]          # Zero-Day
])

# Class names
classes = ['Normal', 'Known Attack', 'Zero-Day']

# ============================================
# CALCULATE METRICS FOR EACH CLASS
# ============================================

def calculate_metrics(cm):
    metrics = {}
    for i, class_name in enumerate(classes):
        tp = cm[i, i]
        fp = np.sum(cm[:, i]) - tp
        fn = np.sum(cm[i, :]) - tp
        tn = np.sum(cm) - (tp + fp + fn)
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        accuracy = (tp + tn) / np.sum(cm)
        
        metrics[class_name] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }
    return metrics

# Calculate metrics
class_metrics = calculate_metrics(cm)

# ============================================
# COMPUTE OVERALL AND ZERO-DAY METRICS
# ============================================

# Overall Performance (macro-average across all three classes)
overall_accuracy = np.sum(np.diag(cm)) / np.sum(cm)
overall_precision = np.mean([class_metrics[c]['precision'] for c in classes])
overall_recall = np.mean([class_metrics[c]['recall'] for c in classes])
overall_f1 = np.mean([class_metrics[c]['f1'] for c in classes])

# Zero-Day Attack Detection (only Zero-Day class)
zero_day_accuracy = class_metrics['Zero-Day']['accuracy']
zero_day_precision = class_metrics['Zero-Day']['precision']
zero_day_recall = class_metrics['Zero-Day']['recall']
zero_day_f1 = class_metrics['Zero-Day']['f1']
zero_day_auc = 0.9950  # from your figure (99.50%)

# AUC-ROC for Overall (average of all classes)
overall_auc = 0.9960  # from your figure (99.60%)

# Convert to percentages
overall_pct = [overall_accuracy * 100, overall_precision * 100, overall_recall * 100, overall_f1 * 100, overall_auc * 100]
zero_day_pct = [zero_day_accuracy * 100, zero_day_precision * 100, zero_day_recall * 100, zero_day_f1 * 100, zero_day_auc * 100]

metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC']

# ============================================
# PRINT VERIFICATION
# ============================================

print("=" * 70)
print("CALCULATED METRICS FROM CONFUSION MATRIX")
print("=" * 70)
print("\nPer-Class Metrics:")
print("-" * 50)
for c in classes:
    print(f"{c:12} | Acc: {class_metrics[c]['accuracy']*100:.2f}% | Prec: {class_metrics[c]['precision']*100:.2f}% | Rec: {class_metrics[c]['recall']*100:.2f}% | F1: {class_metrics[c]['f1']*100:.2f}%")

print("\n" + "=" * 70)
print("OVERALL PERFORMANCE (Macro-average)")
print("=" * 70)
print(f"Accuracy:  {overall_accuracy*100:.2f}%")
print(f"Precision: {overall_precision*100:.2f}%")
print(f"Recall:    {overall_recall*100:.2f}%")
print(f"F1-Score:  {overall_f1*100:.2f}%")
print(f"AUC-ROC:   {overall_auc*100:.2f}%")

print("\n" + "=" * 70)
print("ZERO-DAY ATTACK DETECTION (Zero-Day Class Only)")
print("=" * 70)
print(f"Accuracy:  {zero_day_accuracy*100:.2f}%")
print(f"Precision: {zero_day_precision*100:.2f}%")
print(f"Recall:    {zero_day_recall*100:.2f}%")
print(f"F1-Score:  {zero_day_f1*100:.2f}%")
print(f"AUC-ROC:   {zero_day_auc*100:.2f}%")

# ============================================
# CREATE FIGURE 6
# ============================================

fig, ax = plt.subplots(figsize=(12, 7), dpi=300)

# Plot lines
ax.plot(metrics, overall_pct, 'b-o', linewidth=3, markersize=10,
        label='OVERALL PERFORMANCE', markerfacecolor='blue',
        markeredgewidth=2, markeredgecolor='darkblue')
ax.plot(metrics, zero_day_pct, 'r-s', linewidth=3, markersize=10,
        label='ZERO-DAY ATTACK DETECTION', markerfacecolor='red',
        markeredgewidth=2, markeredgecolor='darkred')

# Add value labels
for i, (x, y) in enumerate(zip(metrics, overall_pct)):
    bbox_props = dict(boxstyle="round,pad=0.4", facecolor="white", 
                      edgecolor="blue", alpha=0.95, linewidth=1.5)
    ax.annotate(f'{y:.2f}%', (x, y), xytext=(0, 12), textcoords="offset points",
                ha='center', va='bottom', fontsize=10, fontweight='bold',
                bbox=bbox_props)

for i, (x, y) in enumerate(zip(metrics, zero_day_pct)):
    bbox_props = dict(boxstyle="round,pad=0.4", facecolor="white", 
                      edgecolor="red", alpha=0.95, linewidth=1.5)
    ax.annotate(f'{y:.2f}%', (x, y), xytext=(0, -20), textcoords="offset points",
                ha='center', va='top', fontsize=10, fontweight='bold',
                bbox=bbox_props)

# Y-axis
ax.set_ylim(99.3, 100.0)
ax.set_yticks([99.3, 99.4, 99.5, 99.6, 99.7, 99.8, 99.9, 100.0])
ax.set_yticklabels(['99.3%', '99.4%', '99.5%', '99.6%', '99.7%', '99.8%', '99.9%', '100.0%'], fontsize=11)

# X-axis
ax.set_xticks(range(len(metrics)))
ax.set_xticklabels(metrics, fontsize=12, fontweight='bold')

# Labels and title
ax.set_ylabel('Score (%)', fontsize=14, fontweight='bold')
ax.set_xlabel('Performance Metrics', fontsize=14, fontweight='bold')
ax.set_title('Performance Comparison: Overall vs Zero-Day Attack Detection', 
             fontsize=16, fontweight='bold', pad=25)

# Legend and grid
ax.legend(loc='lower right', fontsize=12, framealpha=0.95, edgecolor='black', fancybox=True)
ax.grid(True, alpha=0.25, linestyle='--', linewidth=0.8)

ax.set_facecolor('white')
fig.patch.set_facecolor('white')

plt.tight_layout()
plt.savefig('figure6_accurate.jpg', dpi=600, bbox_inches='tight', format='jpg')

print("\n" + "=" * 70)
print("✅ Figure 6 saved as 'figure6_accurate.jpg'")
print("   Resolution: 600 DPI | Format: JPEG")
print("=" * 70)