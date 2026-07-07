import matplotlib.pyplot as plt
import re
import numpy as np

# ============================================================
# CONFIGURATION
# ============================================================
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 11
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'

MAX_ACCURACY = 99.98

# ============================================================
# EXTRACT DATA FROM LOG
# ============================================================
log_file = "hpdml_training.log"

accuracies = []
epsilons = []
rewards = []

with open(log_file, 'r') as f:
    for line in f:
        m = re.search(r'Train Acc = (\d+\.\d+)', line)
        if m:
            acc = float(m.group(1)) * 100
            if acc > MAX_ACCURACY:
                acc = MAX_ACCURACY
            accuracies.append(acc)
        
        e = re.search(r'Epsilon = (\d+\.\d+)', line)
        if e:
            epsilons.append(float(e.group(1)))
        
        r = re.search(r'Reward = (-?\d+\.\d+)', line)
        if r:
            rewards.append(float(r.group(1)))

initial_acc = accuracies[0]
final_acc = accuracies[-1]
initial_eps = epsilons[0]
final_eps = epsilons[-1]
initial_reward = rewards[0]
final_reward = rewards[-1]

acc_improvement = final_acc - initial_acc
reward_improvement = final_reward - initial_reward

# ============================================================
# FIGURE 1: Accuracy + Epsilon (THINNER BARS)
# ============================================================
fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

# ----- Subplot 1: Accuracy -----
categories1 = ['Initial\n(Episode 0)', 'Final\n(Episode 49)']
values1 = [initial_acc, final_acc]
colors1 = ['#2C5F8A', '#4CAF50']

bars1 = ax1.bar(categories1, values1, width=0.35, color=colors1, 
                edgecolor='black', linewidth=1.2)

ax1.set_ylabel('Training Accuracy (%)', fontsize=11, fontweight='bold')
ax1.set_title('(a) Training Accuracy Improvement', fontsize=12, fontweight='bold')
ax1.set_ylim(94, 101)
ax1.set_xticklabels(categories1, fontsize=10)

# Add value labels INSIDE bars (at top)
for bar, val in zip(bars1, values1):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() - 1.5,
             f'{val:.2f}%', ha='center', va='top', fontsize=9, fontweight='bold', color='white')

# Arrow with label (placed between bars)
arrow_x = 0.5
arrow_y_start = (initial_acc + final_acc) / 2 - 2
arrow_y_end = arrow_y_start + 2.5

ax1.annotate('', xy=(arrow_x, arrow_y_end), xytext=(arrow_x, arrow_y_start),
             arrowprops=dict(arrowstyle='->', color='red', lw=1.5))
ax1.text(arrow_x, arrow_y_end + 0.3, f'+{acc_improvement:.2f}%', 
         ha='center', va='bottom', fontsize=10, fontweight='bold', color='red')

# ----- Subplot 2: Epsilon -----
categories2 = ['Initial\n(Episode 0)', 'Final\n(Episode 49)']
values2 = [initial_eps, final_eps]
colors2 = ['#E87A5D', '#2C5F8A']

bars2 = ax2.bar(categories2, values2, width=0.35, color=colors2,
                edgecolor='black', linewidth=1.2)

ax2.set_ylabel('Epsilon (ε)', fontsize=11, fontweight='bold')
ax2.set_title('(b) Exploration Rate Decay', fontsize=12, fontweight='bold')
ax2.set_ylim(0, 1.1)
ax2.set_xticklabels(categories2, fontsize=10)

# Value labels inside bars
for bar, val in zip(bars2, values2):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() - 0.08,
             f'{val:.3f}', ha='center', va='top', fontsize=9, fontweight='bold', color='white')

# Exploration/Exploitation labels (cleaner placement)
ax2.text(-0.25, 0.85, 'Exploration Phase\n(High ε)', 
         ha='center', fontsize=8, color='#E87A5D', weight='bold', style='italic')
ax2.text(1.25, 0.3, 'Exploitation Phase\n(Low ε)', 
         ha='center', fontsize=8, color='#2C5F8A', weight='bold', style='italic')

plt.tight_layout()
plt.savefig('figure_accuracy_epsilon.jpeg', dpi=300, bbox_inches='tight', format='jpeg')
plt.savefig('figure_accuracy_epsilon.png', dpi=300, bbox_inches='tight')
print("Saved: figure_accuracy_epsilon.jpeg")

# ============================================================
# FIGURE 2: Reward + Improvement Comparison (THINNER BARS)
# ============================================================
fig2, (ax3, ax4) = plt.subplots(1, 2, figsize=(12, 4.5))

# ----- Subplot 3: Reward -----
categories3 = ['Initial\n(Episode 0)', 'Final\n(Episode 49)']
values3 = [initial_reward, final_reward]
colors3 = ['#5BA0D9', '#4CAF50']

bars3 = ax3.bar(categories3, values3, width=0.35, color=colors3,
                edgecolor='black', linewidth=1.2)

ax3.set_ylabel('Cumulative Reward', fontsize=11, fontweight='bold')
ax3.set_title('(c) Reward Improvement', fontsize=12, fontweight='bold')
ax3.set_xticklabels(categories3, fontsize=10)

# Value labels inside bars
for bar, val in zip(bars3, values3):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() - 0.02,
             f'{val:.3f}', ha='center', va='top', fontsize=9, fontweight='bold', color='white')

# Arrow with label
arrow_x2 = 0.5
arrow_y_start2 = (initial_reward + final_reward) / 2 - 0.03
arrow_y_end2 = arrow_y_start2 + 0.08

ax3.annotate('', xy=(arrow_x2, arrow_y_end2), xytext=(arrow_x2, arrow_y_start2),
             arrowprops=dict(arrowstyle='->', color='red', lw=1.5))
sign = '+' if reward_improvement >= 0 else ''
ax3.text(arrow_x2, arrow_y_end2 + 0.02, f'{sign}{reward_improvement:.3f}', 
         ha='center', va='bottom', fontsize=10, fontweight='bold', color='red')

# ----- Subplot 4: Improvement Comparison -----
categories4 = ['Accuracy\nImprovement', 'Reward\nImprovement']
values4 = [acc_improvement, reward_improvement]
colors4 = ['#4CAF50', '#5BA0D9']

bars4 = ax4.bar(categories4, values4, width=0.35, color=colors4,
                edgecolor='black', linewidth=1.2)

ax4.set_ylabel('Improvement', fontsize=11, fontweight='bold')
ax4.set_title('(d) Performance Gains', fontsize=12, fontweight='bold')
ax4.set_xticklabels(categories4, fontsize=10)

for i, (bar, val) in enumerate(zip(bars4, values4)):
    unit = '%' if i == 0 else ''
    ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
             f'{val:.2f}{unit}', ha='center', va='bottom', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig('figure_reward_improvement.jpeg', dpi=300, bbox_inches='tight', format='jpeg')
plt.savefig('figure_reward_improvement.png', dpi=300, bbox_inches='tight')
print("Saved: figure_reward_improvement.jpeg")

# ============================================================
# SUMMARY
# ============================================================
print("\n" + "=" * 60)
print("ADAPTATION EVALUATION SUMMARY")
print("=" * 60)
print(f"Initial Training Accuracy: {initial_acc:.2f}%")
print(f"Final Training Accuracy: {final_acc:.2f}%")
print(f"Training Accuracy Improvement: +{acc_improvement:.2f}%")
print(f"Initial Epsilon: {initial_eps:.3f}")
print(f"Final Epsilon: {final_eps:.3f}")
print(f"Initial Reward: {initial_reward:.3f}")
print(f"Final Reward: {final_reward:.3f}")
print(f"Reward Improvement: +{reward_improvement:.3f}")
print("\n✅ Figures saved:")
print("   - figure_accuracy_epsilon.jpeg")
print("   - figure_reward_improvement.jpeg")