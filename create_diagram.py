import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D
import numpy as np

# Set up professional style
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams['font.size'] = 10
plt.rcParams['axes.linewidth'] = 0.5

fig, ax = plt.subplots(1, 1, figsize=(22, 18))
ax.set_xlim(-1, 23)
ax.set_ylim(-1, 17)
ax.axis('off')

# Color scheme
colors = {
    'preprocessing': '#4A90E2',
    'sequencing': '#50C878',
    'lstm': '#FF6B6B',
    'gnn': '#FFA94D',
    'fusion': '#9B59B6',
    'qlearning': '#E74C3C',
    'training': '#F39C12',
    'update': '#2ECC71',
    'reward': '#3498DB',
    'legend': '#34495E',
}

def create_box(ax, x, y, width, height, text, color, fontsize=10, alpha=0.9, text_color='white'):
    """Create a styled box with text"""
    box = FancyBboxPatch(
        (x, y), width, height,
        boxstyle="round,pad=0.15",
        facecolor=color,
        edgecolor='white',
        linewidth=2,
        alpha=alpha
    )
    ax.add_patch(box)
    
    # Split text by newline and center each line
    lines = text.split('\n')
    if len(lines) == 1:
        ax.text(x + width/2, y + height/2, text, 
                ha='center', va='center', 
                fontsize=fontsize, 
                color=text_color,
                weight='bold')
    else:
        # Multi-line text
        line_height = height / (len(lines) + 0.5)
        for i, line in enumerate(lines):
            ax.text(x + width/2, y + height - line_height * (i + 0.7), line,
                    ha='center', va='center',
                    fontsize=fontsize,
                    color=text_color,
                    weight='bold')
    return box

def create_arrow(ax, x1, y1, x2, y2, color='white', width=0.02, dashed=False):
    """Create an arrow between two points"""
    if dashed:
        arrow = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle='->',
            mutation_scale=20,
            color=color,
            linewidth=2,
            linestyle='dashed'
        )
    else:
        arrow = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle='->',
            mutation_scale=20,
            color=color,
            linewidth=2
        )
    ax.add_patch(arrow)
    return arrow

# Title with subtitle
ax.text(11, 16.5, 'HPDML Model Architecture', 
        ha='center', va='center', 
        fontsize=28, 
        weight='bold',
        color='#2C3E50')
ax.text(11, 16, 'Hybrid Predictive Dynamic Machine Learning', 
        ha='center', va='center', 
        fontsize=16, 
        color='#7F8C8D',
        style='italic')

# ============================================================
# PHASE 1: DATA PREPROCESSING
# ============================================================
ax.text(2.5, 15.2, 'PHASE 1: DATA PREPROCESSING', 
        fontsize=14, weight='bold', color='#4A90E2')

preprocessing_steps = [
    ('Cleaning', 0.5, 14),
    ('Features', 2.5, 14),
    ('Encoding', 4.5, 14),
    ('Normalisation', 6.5, 14)
]

for step, x, y in preprocessing_steps:
    create_box(ax, x, y, 1.5, 0.9, step, colors['preprocessing'], fontsize=11)

# Arrow through preprocessing
for i in range(3):
    create_arrow(ax, 2 + i*2, 14.45, 3 + i*2, 14.45)

# ============================================================
# PHASE 2: SEQUENCING & STRUCTURE
# ============================================================
ax.text(2.5, 13.2, 'PHASE 2: SEQUENCING & STRUCTURE', 
        fontsize=14, weight='bold', color='#50C878')

# Temporal box
create_box(ax, 0.5, 10.8, 4.5, 2.2, 
           'TEMPORAL SEQUENCES\n10 timesteps × 52 features', 
           colors['sequencing'], fontsize=11)

# Structural box
create_box(ax, 6.5, 10.8, 4.5, 2.2,
           'STRUCTURAL DATA\nNodes: 200, Node Features: 52',
           colors['sequencing'], fontsize=11)

# Arrow between them
create_arrow(ax, 5, 11.9, 6.5, 11.9, color='#50C878')

# Arrow from preprocessing
create_arrow(ax, 3.5, 14, 3.5, 13, color='#50C878')

# ============================================================
# PHASE 3: PARALLEL FEATURE EXTRACTION
# ============================================================
ax.text(2.5, 10, 'PHASE 3: PARALLEL FEATURE EXTRACTION', 
        fontsize=14, weight='bold', color='#FF6B6B')

# LSTM Box
lstm_text = 'LSTM MODEL\nInput: (200, 52)\nHidden Layers: 50, 50, 50\nOutput: 50-dim features'
create_box(ax, 0.5, 6.5, 4.5, 3.2, lstm_text, colors['lstm'], fontsize=10)

# GNN Box
gnn_text = 'GNN MODEL\nInput: (200, 52)\nNode Transformation\nGraph 1: 32 units\nGraph 2: 16 units\nGlobal Pooling'
create_box(ax, 6.5, 6.5, 4.5, 3.2, gnn_text, colors['gnn'], fontsize=10)

# Arrow from sequencing to models
create_arrow(ax, 2.75, 10.8, 2.75, 9.7, color='#FF6B6B')
create_arrow(ax, 8.75, 10.8, 8.75, 9.7, color='#FFA94D')

# ============================================================
# PHASE 4: FUSION PROCESSING
# ============================================================
ax.text(2.5, 5.5, 'PHASE 4: FUSION PROCESSING', 
        fontsize=14, weight='bold', color='#9B59B6')

fusion_text = 'FUSION PROCESSING\n32D Concatenation\nBatchNorm + ReLU\nDense 32 Units\nState Vector 32D'
create_box(ax, 2.5, 2.5, 5, 2.8, fusion_text, colors['fusion'], fontsize=11)

# Arrows from LSTM/GNN to Fusion
create_arrow(ax, 2.75, 6.5, 4, 5.3, color='#9B59B6')
create_arrow(ax, 8.75, 6.5, 7, 5.3, color='#9B59B6')

# ============================================================
# PHASE 5: Q-LEARNING AGENT
# ============================================================
ax.text(14, 15.2, 'PHASE 5: Q-LEARNING AGENT', 
        fontsize=14, weight='bold', color='#E74C3C')

q_text = 'Q-LEARNING AGENT\nInput: 32D State\nHidden: 64 Units\nBatchNorm + ReLU\nOutput: 3 Q-Values\nε-Greedy Policy'
create_box(ax, 12, 11.5, 5, 3.6, q_text, colors['qlearning'], fontsize=10)

# Arrow from fusion to Q-learning
create_arrow(ax, 7.5, 3.9, 12, 11.5, color='#E74C3C')

# ============================================================
# PHASE 6: ACTION & REWARD SYSTEM
# ============================================================
ax.text(14, 10.5, 'PHASE 6: ACTION & REWARD SYSTEM', 
        fontsize=14, weight='bold', color='#3498DB')

# Action boxes
actions = [
    ('Normal Traffic', '+1', 11, 8),
    ('Known Attack', '+1.5', 13.5, 8),
    ('Zero-Day Candidate', '+3', 16, 8)
]

for label, reward, x, y in actions:
    color = '#2ECC71' if 'Normal' in label else '#F39C12' if 'Known' in label else '#E74C3C'
    create_box(ax, x, y, 2.2, 2, f'{label}\nReward: {reward}', color, fontsize=10)

# Arrows from Q-learning to actions
for i, x in enumerate([12, 14.5, 17]):
    create_arrow(ax, 14.5, 11.5, x, 10, color='#3498DB')

# Environment feedback box
create_box(ax, 12.5, 5.5, 5, 0.9, 'ENVIRONMENT FEEDBACK', '#3498DB', fontsize=12)
create_arrow(ax, 14.5, 5.5, 14.5, 4.5, color='#3498DB')

# ============================================================
# PHASE 7: TRAINING MECHANISMS
# ============================================================
ax.text(14, 4.2, 'PHASE 7: TRAINING MECHANISMS', 
        fontsize=14, weight='bold', color='#F39C12')

training_text = 'TRAINING MECHANISMS\nExperience Buffer: 10,000 samples\nTarget Q-Network\nUpdate Every 100 Steps\nGradient Backpropagation\nMSE Loss + Adam Optimizer'
create_box(ax, 12, 0.5, 5, 3.4, training_text, colors['training'], fontsize=10)

# Arrow from reward to training
create_arrow(ax, 14.5, 4.5, 14.5, 3.9, color='#F39C12')

# ============================================================
# PHASE 8: MODEL UPDATE
# ============================================================
ax.text(2.5, 2, 'PHASE 8: MODEL UPDATE', 
        fontsize=14, weight='bold', color='#2ECC71')

create_box(ax, 2.5, -0.2, 5, 2, 
           'MODEL UPDATE\nSGD Optimizer\nContinuous Improvement', 
           colors['update'], fontsize=11)

# Arrow from training to update
create_arrow(ax, 12, 0.5, 7.5, 0.5, color='#2ECC71')

# Arrow from update back to preprocessing (learning loop)
create_arrow(ax, 2.5, -0.2, 1.5, 14, color='#2ECC71', dashed=True)

# Add "Learning Loop" label
ax.text(0.5, 7, 'LEARNING LOOP', 
        ha='center', va='center', 
        fontsize=11, 
        color='#2ECC71',
        weight='bold',
        rotation=90)

# ============================================================
# PERFORMANCE METRICS
# ============================================================
metrics_text = 'PERFORMANCE METRICS\n\nOverall Accuracy: 99.81%\nZero-Day Detection: 99.63%\nF1-Score: 0.9970\nFalse Positive Rate: 0.046%\nAUC-ROC: 0.996'
create_box(ax, 18.5, 6, 4, 5.5, metrics_text, '#34495E', fontsize=10)

# Add decorative 3D shadow effect
def add_3d_effect(ax, x, y, width, height):
    shadow = FancyBboxPatch(
        (x+0.08, y-0.08), width, height,
        boxstyle="round,pad=0.15",
        facecolor='black',
        alpha=0.08,
        linewidth=0
    )
    ax.add_patch(shadow)

# Apply 3D effect to major sections
major_sections = [
    (0.5, 10.8, 10.5, 2.2),
    (0.5, 6.5, 10.5, 3.2),
    (2.5, 2.5, 5, 2.8),
    (12, 11.5, 5, 3.6),
    (12, 0.5, 5, 3.4),
]

for x, y, w, h in major_sections:
    add_3d_effect(ax, x, y, w, h)

# Add phase numbers as small badges
phase_positions = [
    (0.5, 15.2), (0.5, 13.2), (0.5, 10), (0.5, 5.5),
    (11.5, 15.2), (11.5, 10.5), (11.5, 4.2), (0.5, 2)
]

for i, (x, y) in enumerate(phase_positions, 1):
    circle = plt.Circle((x-0.3, y+0.4), 0.25, color='#2C3E50', ec='white', linewidth=1.5)
    ax.add_patch(circle)
    ax.text(x-0.3, y+0.4, str(i), ha='center', va='center', color='white', weight='bold', fontsize=10)

# Add gradient background
gradient = np.linspace(0, 0.03, 100)
for i, g in enumerate(gradient):
    rect = plt.Rectangle((-1, -1 + i*0.18), 24, 0.18, 
                         color='#F8F9FA', alpha=g, zorder=-1)
    ax.add_patch(rect)

# Save with high resolution
plt.tight_layout()
plt.subplots_adjust(left=0.02, right=0.98, top=0.97, bottom=0.02)

# Save as PNG with high DPI
plt.savefig('hpdml_architecture_3d.png', dpi=300, bbox_inches='tight', 
            facecolor='white', edgecolor='none')
plt.savefig('hpdml_architecture_3d.pdf', bbox_inches='tight', 
            facecolor='white', edgecolor='none')

print("✅ High-quality diagram saved successfully!")
print("   - hpdml_architecture_3d.png")
print("   - hpdml_architecture_3d.pdf")
print("\nYou can now use this in your presentation.")