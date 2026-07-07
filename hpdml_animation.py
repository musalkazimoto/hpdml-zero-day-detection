import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation
import numpy as np

# Create figure
fig, ax = plt.subplots(figsize=(14, 9))
ax.set_xlim(0, 14)
ax.set_ylim(0, 9)
ax.axis('off')
ax.set_title("HPDML Model Working Process", fontsize=18, fontweight='bold', pad=20)

# Define components with positions
components = {
    'data': {'pos': (1.5, 7.5), 'color': '#4FC3F7', 'label': '📊 Network Traffic Data\n(CICIDS2017)'},
    'preprocessing': {'pos': (1.5, 5.5), 'color': '#81C784', 'label': '⚙️ Preprocessing\nCleaning → Feature Eng → SMOTE'},
    'lstm': {'pos': (5.0, 7.0), 'color': '#42A5F5', 'label': '🔵 LSTM\n(Temporal Analysis)\n64 → 32 units'},
    'gnn': {'pos': (5.0, 4.5), 'color': '#66BB6A', 'label': '🟢 GNN\n(Structural Analysis)\n32 → 16 units'},
    'fusion': {'pos': (8.5, 5.8), 'color': '#FFA726', 'label': '🔀 Feature Fusion\n(32-d Vector)'},
    'qlearning': {'pos': (8.5, 3.5), 'color': '#FF7043', 'label': '🧠 Q-Learning\nε-greedy, γ=0.99'},
    'output': {'pos': (11.5, 5.8), 'color': '#AB47BC', 'label': '✅ OUTPUT\nNormal / Known Attack / Zero-Day'}
}

# Define box size
box_w = 2.8
box_h = 1.4

# Draw boxes function
def draw_box(pos, color, label, alpha=1.0):
    rect = patches.FancyBboxPatch(
        (pos[0] - box_w/2, pos[1] - box_h/2), box_w, box_h,
        boxstyle="round,pad=0.1",
        facecolor=color, edgecolor='#333', linewidth=2.5,
        alpha=alpha
    )
    ax.add_patch(rect)
    # Split label by newline and display
    lines = label.split('\n')
    y_offset = pos[1] + (len(lines) - 1) * 0.12
    for line in lines:
        ax.text(pos[0], y_offset, line, ha='center', va='center',
                fontsize=9, fontweight='bold', color='#333')
        y_offset -= 0.2

# Draw arrows
def draw_arrow(start_pos, end_pos, alpha=1.0):
    ax.annotate('', xy=(end_pos[0] - box_w/2, end_pos[1]), 
                xytext=(start_pos[0] + box_w/2, start_pos[1]),
                arrowprops=dict(arrowstyle='->', color='#555', lw=2.5, alpha=alpha))

# Animation order
flow_order = ['data', 'preprocessing', 'lstm', 'gnn', 'fusion', 'qlearning', 'output']

# Arrow connections
arrows = [
    ('data', 'preprocessing'),
    ('preprocessing', 'lstm'),
    ('preprocessing', 'gnn'),
    ('lstm', 'fusion'),
    ('gnn', 'fusion'),
    ('fusion', 'qlearning'),
    ('qlearning', 'output'),
]

def init():
    for comp in components.values():
        draw_box(comp['pos'], comp['color'], comp['label'], 0.2)
    for start, end in arrows:
        draw_arrow(components[start]['pos'], components[end]['pos'], 0.2)

def update(frame):
    ax.clear()
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 9)
    ax.axis('off')
    ax.set_title("HPDML Model Working Process", fontsize=18, fontweight='bold', pad=20)
    
    # Calculate active index (cycling)
    active_idx = frame % len(flow_order)
    
    # Draw all boxes and arrows with varying alpha
    for i, name in enumerate(flow_order):
        alpha = 1.0 if i <= active_idx else 0.2
        draw_box(components[name]['pos'], components[name]['color'], 
                components[name]['label'], alpha)
    
    # Draw arrows
    for i, (start, end) in enumerate(arrows):
        alpha = 1.0 if i < active_idx else 0.2
        draw_arrow(components[start]['pos'], components[end]['pos'], alpha)
    
    # Show status text
    status_texts = [
        "📥 Data Input",
        "🔧 Preprocessing",
        "🔄 LSTM Processing",
        "🔄 GNN Processing",
        "🔗 Feature Fusion",
        "🧠 Q-Learning Decision",
        "✅ Output Generated"
    ]
    
    if active_idx < len(status_texts):
        ax.text(12.5, 8.2, f"Step {active_idx+1}: {status_texts[active_idx]}", 
                ha='center', va='center', fontsize=12, fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='#FFF9C4', edgecolor='#333', pad=5))
    
    # Green checkmark when complete
    if active_idx == len(flow_order) - 1:
        ax.text(7, 8.2, "✅ MODEL COMPLETE!", ha='center', va='center',
                fontsize=16, fontweight='bold', color='green')
    
    return []

# Create animation (50 frames, 1 second per frame)
anim = FuncAnimation(fig, update, frames=len(flow_order)*3,
                    interval=1000, init_func=init, repeat=True)

# Save as GIF
print("🎬 Generating animation...")
anim.save('hpdml_animation.gif', writer='pillow', fps=1, dpi=100)
print("✅ Animation saved as 'hpdml_animation.gif'")

# Also save as HTML for interactive viewing
with open('hpdml_animation.html', 'w') as f:
    f.write(anim.to_jshtml())
print("✅ Interactive HTML saved as 'hpdml_animation.html'")

plt.show()