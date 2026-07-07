import matplotlib.pyplot as plt

# Save path
save_path = r"G:\HPDML\zero-day-research\benchmark_vs_realworld_studies.jpg"

# Data
benchmark_studies = 29
realworld_studies = 2
total = benchmark_studies + realworld_studies

benchmark_pct = (benchmark_studies / total) * 100
realworld_pct = (realworld_studies / total) * 100

# Average accuracy for each group (from your table)
benchmark_avg_acc = 98.85  # Average of 29 benchmark studies
realworld_avg_acc = 87.00  # Average of the 2 real-world studies

# Pie chart labels with clear text
labels = [
    f'Benchmark Dataset Studies\n{benchmark_studies} studies\nAvg Accuracy: {benchmark_avg_acc:.2f}%', 
    f'Real-World Traffic Studies\n{realworld_studies} studies\nAvg Accuracy: {realworld_avg_acc:.2f}%'
]

sizes = [benchmark_studies, realworld_studies]
colors = ['#3498db', '#2ecc71']
explode = (0.02, 0.08)

# Create figure with larger size for better readability
fig, ax = plt.subplots(figsize=(10, 8), dpi=300)

# Create pie chart
wedges, texts, autotexts = ax.pie(
    sizes,
    labels=labels,
    colors=colors,
    explode=explode,
    autopct=lambda pct: f'{pct:.1f}%\n({int(round(pct/100*total))} studies)',
    startangle=90,
    textprops={'fontsize': 12, 'fontweight': 'bold'},
    pctdistance=0.75,
    labeldistance=1.25
)

# Customize percentage text inside pie
for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontsize(13)
    autotext.set_fontweight('bold')

# Customize label text for better readability
for text in texts:
    text.set_fontsize(12)
    text.set_fontweight('bold')
    text.set_linespacing(1.3)

# Equal aspect ratio
ax.axis('equal')

# Adjust layout to prevent text cutoff
plt.tight_layout()

# Save
plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
plt.close()

print(f"✓ Pie chart saved to: {save_path}")
print(f"\nSummary:")
print(f"  Benchmark studies: {benchmark_studies} ({benchmark_pct:.2f}%)")
print(f"  ├─ Average accuracy: {benchmark_avg_acc:.2f}%")
print(f"  Real-world studies: {realworld_studies} ({realworld_pct:.2f}%)")
print(f"  ├─ Average accuracy: {realworld_avg_acc:.2f}%")
print(f"  └─ Total: {total} studies")