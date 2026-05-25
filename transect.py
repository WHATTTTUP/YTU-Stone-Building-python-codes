import matplotlib.pyplot as plt
import numpy as np

# Academic style and font settings
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({'font.size': 13, 'font.family': 'sans-serif'})

# X-axis: Transect names (percentages are added as subtitles; we use names to keep the plot clean)
transects = ['Transect 4\n(36%)', 'Transect 5\n(45%)', 'Transect 6\n(55%)', 'Transect 7\n(64%)', 'Transect 8\n(73%)']

# Y-axis: 'Mean' (Average Deformation) values obtained from statistics
means = [3.72, 3.78, 3.72, 3.78, 2.88]

fig, ax = plt.subplots(figsize=(10, 6))

# 1. Plotting the Line and Markers
ax.plot(transects, means, marker='o', markersize=12, markerfacecolor='#d4af37', 
        markeredgewidth=2.5, markeredgecolor='#003057', 
        linestyle='-', linewidth=3, color='#003057', zorder=3)

# 2. Filling the Area Under the Line (Fill Between)
ax.fill_between(transects, means, 0, color='#003057', alpha=0.15, zorder=2)

# Fixing the Y-axis range between 0 and 5 cm
ax.set_ylim(0, 5)

# Axis and Title Labels
ax.set_title("Average Deformation Trend Across Transects", fontsize=16, fontweight='bold', pad=20)
ax.set_xlabel("Vertical Transect Lines (Wall Width Percentage)", fontsize=14, fontweight='bold', labelpad=15)
ax.set_ylabel("Average Deformation (cm)", fontsize=14, fontweight='bold', labelpad=15)

# Annotating values right above the data points
for i, txt in enumerate(means):
    ax.annotate(f'{txt} cm', (transects[i], means[i]), 
                textcoords="offset points", xytext=(0, 15), ha='center', 
                fontweight='bold', fontsize=12, color='#003057')

# Keeping only the horizontal grid lines
ax.yaxis.grid(True, linestyle='--', alpha=0.7, zorder=1)
ax.xaxis.grid(False)

# Removing top and right borders (spines)
ax.spines['right'].set_visible(False)
ax.spines['top'].set_visible(False)
ax.spines['left'].set_linewidth(1.2)
ax.spines['bottom'].set_linewidth(1.2)

# Saving and showing the plot
plt.tight_layout()
plt.savefig('transect_trend_shaded_plot.png', dpi=300, bbox_inches='tight')
plt.show()