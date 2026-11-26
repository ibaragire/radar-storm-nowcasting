import json
import numpy as np
import matplotlib.pyplot as plt

methods = json.load(open("results.json"))["methods"]
leads = ["15", "30", "60"]
colors = ["#8A9BA8", "#11698E", "#E8A317"]
x = np.arange(len(leads))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
for ax, thr in zip(axes, ["1.0", "5.0"]):
    for i, (name, res) in enumerate(methods.items()):
        values = [res[t][thr]["CSI"] for t in leads]
        bars = ax.bar(x + (i - 1) * 0.27, values, 0.27, label=name, color=colors[i])
        ax.bar_label(bars, fmt="%.2f", fontsize=8)
    ax.set_title(f"CSI, rain >= {float(thr):.0f} mm/h (higher is better)")
    ax.set_xticks(x, [f"{t} min" for t in leads])
    ax.set_ylim(0, 0.7)
axes[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig("csi_chart.png", dpi=200)
print("Saved csi_chart.png")
