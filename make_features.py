"""Diagnostic figure: boxplots of all four Iris features per species.

Supports the Task 1 design decision of choosing petal length/width (x3, x4)
for the 2D view.  Output: outputs/feature_boxplots.png
"""
from pathlib import Path
import shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from tasks import PALETTE

OUT = Path("outputs")
OUT.mkdir(exist_ok=True, parents=True)
iris = load_iris()
X, y = iris.data, iris.target
names = ["$x_1$ sepal length", "$x_2$ sepal width",
         "$x_3$ petal length", "$x_4$ petal width"]
fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), layout="constrained")
for j, ax in enumerate(axes):
    bp = ax.boxplot([X[y == k, j] for k in range(3)], patch_artist=True,
                    whis=1.5, showfliers=True,
                    medianprops=dict(color="#222222", linewidth=1.2))
    for patch, color in zip(bp["boxes"], PALETTE):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax.set_xticks([1, 2, 3], iris.target_names, fontsize=8)
    ax.set_title(names[j], fontsize=10)
    ax.set_ylabel("cm" if j == 0 else "")
    ax.tick_params(axis="x", rotation=20)
fig.suptitle("Feature comparison: petal features ($x_3,x_4$) separate species more clearly",
             fontsize=12)
fig.savefig(OUT / "feature_boxplots.png", dpi=160)
plt.close(fig)
Path("report/figs").mkdir(exist_ok=True, parents=True)
shutil.copy(OUT / "feature_boxplots.png", Path("report/figs/feature_boxplots.png"))
print("SAVED feature_boxplots.png")
