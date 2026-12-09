"""Visualization tasks for Project 2 (Iris classifier visualization).

This module contains only plotting logic. Model fitting, data splitting and
the probe grids are all prepared by ``main.py`` and passed in as arguments.

Colour convention (consistent with the lecture slides):
    setosa=#1D67C8 (blue), versicolor=#C26010 (orange), virginica=#007B58 (green)
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.collections import LineCollection

PALETTE = ["#1D67C8", "#C26010", "#007B58"]
CLASS_CMAP = ListedColormap(PALETTE)
CLASS_NORM = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], CLASS_CMAP.N)
INK = "#222222"
LEVELS = np.linspace(0.0, 1.0, 21)
PROB_CMAP = "viridis"


def _style_2d(ax, xlabel, ylabel, title):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xlim(0.6, 7.3)
    ax.set_ylim(-0.1, 2.8)


# ---------------------------------------------------------------------------
# Task 1 / TODO A -- 2D decision regions behind the measured flowers
# ---------------------------------------------------------------------------
def plot_regions(ax, xx, yy, region, X, y):
    """Draw predicted class regions (contourf) and overlay the observed flowers."""
    ax.contourf(xx, yy, region, levels=[-0.5, 0.5, 1.5, 2.5],
                cmap=CLASS_CMAP, norm=CLASS_NORM, alpha=0.30)

    segments = []
    for r in range(region.shape[0] - 1):
        for c in range(region.shape[1] - 1):
            if region[r, c] != region[r, c + 1]:
                xmid = (xx[r, c] + xx[r, c + 1]) / 2
                segments.append([[xmid, yy[r, c]], [xmid, yy[r + 1, c]]])
            if region[r, c] != region[r + 1, c]:
                ymid = (yy[r, c] + yy[r + 1, c]) / 2
                segments.append([[xx[r, c], ymid], [xx[r, c + 1], ymid]])
    ax.add_collection(LineCollection(segments, colors=INK, linewidths=0.6, alpha=0.5))

    ax.scatter(X[:, 0], X[:, 1], c=y, cmap=CLASS_CMAP, norm=CLASS_NORM,
               edgecolors=INK, linewidths=0.5, s=26, zorder=3)
    _style_2d(ax, "Petal length $x_3$ (cm)", "Petal width $x_4$ (cm)",
              "Predicted regions (observed flowers overlaid)")


# ---------------------------------------------------------------------------
# Task 1 / TODO B -- one probability panel per species
# ---------------------------------------------------------------------------
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    """Draw one probability map per class, all on a common 0--1 colour scale."""
    for k, ax in enumerate(axes):
        layer = probabilities[..., k]
        im = ax.contourf(xx, yy, layer, levels=LEVELS, cmap=PROB_CMAP, vmin=0, vmax=1)
        _style_2d(ax, "Petal length $x_3$ (cm)",
                  "Petal width $x_4$ (cm)" if k == 0 else "", "")
        ax.set_title(f"P({class_names[k]})")
        cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label("probability")
        cb.set_ticks([0, 0.5, 1.0])


# ---------------------------------------------------------------------------
# Task 2 / TODO C -- 3D binary decision plane where P(virginica) = 0.5
# ---------------------------------------------------------------------------
def plot_boundary_3d(ax, model, X, y):
    """Show the observed flowers and the linear 0.5 decision plane in 3D."""
    ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=y, cmap=CLASS_CMAP,
               norm=BoundaryNorm([0.5, 1.5, 2.5], CLASS_CMAP.N),
               edgecolors=INK, linewidths=0.4, s=32, depthshade=False)

    w2, w3, w4 = model.coef_[0]
    b = model.intercept_[0]
    x2_grid = np.linspace(X[:, 0].min() - 0.2, X[:, 0].max() + 0.2, 30)
    x3_grid = np.linspace(X[:, 1].min() - 0.2, X[:, 1].max() + 0.2, 30)
    g2, g3 = np.meshgrid(x2_grid, x3_grid)
    g4 = -(w2 * g2 + w3 * g3 + b) / w4
    ax.plot_surface(g2, g3, g4, color="#9aa0a6", alpha=0.35, linewidth=0)

    ax.set_xlabel("$x_2$ sepal width (cm)")
    ax.set_ylabel("$x_3$ petal length (cm)")
    ax.set_zlabel("$x_4$ petal width (cm)")
    ax.set_title("3D binary decision plane  $P(virginica)=0.5$")


# ---------------------------------------------------------------------------
# Task 3 / TODO D -- 3D probability probes
# ---------------------------------------------------------------------------
def plot_probability_3d(ax, model, X, y):
    """Colour a 3D probe grid by q = P(virginica) on a fixed 0--1 scale."""
    n2, n3, n4 = 11, 15, 11
    g2 = np.linspace(X[:, 0].min() - 0.1, X[:, 0].max() + 0.1, n2)
    g3 = np.linspace(X[:, 1].min() - 0.1, X[:, 1].max() + 0.1, n3)
    g4 = np.linspace(X[:, 2].min() - 0.1, X[:, 2].max() + 0.1, n4)
    P2, P3, P4 = np.meshgrid(g2, g3, g4, indexing="ij")
    probes = np.c_[P2.ravel(), P3.ravel(), P4.ravel()]
    p = model.predict_proba(probes)
    q = p[:, list(model.classes_).index(2)]   # classes_=[1,2] -> virginica col 1

    sc = ax.scatter(P2.ravel(), P3.ravel(), P4.ravel(), c=q,
                    cmap=PROB_CMAP, vmin=0, vmax=1, s=14, alpha=0.6, depthshade=False)
    ax.scatter(X[:, 0], X[:, 1], X[:, 2], facecolors="none",
               edgecolors=INK, linewidths=0.8, s=40, depthshade=False)

    ax.set_xlabel("$x_2$ sepal width (cm)")
    ax.set_ylabel("$x_3$ petal length (cm)")
    ax.set_zlabel("$x_4$ petal width (cm)")
    ax.set_title("3D probes coloured by  $P(virginica)$")

    cb = plt.colorbar(sc, ax=ax, shrink=0.6, pad=0.1)
    cb.set_label("$P(virginica)$")
    cb.set_ticks([0, 0.5, 1.0])
