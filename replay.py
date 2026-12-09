"""Task 4 extension -- replay of saved classifier states (W, b).

Reuses the same split / scaler as main.py so the replay is directly comparable
with the Task 1 logistic-regression model. Produces:
    outputs/replay_snapshots.png  -- decision regions at four key epochs
    outputs/learning_curves.png   -- train / validation accuracy vs epoch
    outputs/replay.gif            -- animated replay (PillowWriter)
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tasks import PALETTE, INK

OUT = Path("outputs")
DATA = Path("data")
OUT.mkdir(exist_ok=True, parents=True)
CMAP = ListedColormap(PALETTE)
NORM = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], CMAP.N)


def prepare():
    iris = load_iris()
    X, y = iris.data[:, 2:4], iris.target
    train, val = train_test_split(np.arange(len(y)), test_size=0.3,
                                  stratify=y, random_state=42)
    scaler = StandardScaler().fit(X[train])
    xx, yy = np.meshgrid(np.linspace(0.6, 7.3, 160), np.linspace(-0.1, 2.8, 120))
    grid = np.c_[xx.ravel(), yy.ravel()]
    return iris, X, y, train, val, scaler, xx, yy, grid


def predict(probe_scaled, W, b):
    return (probe_scaled @ W + b).argmax(axis=1)


def draw_frame(ax, state, grid_scaled, shape, X, y, xx, yy, title):
    W, b = state
    region = predict(grid_scaled, W, b).reshape(shape)
    ax.contourf(xx, yy, region, levels=[-0.5, 0.5, 1.5, 2.5],
                cmap=CMAP, norm=NORM, alpha=0.30)
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap=CMAP, norm=NORM,
               edgecolors=INK, linewidths=0.4, s=18, zorder=3)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Petal length $x_3$ (cm)", fontsize=9)
    ax.set_ylabel("Petal width $x_4$ (cm)", fontsize=9)
    ax.set_xlim(0.6, 7.3)
    ax.set_ylim(-0.1, 2.8)


def main():
    iris, X, y, train, val, scaler, xx, yy, grid = prepare()
    states = np.load(DATA / "learning_states.npz")
    weights, biases = states["weights"], states["biases"]
    grid_scaled = scaler.transform(grid)
    Xs = scaler.transform(X)

    acc_train, acc_val = [], []
    for e in range(len(weights)):
        pred = predict(Xs, weights[e], biases[e])
        acc_train.append((pred[train] == y[train]).mean())
        acc_val.append((pred[val] == y[val]).mean())
    acc_train, acc_val = np.array(acc_train), np.array(acc_val)
    final_pred = predict(Xs, weights[-1], biases[-1])
    print(f"state 0   : train={acc_train[0]:.4f}  val={acc_val[0]:.4f}")
    print(f"state 15  : train={acc_train[15]:.4f}  val={acc_val[15]:.4f}")
    print(f"state 300 : train={acc_train[300]:.4f}  val={acc_val[300]:.4f}"
          f"  ({int((final_pred[val] == y[val]).sum())}/45 correct at final state)")

    key_epochs = [0, 15, 60, 300]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    for ax, e in zip(axes.ravel(), key_epochs):
        draw_frame(ax, (weights[e], biases[e]), grid_scaled, xx.shape,
                   X, y, xx, yy, f"Epoch {e}  |  val acc={acc_val[e]:.1%}")
    fig.suptitle("Replaying saved classifier states: decision regions move as (W, b) changes",
                 fontsize=13)
    fig.savefig(OUT / "replay_snapshots.png", dpi=160)
    plt.close(fig)
    print("SAVED replay_snapshots.png")

    epochs = np.arange(len(weights))
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    ax.plot(epochs, acc_train, label="Training", color=PALETTE[0], lw=2)
    ax.plot(epochs, acc_val, label="Validation", color=PALETTE[1], lw=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy across saved states (fixed train / validation rows)")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend()
    for e in key_epochs:
        ax.axvline(e, color=INK, ls=":", lw=0.8, alpha=0.6)
    fig.savefig(OUT / "learning_curves.png", dpi=160)
    plt.close(fig)
    print("SAVED learning_curves.png")

    frames = np.linspace(0, len(weights) - 1, 60).astype(int)
    try:
        from matplotlib.animation import FuncAnimation, PillowWriter
        fig, ax = plt.subplots(figsize=(6.5, 5), layout="constrained")

        def update(i):
            e = frames[i]
            ax.clear()
            draw_frame(ax, (weights[e], biases[e]), grid_scaled, xx.shape,
                       X, y, xx, yy, f"Epoch {e}  |  val acc={acc_val[e]:.1%}")

        update(0)
        anim = FuncAnimation(fig, update, frames=len(frames), interval=100)
        anim.save(OUT / "replay.gif", writer=PillowWriter(fps=10))
        plt.close(fig)
        print("SAVED replay.gif")
    except Exception as exc:
        print("GIF skipped:", exc)


if __name__ == "__main__":
    main()
