# Project 2 — Classifier Visualization (Iris)

深圳大学《Python 程序设计》项目二：用 **Matplotlib** 可视化分类器在 Iris 数据集上的决策行为。
实验报告见仓库 `report/` 目录（`main.tex` 用 XeLaTeX 编译，`main.pdf` 为已编译版本）。

## 1. 项目做了什么

给定 sklearn 内置 Iris 数据集（150 朵花、3 个物种、4 个特征），本项目把已拟合分类器的
预测行为画出来，让"模型如何做决定"变得可见。四个任务：

| 任务 | 内容 | 关键函数 | 输出图 |
|---|---|---|---|
| Task 1 | 2D 花瓣长/宽三分类决策区域，对比逻辑回归与随机森林 | `plot_regions`, `plot_probabilities` | `logistic_regions.png`, `logistic_probabilities.png`, `forest_regions.png`, `forest_probabilities.png` |
| Task 2 | 3D 二分类在 `P(virginica)=0.5` 处的决策平面 | `plot_boundary_3d` | `boundary_3d.png` |
| Task 3 | 3D 探针网格按 `P(virginica)` 上色 | `plot_probability_3d` | `probability_3d.png` |
| Task 4 | **状态重放**：用保存的 (W,b) 逐 epoch 回放决策区域演变 + 准确率曲线 | `replay.py` / `draw_frame` | `replay_snapshots.png`, `learning_curves.png`, `replay.gif` |

Task 1–3 共 6 张核心图；Task 4 为自选扩展（状态重放方案）。`make_features.py` 额外生成
特征箱线图，支撑"为何选 $x_3,x_4$"的分析。

## 2. 目录结构

```
SZU_Python_Subject2/
├── main.py, tasks.py, replay.py, make_features.py
├── requirements.txt
├── data/            # learning_history.csv, learning_states.npz
├── task-sources/    # 课程讲义 Task-1..4.pdf
├── outputs/         # 运行后生成的全部 PNG / GIF
└── report/          # main.tex + figs/ + main.pdf（实验报告）
```

## 3. 依赖与环境

Python ≥ 3.10；`numpy>=1.26,<3`、`matplotlib>=3.6,<4`、`scikit-learn>=1.3,<2`、
`Pillow>=10,<13`（仅 GIF 需要）。Iris 数据集由 scikit-learn 内置提供，无需额外下载。

```bash
python -m pip install -r requirements.txt
```

## 4. 如何运行

```bash
python main.py --completed   # 生成 Task1–3 的 6 张核心图（严格模式）
python replay.py             # 生成 Task4 状态重放图与 GIF
python make_features.py      # 生成特征对比箱线图
```

输出写入 `outputs/`。

**重要口径**（易错点）：
- Task1 的 2D 模型使用**标准化后**的花瓣特征；网格 $x_3\in[0.6,7.3]$、$x_4\in[-0.1,2.8]$。
- Task2/3 的二分类模型 `model3` 使用**原始 cm** 特征，画平面时直接用 `coef_`/`intercept_`。
- 概率列按 `model.classes_` 对齐：三分类 virginica 是第 2 列，二分类 `classes_=[1,2]` 时是第 1 列。
- `replay.py` 复用与 `main.py` 相同的切分（`random_state=42`, 分层）与 scaler；
  `state 300` 验证准确率 **91.11%（41/45）**，与 Task1 逻辑回归一致。

## 5. 评分对应

代码 30（功能完成度 / 逻辑与算法 / 规范与鲁棒性）+ 报告 70（任务与方法 / 可复现性 /
结果与证据 / 分析与反思）。本仓库保留真实代码与提交记录，报告逐条对应评判标准。
