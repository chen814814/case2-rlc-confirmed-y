# Case2 当前确认 Y 的独立试训

`trial_training.py` 在服务器读取 `D:\HWC\v2` 的冻结代码、已确认 outcome、原有 24 条图和原始 MAT；只向 `--output` 写文件。它不启动 MATLAB，也不改正在运行的单进程、双进程和正式 300 条验收闸门。运行时只使用一个 PyTorch CPU 线程；读取 MAT 可能暂时占用磁盘。

## 试训范围

- 输入：原有 24 条图，加上运行时已完成的正式 `confirmed` 工况；逐条执行正式 `new_sample` 的 10/5 μs 端点、独立 X 和图兼容性校验。运行开始时的确认样本集合冻结为 `snapshot.npz`，以后增加的 Y 不自动混入这次试训。
- 固定使用已有 `train` / `val` / `test` 划分；所有标准化只在 train 上拟合，验证集选轮数和岭回归惩罚，test 只用于最终报告。
- Y 模型：真实物理连边 GNN、相同输入的单位邻接 GNN、MLP、去机制节点 GNN；训练集均值、小变量岭回归、限流利用率岭回归、两路压降岭回归。输出 MAE、RMSE、区间 MAE。
- 修复排序：仅用候选修复的 `Xq_virtual` / `Xm_virtual` / `C_virtual` 预测修复后 Y，预测越小代表估计裕度越大。在 test 中，要求修复前样本及每个修复子工况都已确认、均属 test、具有唯一严格最优修复项、所有虚拟输入可用。输出覆盖数量、Top-1 和 MRR；未达到 20 个严格组（含 5 个三元组）仍标为初步结果。
- `C` 中的已测供电工况和机制辅助特征来自独立小扰动观测；`NoMechanism` 只保留前 5 个基础工况量，避免把机制辅助特征绕过消融。没有把真实受损元件、加载边界或真实修复 Y 送入模型。

## 依赖

需要 Python 3.10+、NumPy、SciPy、PyTorch CPU。先检查 `D:\HWC\python_v2_venv\Scripts\python.exe` 能否 `import numpy, scipy, torch`。若缺 PyTorch，建议在 `D:\HWC` 下单独建立试训虚拟环境并安装 `numpy scipy torch`，不要在正在执行正式仿真的 Python 环境中安装包。

## 输出

每次给一个新的 `--output D:\HWC\trial_training_时间戳`。重点看 `summary.json`、`test_predictions.csv` 和 `snapshot_manifest.json`。`snapshot.npz`、`restoration_truth.json`、模型 `.pt` 和 `normalization.npz` 保留在服务器，不能上传到公开 GitHub。代码只做阶段性试训；网络研究级的最终结论仍需正式数据集闸门和足量测试修复分组。
