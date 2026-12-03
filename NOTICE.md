# 归属与许可

## 本仓库是什么

本仓库只包含**复现脚手架**：在 Modal 上跑 MolCRAFT 评估与训练的编排代码、
诊断工具、以及复现结果。这些文件是原创的。

## 本仓库不包含什么

**MolCRAFT 的模型代码一行都没有收录。** 需要自行 clone 上游：

```bash
git clone --depth 1 https://github.com/GenSI-THUAIR/MolCRAFT.git
export MOLCRAFT_SRC=$PWD/MolCRAFT/MolCRAFT
```

上游仓库 <https://github.com/GenSI-THUAIR/MolCRAFT> 的许可是
**CC-BY-NC-SA**（署名—非商业性使用—相同方式共享）。本仓库不重新分发它的代码，
也不因此改变它的许可。

## 论文

> MolCRAFT: Structure-Based Drug Design in Continuous Parameter Space.
> ICML 2024. <https://arxiv.org/abs/2404.12141>

本仓库 README 里引用了论文 Table 2 的数值，用途是和复现结果并排对照。

## 用到的第三方数据

| 来源 | 内容 | 说明 |
|---|---|---|
| [TargetDiff](https://github.com/guanjq/targetdiff) | CrossDocked 预处理数据与切分 | 官方 Google Drive 链接已 404（2026-12 实测） |
| [Zenodo 17790890](https://zenodo.org/records/17790890)（SeFMol） | `_processed_final.lmdb` / `pose_split.pt` / `test_set` | 实际使用的来源 |
| [THU-ATOM/crossdocked](https://huggingface.co/datasets/THU-ATOM/crossdocked) | `crossdocked_test/` | 曾用作 test_set，但其 `*_rec.pdb` 有一半与 pocket10 坐标系不符，详见 README |
| [CrossDocked2020 v1.1](https://bits.csb.pitt.edu/files/crossdock2020/) | 原始数据 | Pitt 官方档，46 GB |

各数据集的许可请以其原始发布者的声明为准。

## 工具链

AutoDock Vina、Meeko、AutoDockTools、Open Babel、PDB2PQR、RDKit、PoseCheck
（钉在 commit `57a1938`，与论文一致）、spyrmsd、PyTorch / PyG / Lightning。
各自许可见其项目。
