# MolCRAFT 复现（Modal）

复现 **MolCRAFT**（ICML 2024, [arXiv:2404.12141](https://arxiv.org/abs/2404.12141)）
论文 Table 2 的主结果：用官方 checkpoint 在 CrossDocked 的 100 个测试口袋上
各生成 100 个分子，然后算 Vina Score / Min / Dock、Strain Energy、Clash、RMSD、
QED / SA / Diversity、Binding Feasibility、Success Rate。

**一句话结论**：六个 Vina 指标全部复现到 **0.21 kcal/mol** 以内
（[结果表](#复现结果2026-12-03)）。过程中发现上游有两件事值得注意：
官方评估其实**没有用 EMA 权重**，以及一个常被引用的数据镜像里**一半的受体
和口袋不在同一坐标系**，会让 Vina 分数变成 0 却不报错。

## 前置条件

本仓库只有复现脚手架，**不含 MolCRAFT 模型代码**（上游是 CC-BY-NC-SA，
见 [NOTICE.md](NOTICE.md)）。先 clone 上游并指给本仓库：

```bash
git clone --depth 1 https://github.com/GenSI-THUAIR/MolCRAFT.git
export MOLCRAFT_SRC=$PWD/MolCRAFT/MolCRAFT     # 注意是里层那个同名目录

pip install modal && modal setup               # 需要一个 Modal 账号
export MODAL_DISABLE_API_PROXY=1               # 本地有 HTTP(S)_PROXY 时必须
```

| 环境变量 | 作用 |
|---|---|
| `MOLCRAFT_SRC` | 上游源码路径（必填） |
| `MOLCRAFT_PROFILE` | `~/.modal.toml` 里的 profile，留空用当前激活的 |
| `MOLCRAFT_GPU` | 默认 `A10G` |
| `PYTHON` | python 解释器，默认 `python` |

新建 Modal app 前先 `modal app list` 确认没有同名 app —— 部署会直接覆盖且无法回滚。
每个账号的 Volume 是独立的，换 profile 要重新准备数据。

**算力提醒**：完整复现约消耗 5 小时 GPU 采样 + 上百个 CPU 容器数小时的对接，
本次运行用掉了两个账号的免费额度。想先验证链路就跑 `./run.sh smoke`。

---

## 先说数据源：仓库的链接已经挂了

仓库 `scripts.mk` 里写死的四个 Google Drive 文件 ID，**2026-12 实测有三个是 404**
（直接 `curl` 就是 `Error 404`，不是配额问题）：

| 文件 | Drive ID | 状态 |
|---|---|---|
| `...pocket10_processed_final.lmdb`（3.78 GB） | `1jjJzc8Ur...` | **404** |
| `crossdocked_pocket10_pose_split.pt` | `1WMo-i38K...` | **404** |
| `test_set.zip` | `17jLiXNWY...` | **404** |
| `last.ckpt`（45 MB） | `1a1laBFYR...` | 还活着 |

TargetDiff 那个共享文件夹（`1j21cc7-...`）现在也列不出内容。

**换的路线：不要 lmdb。** 那个 3.78 GB 的 lmdb 本质上只是把 `test_set/`
里的文件预处理了一遍 —— `PocketLigandPairDataset._process` 干的事逐字就是：

```python
pocket_dict = PDBProtein(<...>_pocket10.pdb).to_dict_atom()
ligand_dict = parse_sdf_file(<...>.sdf)
data = ProteinLigandData.from_protein_ligand_dicts(...)
```

而 `*_pocket10.pdb` 和 `*.sdf` 都在 test_set 里现成放着。所以
`scripts/sample_pockets.py` 里的 `TestSetDataset` 在内存里现搭，走的是
**和 lmdb 完全相同的 featurization 路径**（连 `ProteinLigandData(**data.to_dict())`
这个存取往返都照着做了）。

test_set 从 HuggingFace 的 [`THU-ATOM/crossdocked`](https://huggingface.co/datasets/THU-ATOM/crossdocked)
取，其中 `crossdocked_test/` 就是 TargetDiff 的 test_set：93 个口袋目录、
100 个参考配体 SDF、完整受体 `*_rec.pdb`（Vina 对接用）、预裁好的
`*_pocket10.pdb`（采样用）。**一共 33 MB。**

切分文件也不需要了：test_set 本身就是那 100 个测试口袋。

> 哪天拿到了 lmdb，加 `--source lmdb` 就能切回仓库原来那条路。

## 整条链路

```
run_download.py   test_set(33MB, HuggingFace) + last.ckpt(45MB, Drive)
                  -> Volume molcraft-data
        ↓
check_env.py      镜像里 20 多个依赖和 2 个外部二进制逐项点一遍
        ↓
run_sample.py     GPU，按口袋切 shard 并行采样 -> Volume molcraft-out
                  <run>/sample/shard_XXX.pt   （只生成分子，不对接）
        ↓
run_eval.py       CPU，一个口袋一个容器并行跑 Vina + PoseCheck
                  <run>/eval/<pocket>.json
                  再汇总成 <run>/report.json，并打印"论文 vs 复现"对照表
```

### 为什么要把采样和评估拆开

仓库原本是一个进程干完（`DockingTestCallback` → `metrics.py`），但
`metrics.py` 里的对接是**串行 for 循环**，没有进程池。论文规模是
100 口袋 × 100 分子 = 1 万个分子，每个要跑三次 Vina
（`score_only` / `minimize` / `dock`，exhaustiveness=16），串行要几十小时，
而且全程占着 GPU 不放。

拆开之后：采样在 GPU 上跑完就释放，对接用一堆 CPU 容器并行，
每个容器只管一个口袋。**受体准备（pdb2pqr 加氢 + prepare_receptor4 转 pdbqt）
只做一次**，同口袋的 100 个分子复用 —— 仓库的 `PrepProt` 里本来就有
`if not os.path.exists(...)` 的缓存，按口袋切 shard 刚好用上。

---

## 用法

最省事的方式是用总驱动（每步都幂等，断哪儿重跑哪儿）：

```bash
cd sbdd-repro-modal
./run.sh setup     # 数据 + 权重 + 补受体 + 环境自检
./run.sh smoke     # 2 个口袋 × 5 个分子，验证整条链路
./run.sh full      # 论文规模：100 口袋 × 100 分子
./run.sh table     # 不重算，只重新汇总打表
./run.sh ema       # 对照臂：用 EMA 权重（见下面"上游代码的一个事实"）
```

分步跑：

```bash
export MOLCRAFT_SRC=<MolCRAFT clone 路径>/MolCRAFT
export MODAL_DISABLE_API_PROXY=1

# 0. 测试集(33MB) + 权重(45MB)
python -I run_download.py
python -I run_download.py --only receptors   # 补 8 个缺失受体，要流式读 46 GB

# 1. 环境自检（强烈建议先跑，依赖链很深：20 多个包 + 2 个外部二进制）
python -I check_env.py            # 只验依赖
python -I check_env.py --gpu      # 顺带验 CUDA、torch-scatter、knn_graph
python -I check_env.py --ckpt     # 看权重里有什么（排查 EMA）

# 2. 冒烟测试
python -I run_sample.py --smoke
python -I run_eval.py --run smoke --smoke

# 3. 论文规模
python -I run_sample.py                            # 100 口袋 × 100 分子，100 步
python -I run_eval.py --run official_s100_n100

# 只重新汇总打表，不重算
python -I run_eval.py --run official_s100_n100 --table-only

# 4. 标定与排错
python -I run_eval.py --run <run> --reference          # 参考配体标定（必做）
python -I diagnose.py --limit 200                      # 几何诊断：分子落在哪里
python -I run_eval.py --run <run> --list-degenerate    # 列出 Vina 全 0 的口袋
python -I run_eval.py --run <run> --drop-degenerate-flag   # 删掉以便重算
```

两个脚本都是**幂等**的：shard 的产物已经在 Volume 上就跳过，`--force` 才重算。
失败的 shard 可以单独重跑：`run_sample.py --only 3,7`。

常用开关：

| 开关 | 说明 |
|---|---|
| `--steps 50` | 采样步数。论文 5.3 节用 100 步（训练 schedule 是 1000 步） |
| `--num-samples 10` | 每个口袋生成几个分子 |
| `--shards 20` | 切成几个 GPU 容器 |
| `--sample-num-atoms prior` | 配体原子数来源，默认 `ref`（见下面"未定项"） |
| `--vina-seed 42` | 固定 Vina 种子，默认 0 = Vina 自己随机（和仓库一致） |
| `--exhaustiveness 8` | 降低对接精度换速度，论文用 16 |
| `--force-ema` | 用 EMA 权重（默认不用，和仓库一致） |
| `MOLCRAFT_GPU=A100-40GB` | 换卡，默认 A10G |
| `MOLCRAFT_PROFILE=xxx` | 指定 Modal profile，默认用当前激活的 |

## 文件

| 文件 | 作用 |
|---|---|
| `run.sh` | 总驱动，`setup / smoke / full / ema / table` |
| `modal_common.py` | 镜像、Volume、GPU、论文基准数字、BF/SR 阈值 |
| `run_download.py` | 阶段 0：测试集 + 权重 + 补受体 |
| `check_env.py` | 依赖自检（44 项），含 `--ckpt` 权重探查 |
| `run_sample.py` | 阶段 1：GPU 采样驱动，按口袋切 shard |
| `run_eval.py` | 阶段 2+3：并行对接评估 + 汇总打表 |
| `scripts/sample_pockets.py` | 容器内：采样（含绕过 lmdb 的 `TestSetDataset`） |
| `scripts/eval_shard.py` | 容器内：单个口袋的 Vina + PoseCheck + RMSD |
| `diagnose.py` | 几何诊断：生成分子 vs pocket10 vs 受体 vs 参考配体的距离 |
| `results/<run>.json` | 汇总报告（本地唯一产物，其余在 Volume 上） |
| `results/<run>_ref.json` | 参考配体标定报告 |
| `_untrusted/` | 从网上下的待查文件，不是代码 |

---

## 镜像配方的四条硬约束

都是先查上游包列表才定的，**别随手改**（细节见 `modal_common.py` 的注释）：

1. **Python 3.10 + conda-forge 的 vina**。论文钉的 `vina==1.2.2` 在 PyPI 上只有
   cp36–cp39 的 wheel，而 Modal 的 2025.06 镜像构建器最低只支持 3.10。
   conda-forge 上有 vina 1.2.2 的 py310 构建，所以版本和 Python 都不用降。
2. **torch 2.1.0 + cu121**。`data.pyg.org` 上有现成的 torch-scatter `pt21cu121`
   wheel，不用在镜像里编译 C++ 扩展。仓库表里写的是 torch 1.12 + cu116，
   但 cu116 跑不了 sm89 / sm90 的新卡。
3. **meeko 必须是 0.1.dev3**。仓库调的是 `preparator.prepare(ob_mol.OBMol)` 和
   `write_pdbqt_file()`，新版 meeko 这两个 API 都改了。
4. **numpy 锁在 1.23.5**。conda 的 openbabel 绑定按 numpy 1.x ABI 编的，
   谁把它升到 2.x，`from openbabel import pybel` 就炸。

### 一个坑：conda 的 vina 会让后续所有 pip 崩掉

conda-forge 的 vina 包把自己的版本号写成 `aafe735-mod`，pip 的 `packaging`
解析不了，于是装完 vina 之后**任何** pip 命令都会以
`InvalidVersion: 'aafe735-mod'` 退出 —— 连 `pip install numpy` 都不行。

所以镜像里 **vina 放在所有 pip 步骤之后装**，装完再把元数据里的版本号 sed 成
`1.2.2`，这样以后在容器里手动 pip 也不会炸。

---

## 和论文/仓库的偏离（会影响数字的都列在这）

| # | 偏离 | 影响 |
|---|---|---|
| 1 | `reduce` 用 bioconda 4.15，仓库 README 用的是 `mx` 频道的 3.24（已不维护） | 只影响 **Clash**（给蛋白加氢的位置）。不影响 Strain Energy —— 后者是 RDKit UFF 算配体自身张力，不碰蛋白 |
| 2 | **Diversity 是自己实现的**。仓库主流程 `metrics.py` 里根本没算 Div | 按 `core/evaluation/utils/similarity.py` 的 `Chem.RDKFingerprint` 算口袋内两两 Tanimoto，`Div = 1 - 均值`。论文没写用哪种指纹，换 Morgan 会得到不同的数 |
| 3 | **Vina Dock 不可复现**。`VinaDock.dock` 的默认 `seed=0`，而 Vina 把 0 当"随机种子" | 保持和仓库一致（默认 0），所以同一批分子重跑 Vina Dock 会有小幅波动。要固定就传 `--vina-seed 42`，但那就和仓库默认行为不同了 |
| 4 | 受体的 `.pqr` / `.pdbqt` 写在容器本地 `/tmp`，不写回 Volume | 仓库是写在 PDB 旁边。上百个容器同时往同一个 Volume 路径写会冲突。产物完全一样 |
| 5 | torch / CUDA / PyG 版本都比仓库表格新（见上面约束 2） | 理论上 BFN 采样是确定性的（给定 seed），但不同 CUDA 版本的浮点累加顺序会有差异，末位可能不同 |
| 6 | BF / SR 的分母用的是**能重建出来的分子数**，不是采样次数 | 论文 5.1 节只说"ratio of molecules"，没明确分母。报告里同时给了 `Complete (%)`，可以换算 |
| 7 | HF 镜像里有 **8 个口袋缺完整受体 PDB** | 这 8 个是 cross-dock 对（配体来自另一个 PDB 条目），镜像每个目录只放了一个 `*_rec.pdb`。采样不受影响（100 个 `*_pocket10.pdb` 都在），但对接要完整受体。`run_download.py --only receptors` 会从 Pitt 的官方全量档（46 GB，流式管道解包，不落盘）里补回来。补不上这 8 个口袋会在 eval 阶段被标 `no_receptor` 跳过，表格里的 `口袋 N` 显示实际参与汇总的数量 |

### 最大的坑：镜像里一半的受体 PDB 和 pocket10 不在同一坐标系

`diagnose.py` 量了全部 90 个口袋，结论是**模型侧完全正常、数据侧有坑**：

```
分子与 pocket10 有正常接触（最近原子 < 5 Å）: 90/90
分子质心距参考配体质心中位数:              0.77 Å     ← 生成在正确的结合位点
受体坐标系不匹配:                          45/90
```

典型例子 `ACE_HUMAN_650_1230_0`：

| 文件 | 质心 |
|---|---|
| `..._pocket10.pdb`（采样用，模型看到的） | `[-12.72, -7.54, 24.02]` |
| `3l3n_A_rec.pdb`（对接用） | `[13.25, -2.08, -25.1]` |

最近原子距离 **22.6 Å**，最坏的到 100 Å。CrossDocked 会把同一口袋内的结构
对齐到统一参考系，HF 镜像放的是**未对齐**的那份。后果是 Vina 的盒子里
一个受体原子都没有：

- `Vina Score / Min / Dock` 全部返回 **0.0**（注意是 0.0 而不是 NaN，
  所以不会被当成失败过滤掉，混进均值会把结果往 0 拉）
- `Clash` 也是 0（配体离蛋白太远，谈不上碰撞）
- `RMSD` 偏大（重对接会把配体挪到真正的口袋里）

**怎么修**：只能从 Pitt 的官方 CrossDocked2020 档取受体
（`run_download.py --only receptors`，默认 `--rec-mode all` 取全部，
整个测试集用同一个来源）。从 RCSB 下原始 PDB **不行** —— 那是原始坐标系，
同样对不上 CrossDocked 的对齐系。官方档里的 `_rec.pdb` 才与 pocket10 同源：
TargetDiff 的 `extract_pockets.py` 就是从它上面裁出 pocket10 的。

**防御**：`aggregate` 会在算指标前把"Vina 全 0"的口袋**整个剔掉**并打印数量，
`run_eval.py --list-degenerate` 可以列出来、`--drop-degenerate-flag` 删掉以便重算。
宁可少算口袋，也不能让 0 混进均值得出一个"看起来差距不大"的假结果。

### Clash 会有缺口，这是上游的已知状况

PoseCheck 算 Clash 要先用 `reduce` 给蛋白加氢，再走 prolif/MDAnalysis，
而 MDAnalysis 对部分受体会抛：

- `NoDataError: This Universe does not contain bonds information`
- `ValueError: vdw radii for types: CO` —— 受体里有钴离子，没有范德华半径

值得注意的是：**仓库自己的 `metrics.py` 里 clash 整段是注释掉的**
（`# clash = pc.calculate_clashes()[0]`，以及 `# metrics.update(stat1(results.clash_list, 'clash'))`），
论文的 Clash 来自单独跑的 `test/eval_posecheck.py`。所以论文作者用同一个
posecheck 版本（57a1938）也会碰到同样的失败。

本复现的处理：Strain 和 Clash **分开算**（strain 是 RDKit UFF 算配体自身，
不碰蛋白，不该被蛋白加载失败连累），Clash 算得出来就报，并在
`diag.clash_ok` 里记实际覆盖的分子数。表格下方会打印各指标的有效样本数。

### 参考配体标定：怎么知道管道本身是对的

生成分子的 Vina 比论文差，可能是三种完全不同的原因，光看生成分子分不开：

1. 生成的分子确实不如论文（模型/采样）
2. 对接协议和论文不同（盒子、受体处理）
3. 手上这 100 个口袋不是论文用的那 100 个

本想用权威切分文件确认测试集身份，但拆开 `crossdocked_pocket10_pose_split.pt`
看到里面**只有整数索引没有文件名**（train 10 万 + test 100 条，最大索引 16 万多），
没有 lmdb 就映射不回文件名 —— 这条路堵死。

换的办法：论文 Table 2 有一行 **Reference**，就是真实晶体配体的指标
（Vina Score -6.36 / Min -6.71 / Dock -7.45 / SE 34-107-196 / Clash 5.51 / SA 0.48）。
这些配体就在 `test_set/` 里。于是：

```bash
python -I run_eval.py --run <run> --reference
```

**用完全相同的管道去对接参考配体**，结果写到独立的 `eval_ref/`，
表头自动切换成对标 Reference 行。

- 对上了 → 测试集、受体、对接协议都正确，Vina 的差距只能归因于生成的分子
- 对不上 → 问题在管道上游，和模型无关

这是个自洽的检验，不依赖任何缺失文件。**任何复现结论都该先过这一关。**

### 一个踩过的坑：shard 的下标必须稳定

`TestSetDataset` 只按"有没有 `*_pocket10.pdb`"决定收不收条目，**绝不检查对接受体在不在**。
原因是 shard 按下标区间切（`[0,10)`、`[10,20)`…），而补受体是往同一个 Volume
里写文件。第一次跑的时候这两件事撞上了：

- 前 5 个 shard 先启动，看到 92 个口袋（当时按"要有受体"过滤）
- 另外 5 个在排队（这个账号的 GPU 并发是 5）
- 补受体的任务一提交，排队的 shard 启动时就会看到 100 个口袋

两批 shard 的区间定义不一致，口袋会被漏算或重复算。发现时还没有 shard 完成，
所以直接改成"数据集长度与受体无关"然后重跑。缺受体的口袋照样采样，
由 eval 阶段单独标记跳过。

### 上游代码的一个事实：官方评估其实没用 EMA 权重

官方 `last.ckpt` 里确实存了 `ema_state_dict`（367 个张量，和 `state_dict` 里的
原始权重平均绝对差 1.9e-3，不是摆设），`EMACallback.on_test_start` 也确实会
把它换进模型 —— **但前提是 `on_load_checkpoint` 被调过**。而
pytorch_lightning 2.0.8 的 `checkpoint_connector.py` 里：

```python
def _restore_modules_and_callbacks(self, checkpoint_path=None):
    self.resume_start(checkpoint_path)
    self.restore_model()
    self.restore_datamodule()
    if self.trainer.state.fn == TrainerFn.FITTING:   # ← 只有训练时
        self.restore_callbacks()                     #   才恢复 callback 状态
```

走 `trainer.test(ckpt_path=...)` 时 `state.fn` 是 `TESTING`，
所以 `on_load_checkpoint` 不会被调，`_ema_state_dict_ready` 一直是 `False`，
`on_test_start` 直接 return。

结论：仓库的 `make evaluate` 用的是**非 EMA 的原始权重**，论文数字大概也是
这么来的。所以本复现**默认也不用 EMA**，`run_sample.py` 的日志里会打
`ema=False`，那是预期行为不是故障。

想跑另一臂：`run_sample.py --force-ema`（会手动把 EMA 权重填进 callback，
产物落在带 `_ema` 后缀的 run 下，不和默认臂混）。

### 一个未定项：配体原子数从哪来

论文正文没写主表那行 "Ours" 的配体原子数是怎么定的。仓库 `make evaluate`
的默认是 `--sample_num_atoms ref`，即**直接用参考配体的原子数**。
本复现默认跟随仓库（`ref`），可以用 `--sample-num-atoms prior` 切到
按口袋体积采样原子数。

这个选择对 Vina 分数影响不小：分子越大 Vina 分数越负。所以报告里
一并输出了平均原子数，比较时请一起看。

---

## 复现结果（2026-12-03）

官方 checkpoint，100 个测试口袋 × 100 个分子 × 100 步，`--sample_num_atoms ref`，
Vina exhaustiveness 16。有效 **95 个口袋 / 9,460 个分子**
（98 个口袋完成对接，阳性对照门控剔除 3 个受体不可用的，再与参考配体行取交集）。

> 注：`results/official_s100_n100.json` 里 `diag.n_pockets` 记的是 **98**，
> 那是个计数 bug —— 传了 whitelist（两行取交集）之后，旧公式仍按
> `len(files) − 剔除数` 算，没有改成实际参与统计的口袋数。
> 真实值取同一文件的 `_common_pockets = 95`（可核验：9,460 ÷ 95 ≈ 99.6 个分子/口袋）。
> 代码已改成 `n_pockets = len(used)`，但两个 Modal 账号都停用了，没能重跑验证，
> 所以这份 JSON 保持原样未作手改。本表格里的指标数值不受影响 ——
> 它们本来就是在那 95 个口袋上算出来的。

### 生成分子 vs 论文 Ours 行

| 指标 | 复现 | 论文 | 差 |
|---|---|---|---|
| Vina Score Avg | **-6.65** | -6.59 | -0.06 |
| Vina Score Med | **-7.00** | -7.04 | +0.04 |
| Vina Min Avg | **-7.16** | -7.27 | +0.11 |
| Vina Min Med | **-7.15** | -7.26 | +0.11 |
| Vina Dock Avg | **-7.81** | -7.92 | +0.11 |
| Vina Dock Med | **-7.80** | -8.01 | +0.21 |
| SE 25 / 50 / 75 | 75 / 179 / 448 | 83 / 195 / 510 | 均偏好 |
| Clash Avg | 6.73 | 7.09 | -0.36 |
| RMSD %<2Å | 46.9 | 41.8 | +5.1 |
| SR (%) | 25.1 | 22.7 | +2.4 |
| BF (%) | 36.3 | 26.8 | +9.5 |
| Complete (%) | 97.8 | 96.7 | +1.0 |
| QED | 0.50 | 0.72 | **-0.22** |
| Div (%) | 66.5 | 33.8 | **+32.7** |

**六个 Vina 指标全部落在 0.21 kcal/mol 以内。**

### 管道标定：参考配体 vs 论文 Reference 行

| 指标 | 复现 | 论文 | 差 |
|---|---|---|---|
| **SE 50%** | **107** | **107** | **0** |
| Vina Dock Avg | -7.41 | -7.45 | +0.04 |
| Vina Score Med | -6.49 | -6.46 | -0.03 |
| Vina Min Avg | -6.76 | -6.71 | -0.05 |
| Clash Avg | 5.34 | 5.51 | -0.17 |
| RMSD %<2Å | 36.1 | 34.0 | +2.1 |

真实晶体配体走同一管道几乎逐项命中论文，所以生成分子那一行的差距
只能归因于生成的分子本身。

### 相对量（生成分子 − 参考配体），同一批口袋

| 指标 | 论文 | 复现 |
|---|---|---|
| Vina Score Med | -0.58 | -0.53 |
| Vina Min Med | -0.77 | -0.70 |
| Vina Dock Avg | -0.47 | -0.42 |
| Vina Dock Med | -0.75 | -0.53 |
| Clash Avg | +1.58 | +1.47 |
| SE 50% | +88 | +72 |
| RMSD %<2Å | +7.8 | +10.0 |

**13 / 13 项趋势一致。**

### 两个没对上的指标

- **QED 0.50 vs 0.72**：这个解释不了。我的参考配体 QED 是 0.47，生成分子 0.50，
  也就是说生成分子的类药性和真实配体相当；论文报 0.72 且不报 Reference 的 QED。
  真实 CrossDocked 配体的 QED 一般在 0.45–0.55，所以 0.72 偏高。留作未解项。
- **Div 66.5 vs 33.8**：仓库主流程 `metrics.py` 里**根本没算 Diversity**，
  这是我按 `similarity.py` 的 `Chem.RDKFingerprint` 自己实现的。
  换 Morgan 指纹会得到完全不同的数，所以这一项不可比。

### 训练

`run_train.py` 三段式跑通：`prepare` 用仓库自己的 `PocketLigandPairDataset`
打开记录校验（`protein_dim=27 / ligand_dim=13`，和 yaml 写死的一致；
`train=99,990` 对上论文的 "100,000 training pairs"），`smoke` 完整走完
训练→验证→测试→对接，正式训练跑到 epoch 0 的约 98%：

```
val/recon_loss  10.44 → 9.70 → 8.94 → 8.38 → 8.14 → 8.01 → 7.93 → 7.87 → 7.84 → 7.80 → 7.54 → 7.61
train loss      18~25 → 10.20
A10G 实测 1.67 it/s，每 epoch 12,499 步 ≈ 2 小时；15 epochs 含验证对接约 30–40 小时
```

未训完 15 epochs：Modal 账号额度耗尽（见下）。复现 Table 2 本来也不需要训练
——仓库 `make evaluate` 用的就是官方 checkpoint。

### 踩到的账号问题

本次运行中先后有**两个** Modal 账号被停用
（`ConflictError: workspace ... is disabled`，额度耗尽）。
Volume 在停用后**仍可读**，所以第一个账号的采样结果（10 个 shard，每个仅 2.2 MB）
被完整迁到第二个账号，没有重跑那 5 小时的 GPU 采样 —— 这是换账号时最值得知道的一点。
换账号时记得 `MOLCRAFT_PROFILE=<profile>`。

## 对照基准（论文 arXiv:2404.12141v4 Table 2）

硬编码在 `modal_common.py` 的 `PAPER` 里，`run_eval.py` 打表时并排显示。

| 指标 | 方向 | Ours (MolCRAFT) | Reference |
|---|---|---|---|
| Vina Score Avg / Med | ↓ | -6.59 / -7.04 | -6.36 / -6.46 |
| Vina Min Avg / Med | ↓ | -7.27 / -7.26 | -6.71 / -6.49 |
| Vina Dock Avg / Med | ↓ | -7.92 / -8.01 | -7.45 / -7.26 |
| SE 25% / 50% / 75% | ↓ | 83 / 195 / 510 | 34 / 107 / 196 |
| Clash Avg | ↓ | 7.09 | 5.51 |
| RMSD %<2Å / Avg | ↑ | 41.8 / 0.69 | 34.0 / 0.73 |
| SA / QED | ↑ | 0.50 / 0.72 | 0.48 / — |
| Div (%) | ↑ | 33.8 | 29.0 |
| BF (%) | ↑ | 26.8 | 25.0 |
| SR (%) | ↑ | 22.7 | 22.8 |

正文里另外两个数（不在表里）：Completeness **96.7%**，
100 个样本耗时 **141s**，采样 **100 步**。

> 论文自己有处不一致：正文说 RMSD < 2Å 的比例是 46%，Table 2 的 "Ours" 行写的是 41.8。
> 以表格为准。

---

## 阈值的来历

`modal_common.py` 里那几个看起来很怪的数字不是拍脑袋定的：

- **BF**：`Vina Score < -2.49` 且 `Strain Energy < 836` 且 `RMSD < 2Å`。
  前三个阈值是**真实晶体配体的 95 百分位**（论文 5.1 节），
  所以 Reference 这一行的 BF 天然就在 25% 左右。
- **SR**：`Vina Dock < -8.18` 且 `QED > 0.25` 且 `SA > 0.59`，
  沿用 Long et al. 2022 / Guan et al. 2022，方便和老论文的表格直接对比。

---

## 产物在哪

```bash
modal volume ls molcraft-data                      # 数据和权重
modal volume ls molcraft-out <run>                 # 采样和评估结果
modal volume ls molcraft-out <run>/sample          # shard_XXX.pt（含 RDKit Mol）
modal volume ls molcraft-out <run>/eval            # 每个口袋一个 JSON
modal volume get molcraft-out <run>/report.json .  # 汇总指标
```

本地只留 `results/<run>.json`（汇总报告），分子和中间产物都在 Volume 上。
