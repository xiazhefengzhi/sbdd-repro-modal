"""MolCRAFT 复现：Modal 镜像、Volume、App 的共用定义。

镜像配方的四条硬约束，都是先查上游包列表才定的，别随手改：

  1. Python 3.10 + conda-forge 的 vina。论文钉的 vina==1.2.2 在 PyPI 上只有
     cp36–cp39 的 wheel，而 Modal 的 2025.06 镜像构建器最低只支持 3.10
     （3.9 直接报 InvalidError）。conda-forge 上有 vina 1.2.2 的 py310 构建，
     所以版本不用降、Python 也不用降，只是换个渠道装。
  2. torch 2.1.0 + cu121。data.pyg.org 上有现成的 torch-scatter pt21cu121
     wheel，不用在镜像里编译 C++ 扩展（编译要十几分钟且常失败）。
     仓库表里写的是 torch 1.12 + cu116，但 cu116 跑不了 sm89/sm90 的新卡。
  3. meeko 必须是 0.1.dev3。仓库代码调的是 `preparator.prepare(ob_mol.OBMol)`
     和 `write_pdbqt_file()`，新版 meeko 这两个 API 都改了。好在 0.1.dev3 是
     py2.py3-none-any 的纯 python 包，3.10 能直接装。
  4. reduce 走 bioconda。posecheck 给蛋白加氢要这个二进制，conda-forge 里没有。
     仓库 README 用的是 `conda install -c mx reduce`(3.24)，mx 频道已经不维护，
     这里用 bioconda 的 4.15。只影响 Clash（加氢位置），不影响 Strain Energy
     （后者是 RDKit UFF 算配体自身，不碰蛋白）。

posecheck 钉在 57a1938：仓库 README 明确说这是论文里算 Strain Energy 用的版本，
换版本数值定义会变。

Volume：
  molcraft-data  数据和权重（lmdb / split / test_set / last.ckpt），只读为主
  molcraft-out   采样和评估的产物

换账号前先 `modal app list` 确认没有同名 app —— 部署会覆盖且无法回滚。
"""

import os
from pathlib import Path

import modal

HERE = Path(__file__).parent

# MolCRAFT 官方源码的本地 clone（只读，不要在里面改东西）：
#   git clone --depth 1 https://github.com/GenSI-THUAIR/MolCRAFT.git
#   export MOLCRAFT_SRC=<clone 路径>/MolCRAFT
# 上游代码**不包含**在本仓库里（它是 CC-BY-NC-SA 许可），请自行 clone。
REPO = Path(os.environ.get(
    "MOLCRAFT_SRC", str(HERE.parent / "molcraft_repo" / "src" / "MolCRAFT")))
# 只在本地校验。这个模块通过 add_local_python_source 也会在容器里被 import，
# 而容器里的 HERE 是 /root，算出来的默认路径必然不存在 —— 在那里 raise
# 会让每个函数在启动阶段就挂掉（报 SystemExit: 找不到 MolCRAFT 源码）。
# 容器里本来也不需要这个路径：源码在镜像构建时就已经拷进 WORK 了。
if modal.is_local() and not (REPO / "train_bfn.py").exists():
    raise SystemExit(
        f"找不到 MolCRAFT 源码：{REPO}\n"
        f"  git clone --depth 1 https://github.com/GenSI-THUAIR/MolCRAFT.git\n"
        f"  export MOLCRAFT_SRC=<clone 路径>/MolCRAFT"
    )

# 用 ~/.modal.toml 里的哪个 profile。留空则用 Modal 当前激活的 profile。
# 注意：跑完整复现会消耗不少额度（GPU 采样约 5 小时 + 上百个 CPU 容器做对接），
# 本次复现期间用掉了两个账号的免费额度。
PROFILE = os.environ.get("MOLCRAFT_PROFILE", "")
if PROFILE:
    os.environ.setdefault("MODAL_PROFILE", PROFILE)
os.environ.setdefault("MODAL_DISABLE_API_PROXY", "1")  # 本地 HTTP(S)_PROXY 会打断 Modal 的 gRPC

# 采样用的卡。模型很小（9 层、hidden 128），A10G 够用；用 MOLCRAFT_GPU 可覆盖。
# 仓库和论文都没写用什么卡，所以不默认上大卡。
GPU = os.environ.get("MOLCRAFT_GPU", "A10G")

DATA_VOL = modal.Volume.from_name("molcraft-data", create_if_missing=True)
OUT_VOL = modal.Volume.from_name("molcraft-out", create_if_missing=True)
# 训练单独一个 Volume：yaml 里 ./data 和 ./logs 都是写死的相对路径，
# 所以训练容器以挂载点为 cwd 跑，数据和 checkpoint 都在同一个 Volume 下
TRAIN_VOL = modal.Volume.from_name("molcraft-train", create_if_missing=True)

DATA_DIR = "/data"   # Volume molcraft-data 的挂载点
OUT_DIR = "/out"     # Volume molcraft-out 的挂载点
TRAIN_DIR = "/train" # Volume molcraft-train 的挂载点
WORK = "/workspace/MolCRAFT"

PYG_WHL = "https://data.pyg.org/whl/torch-2.1.0%2Bcu121.html"

image = (
    modal.Image.micromamba(python_version="3.10")
    .apt_install(
        "git", "wget", "unzip",
        # openbabel / rdkit / matplotlib 画图要的系统库
        "libxrender1", "libxext6", "libsm6", "libgomp1", "libgl1",
    )
    # openbabel 的 python 绑定和 reduce 二进制只有 conda 渠道有。
    # numpy 必须锁 1.x：conda 的 openbabel 绑定是按 numpy 1.x ABI 编的，
    # 谁把 numpy 升到 2.x，`from openbabel import pybel` 就会炸。
    .micromamba_install(
        "openbabel=3.1.1", "reduce", "numpy=1.23.5",
        channels=["conda-forge", "bioconda"],
    )
    .pip_install("scipy==1.10.1")
    .pip_install("torch==2.1.0", index_url="https://download.pytorch.org/whl/cu121")
    # torch-scatter 做聚合；torch-cluster 提供 knn_graph —— 模型 config 里
    # cutoff_mode=knn，少了它采样会在第一次 forward 就 ImportError
    .pip_install("torch-scatter==2.1.2", "torch-cluster==1.6.3", find_links=PYG_WHL)
    .pip_install(
        "torch-geometric==2.4.0",
        "pytorch_lightning==2.0.8",
        "rdkit==2023.9.5",
        "lmdb",
        "easydict",
        "absl-py",
        "pytz",
        "scikit-learn==1.3.2",
        "pyyaml",
        "fire",
        "overrides==7.3.1",   # 7.4+ 对签名检查更严，仓库的 @overrides 会报错
        "tqdm",
        "pandas",
        "matplotlib",
        "seaborn",
        "spyrmsd==0.5.2",
        "pebble",
        # 下面三个是扫了 core/ 和 test/ 的全部 import 才补上的：
        # torchdiffeq 被 sbdd_train_loop 直接 import（缺了模型都建不起来），
        # imageio 和 py3Dmol 在可视化那条链上
        "torchdiffeq==0.2.3",
        "imageio",
        "py3Dmol",
        # validation_callback.py 顶层就 import wandb，即使 --no_wandb 也要装
        "wandb",
    )
    # 对接链：配体/受体转 pdbqt 的工具（vina 本体在上面用 conda 装）
    .pip_install(
        "meeko==0.1.dev3",
        "pdb2pqr==3.6.1",
        "git+https://github.com/Valdes-Tresanco-MS/AutoDockTools_py3",
    )
    # posecheck：Strain Energy 和 Clash
    .pip_install(
        "prolif==2.0.3",
        "datamol==0.11.4",
        "git+https://github.com/cch1999/posecheck.git@57a1938",
    )
    # vina 必须放在所有 pip 步骤之后装。conda-forge 的 vina 包把自己的版本号写成
    # 'aafe735-mod'，pip 的 packaging 解析不了，装完之后**任何** pip 命令都会
    # 以 InvalidVersion 崩掉（连 `pip install numpy` 都不行）。
    # 装完顺手把元数据里的版本号改成 1.2.2，这样以后在容器里手动 pip 也不会炸。
    .micromamba_install("vina=1.2.2", channels=["conda-forge"])
    .run_commands(
        'SP=$(python -c "import site; print(site.getsitepackages()[0])"); '
        'for d in "$SP"/vina*.egg-info "$SP"/vina*.dist-info; do '
        '  [ -e "$d" ] || continue; '
        '  for f in PKG-INFO METADATA; do '
        '    [ -f "$d/$f" ] && sed -i "s/^Version: .*/Version: 1.2.2/" "$d/$f"; '
        '  done; '
        'done; '
        'python -c "import vina; print(\'vina ok\')" && pip --version'
    )
    .env({
        # configs/default.yaml 里 project_name 是 !ENV "${LOGNAME}_bfn_sbdd"，
        # 容器里没有 LOGNAME 会直接 KeyError
        "LOGNAME": "root",
        "PYTHONPATH": WORK,
        "MPLBACKEND": "Agg",
        "WANDB_MODE": "offline",
        "TOKENIZERS_PARALLELISM": "false",
    })
    .add_local_dir(
        REPO, WORK,
        ignore=["data", "logs", "checkpoints", "tmp", "**/__pycache__", "**/.git", "**/*.pyc"],
    )
    .add_local_dir(HERE / "scripts", f"{WORK}/modal_scripts")
    # 新版 Modal 不再自动挂载入口文件旁边的 python 模块，不声明的话容器里
    # `from modal_common import ...` 会 ModuleNotFoundError
    .add_local_python_source("modal_common")
)

# 论文 arXiv:2404.12141v4 Table 2 的 "Ours"(= MolCRAFT) 和 "Reference" 两行。
# 复现结果就是和这两行对照。箭头是论文标的方向。
PAPER = {
    "MolCRAFT": {
        "vina_score_avg": -6.59, "vina_score_med": -7.04,
        "vina_min_avg": -7.27, "vina_min_med": -7.26,
        "vina_dock_avg": -7.92, "vina_dock_med": -8.01,
        "se_25": 83, "se_50": 195, "se_75": 510,
        "clash_avg": 7.09,
        "rmsd_lt2_pct": 41.8, "rmsd_avg": 0.69,
        "sa_avg": 0.50, "qed_avg": 0.72,
        "div_pct": 33.8, "bf_pct": 26.8, "sr_pct": 22.7,
        "complete_pct": 96.7,   # 正文 5.2 节，不在表里
        "time_s": 141,          # 正文 5.2 节：100 个样本 141s
    },
    "Reference": {
        "vina_score_avg": -6.36, "vina_score_med": -6.46,
        "vina_min_avg": -6.71, "vina_min_med": -6.49,
        "vina_dock_avg": -7.45, "vina_dock_med": -7.26,
        "se_25": 34, "se_50": 107, "se_75": 196,
        "clash_avg": 5.51,
        "rmsd_lt2_pct": 34.0, "rmsd_avg": 0.73,
        "sa_avg": 0.48, "qed_avg": None,   # 论文此格是 "-"
        "div_pct": 29.0, "bf_pct": 25.0, "sr_pct": 22.8,
    },
}

# Binding Feasibility / Success Rate 的阈值。论文 5.1 节：前三个是参考分子的
# 95 分位，后三个沿用 Long et al. 2022 / Guan et al. 2022。
BF_VINA_SCORE = -2.49
BF_STRAIN = 836.0
BF_RMSD = 2.0
SR_VINA_DOCK = -8.18
SR_QED = 0.25
SR_SA = 0.59
