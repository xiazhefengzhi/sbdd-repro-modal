"""在 Modal 上训练 MolCRAFT（而不是只用官方 checkpoint 做推理）。

## 和复现评估的关系

复现论文 Table 2 **不需要训练** —— 仓库的 `make evaluate` 用的是官方发布的
`last.ckpt`（epoch=10, global_step=137489）。这个脚本是另一件事：从头训一个。

## 路径设计：不改仓库一行代码

`configs/default.yaml` 里数据和日志路径是**写死的相对路径**：

    data.path:  ./data/crossdocked_v1.1_rmsd1.0_pocket10
    split:      ./data/crossdocked_pocket10_pose_split.pt
    logdir:     ./logs/${LOGNAME}_bfn_sbdd/<exp>/<revision>
    protein_root: ./data/test_set      # 训练中途验证要跑 Vina 对接

所以不去 patch 它，而是把 Volume 挂到 /train 并**以 /train 为工作目录**跑，
相对路径自然落到 Volume 上：

    /train/data/crossdocked_v1.1_rmsd1.0_pocket10_processed_final.lmdb
    /train/data/crossdocked_pocket10_pose_split.pt
    /train/data/test_set/...
    /train/logs/.../checkpoints/last.ckpt     ← 被抢占后从这里续训

`core` 能 import 是因为镜像里设了 PYTHONPATH=/workspace/MolCRAFT，
所以 cwd 换掉也没事；config_file 传绝对路径。

## 训练数据从哪来

官方那份 `_processed_final.lmdb`（3.78 GB）的 Drive 链接已经 404。两个候选：

  hf      THU-ATOM/crossdocked 的 `_processed_fullatom.lmdb`（3.83 GB，166,500 条）
          + `crossdocked_name2id.pt` + `split_by_name_10m.pt`。
          CBGBench 的 README 写明 TargetDiff 的 de novo 训练读的就是这份
          fullatom lmdb。但它的 split 是**按名字**索引的，而仓库的
          `get_dataset` 要整数下标，所以要用 name2id 转一次（见 build_split）。
  zenodo  SeFMol 的数据包，里面确认有 TargetDiff 原版的 test_set
          （连 .pqr/.pdbqt 都预处理好了）；是否含训练 lmdb 由 probe 确认。

用法：
  python -I run_train.py --stage prepare            # 准备训练数据并自检
  python -I run_train.py --stage smoke              # 1 epoch debug，验证能跑
  python -I run_train.py --stage train              # 15 epochs，官方超参
  python -I run_train.py --stage train --resume     # 从 last.ckpt 续训
"""

import os
import subprocess
import sys

import modal

from modal_common import GPU, TRAIN_DIR, TRAIN_VOL, WORK, image

app = modal.App("molcraft-train", image=image)

HF_REPO = "THU-ATOM/crossdocked"
HF_LMDB = "pl/crossdocked_v1.1_rmsd1.0_pocket10_processed_fullatom.lmdb"
HF_NAME2ID = "pl/crossdocked_name2id.pt"
HF_SPLIT = "split_by_name_10m.pt"

# 仓库写死要找的文件名，HF 那份得改成这个名字
WANT_LMDB = "crossdocked_v1.1_rmsd1.0_pocket10_processed_final.lmdb"
WANT_SPLIT = "crossdocked_pocket10_pose_split.pt"

# README 里官方训练命令的超参，逐字抄
OFFICIAL_ARGS = [
    "--sigma1_coord", "0.03",
    "--beta1", "1.5",
    "--lr", "5e-4",
    "--time_emb_dim", "1",
    "--max_grad_norm", "Q",
    "--destination_prediction", "True",
    "--use_discrete_t", "True",
    "--num_samples", "10",
    "--sampling_strategy", "end_back_pmf",
]


@app.function(volumes={TRAIN_DIR: TRAIN_VOL}, cpu=8, memory=32768, timeout=14400)
def prepare(source="zenodo", force=False):
    """确认 /train/data 下的训练数据齐备，并用仓库自己的 Dataset 类真打开一条记录。

    source="zenodo"（默认）：`run_download.py --only zenodo` 已经把
    TargetDiff 原版的 lmdb + 整数下标 split + test_set 放好了，这里只做校验。
    source="hf"：退路。用 THU-ATOM/crossdocked 的 fullatom lmdb，
    它的 split 是按名字索引的，要用 name2id 转成整数下标。
    """
    import glob
    import shutil

    import torch

    data = os.path.join(TRAIN_DIR, "data")
    os.makedirs(data, exist_ok=True)
    TRAIN_VOL.reload()

    lmdb_path = os.path.join(data, WANT_LMDB)
    split_path = os.path.join(data, WANT_SPLIT)
    report = {}

    # ---- 1. lmdb ----
    if os.path.exists(lmdb_path) and not force:
        print(f"[skip] lmdb 已存在 {os.path.getsize(lmdb_path)/1e9:.2f} GB")
    else:
        from huggingface_hub import hf_hub_download

        print(f"[get ] {HF_REPO}:{HF_LMDB}")
        p = hf_hub_download(HF_REPO, HF_LMDB, repo_type="dataset",
                            local_dir="/tmp/hf_train")
        print(f"[mv  ] -> {lmdb_path}（改名成仓库写死要找的那个）")
        shutil.move(p, lmdb_path)
        TRAIN_VOL.commit()
    report["lmdb_bytes"] = os.path.getsize(lmdb_path)

    # ---- 2. split：名字 -> 整数下标 ----
    if os.path.exists(split_path) and not force:
        print("[skip] split 已存在")
    else:
        from huggingface_hub import hf_hub_download

        n2i_p = hf_hub_download(HF_REPO, HF_NAME2ID, repo_type="dataset",
                                local_dir="/tmp/hf_train")
        sp_p = hf_hub_download(HF_REPO, HF_SPLIT, repo_type="dataset",
                               local_dir="/tmp/hf_train")
        name2id = torch.load(n2i_p, map_location="cpu")
        by_name = torch.load(sp_p, map_location="cpu")
        print(f"[conv] name2id {len(name2id)} 条; split keys={list(by_name)}")
        sample_k = next(iter(name2id))
        print(f"[conv] name2id 的 key 形如: {sample_k!r} -> {name2id[sample_k]!r}")

        idx_split, missed = {}, 0
        for k, pairs in by_name.items():
            ids = []
            for item in pairs:
                key = tuple(item) if isinstance(item, (list, tuple)) else item
                if key in name2id:
                    ids.append(int(name2id[key]))
                else:
                    missed += 1
            idx_split[k] = ids
        print(f"[conv] 转换结果: "
              + ", ".join(f"{k}={len(v)}" for k, v in idx_split.items())
              + f"；name2id 里找不到的 {missed} 条")
        if not any(idx_split.values()):
            raise RuntimeError("split 一条都没转出来，name2id 的 key 格式可能不同，看上面的样例")
        torch.save(idx_split, split_path)
        TRAIN_VOL.commit()
        report["split_sizes"] = {k: len(v) for k, v in idx_split.items()}

    # ---- 3. test_set（训练中途验证要跑 Vina）----
    ts = os.path.join(data, "test_set")
    if not os.path.isdir(ts):
        from huggingface_hub import snapshot_download

        print("[get ] test_set（训练中的验证回调要用它做对接）")
        local = snapshot_download(HF_REPO, repo_type="dataset",
                                  allow_patterns="crossdocked_test/*",
                                  local_dir="/tmp/hf_ts")
        shutil.copytree(os.path.join(local, "crossdocked_test"), ts)
        TRAIN_VOL.commit()
    report["n_test_sdf"] = len(glob.glob(f"{ts}/*/*.sdf"))

    # ---- 4. 自检：真的用仓库的 Dataset 类打开一条记录 ----
    sys.path.insert(0, WORK)
    os.chdir(TRAIN_DIR)
    from torch_geometric.transforms import Compose

    import core.utils.transforms as trans
    from core.datasets import get_dataset

    class _Cfg:
        pass

    cfg = _Cfg()
    cfg.name = "pl"
    cfg.path = os.path.join("./data", "crossdocked_v1.1_rmsd1.0_pocket10")
    cfg.split = os.path.join("./data", WANT_SPLIT)
    cfg.with_split = True
    cfg.transform = _Cfg()
    cfg.transform.ligand_atom_mode = "add_aromatic"

    pf = trans.FeaturizeProteinAtom()
    lf = trans.FeaturizeLigandAtom(cfg.transform.ligand_atom_mode)
    ds, subsets = get_dataset(config=cfg, transform=Compose([pf, lf]))
    print(f"[check] lmdb 共 {len(ds)} 条；"
          + ", ".join(f"{k}={len(v)}" for k, v in subsets.items()))
    d = subsets["train"][0]
    print(f"[check] 第一条训练样本: protein_pos={tuple(d.protein_pos.shape)} "
          f"ligand_pos={tuple(d.ligand_pos.shape)} "
          f"protein_feat={tuple(d.protein_atom_feature.shape)} "
          f"ligand_feat={tuple(d.ligand_atom_feature_full.shape)}")
    print(f"[check] featurizer 维度: protein={pf.feature_dim} ligand={lf.feature_dim}"
          f"（yaml 里写的是 27 / 13）")
    report.update(n_entries=len(ds),
                  subsets={k: len(v) for k, v in subsets.items()},
                  protein_dim=pf.feature_dim, ligand_dim=lf.feature_dim,
                  protein_pos=tuple(d.protein_pos.shape),
                  ligand_pos=tuple(d.ligand_pos.shape))
    return report


def _run_train(extra, epochs, resume):
    cmd = [
        "python", f"{WORK}/train_bfn.py",
        "--config_file", f"{WORK}/configs/default.yaml",
        "--exp_name", "repro", "--revision", "v1",
        "--epochs", str(epochs),
        "--no_wandb",
        *OFFICIAL_ARGS, *extra,
    ]
    if resume:
        cmd.append("--resume")
    print("[cmd]", " ".join(cmd))
    # cwd=/train 是关键：yaml 里 ./data 和 ./logs 都是相对路径，
    # 这样数据从 Volume 读、checkpoint 往 Volume 写
    code = subprocess.run(cmd, cwd=TRAIN_DIR).returncode
    TRAIN_VOL.commit()
    if code != 0:
        if code < 0 or code == 137:
            raise RuntimeError(f"训练被信号中断（{code}），交给 Modal 重试并从 last.ckpt 续训")
        return code
    return 0


@app.function(volumes={TRAIN_DIR: TRAIN_VOL}, gpu=GPU, cpu=8, memory=65536, timeout=3600)
def smoke():
    """`make debug` 那条路：1 epoch、800 条重复样本，只验证能跑通。"""
    return _run_train(["--debug"], epochs=1, resume=False)


@app.function(
    volumes={TRAIN_DIR: TRAIN_VOL}, gpu=GPU, cpu=8, memory=65536,
    timeout=86400, single_use_containers=True,
    retries=modal.Retries(max_retries=10, initial_delay=10.0),
)
def train(epochs=15, resume=False, batch_size=0):
    extra = ["--batch_size", str(batch_size)] if batch_size else []
    return _run_train(extra, epochs=epochs, resume=resume)


@app.local_entrypoint()
def main(stage: str = "prepare", source: str = "hf", epochs: int = 15,
         batch_size: int = 0, resume: bool = False, force: bool = False):
    if stage == "prepare":
        r = prepare.remote(source, force)
        print("\n=== 训练数据就绪情况 ===")
        for k, v in r.items():
            print(f"  {k}: {v}")
        if r.get("protein_dim") != 27 or r.get("ligand_dim") != 13:
            print("\n[警告] featurizer 维度和 yaml 里写的 27/13 不一致，"
                  "说明这份 lmdb 的预处理和仓库预期不同，训练结果不可直接和论文比")
        print("\n下一步：python -I run_train.py --stage smoke")
        return

    if stage == "smoke":
        code = smoke.remote()
        sys.exit("冒烟训练失败，见日志" if code else 0)

    if stage == "train":
        print(f"开始训练：{epochs} epochs，GPU={GPU}，"
              f"被抢占会自动重试并从 last.ckpt 续训")
        if epochs < 15:
            # train_bfn.py 在 fit 之后会无条件跑 trainer.test()，那是 100 个口袋
            # 的串行 Vina 对接（metrics.py 里没有进程池），要好几个小时。
            # 想"只训 N epoch 看看"的话，别等它自己结束：
            # ckpt_freq=1 每个 epoch 末就存盘，看到 checkpoint 就可以停掉。
            print(f"[提示] epochs<15：fit 结束后 train_bfn.py 会跑 trainer.test()，"
                  f"那是串行对接要几小时。建议看到 "
                  f"logs/root_bfn_sbdd/repro/v1/checkpoints/last.ckpt 落盘后直接停 app，"
                  f"评估另走 run_sample.py + run_eval.py（并行版）")
        code = train.remote(epochs, resume, batch_size)
        sys.exit("训练失败，见日志" if code else 0)

    sys.exit(f"未知 stage: {stage}（可选 prepare / smoke / train）")
