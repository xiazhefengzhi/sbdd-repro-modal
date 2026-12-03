"""容器内运行：用官方 checkpoint 给 CrossDocked 测试集口袋采样。只采样，不评估。

为什么要拆出来，不直接跑仓库的 `make evaluate`：
  仓库把采样和 Vina 对接放在同一个进程里（DockingTestCallback → metrics.py），
  而 metrics.py 里的对接是**串行 for 循环**，没有进程池。论文的规模是
  100 个口袋 × 100 个分子 = 1 万个分子，每个要跑 score_only + minimize + dock
  三次 Vina（exhaustiveness=16），串行要几十小时，还会一直占着 GPU。
  所以这里只把分子生成出来存盘，对接交给 run_eval.py 在一堆 CPU 容器上并行跑。

和仓库保持一致的地方（动了就对不上论文数字）：
  - argparse 的默认值逐字抄自 train_bfn.py
  - NormalizerCallback：坐标要除以 2.0
  - inference_mode=False（train_bfn.py 里 test 时就是 False）

关于 EMA 权重（结论：默认**不**用 EMA，这才是仓库的行为）：
  官方 last.ckpt 里确实存了 ema_state_dict（367 个张量，和原始权重平均差
  1.9e-3），EMACallback.on_test_start 也确实会把它换进模型 —— 但前提是
  on_load_checkpoint 被调过。而 pytorch_lightning 2.0.8 里：

      # checkpoint_connector.py::_restore_modules_and_callbacks
      if self.trainer.state.fn == TrainerFn.FITTING:
          self.restore_callbacks()        # 只有 fitting 才恢复 callback 状态

  走 trainer.test(ckpt_path=...) 时 state.fn 是 TESTING，所以
  on_load_checkpoint 不会被调，_ema_state_dict_ready 一直是 False，
  on_test_start 直接 return —— 用的是 state_dict 里的原始权重。
  仓库的 `make evaluate` 就是这条路，所以论文数字大概也是非 EMA 的。
  这里默认保持一致；想跑另一臂用 --force_ema 手动把 EMA 权重塞进 callback。

用法（Modal 容器内）：
  python modal_scripts/sample_pockets.py \
      --data_root /data --ckpt_path /data/checkpoints/last.ckpt \
      --pocket_start 0 --pocket_end 10 \
      --num_samples 100 --sample_steps 100 --eval_batch_size 10 \
      --out /out/<run>/sample/shard_000.pt
"""

import argparse
import json
import os
import sys
import time

import torch
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader
from torch_geometric.transforms import Compose

import pytorch_lightning as pl
from pytorch_lightning import seed_everything
from pytorch_lightning.callbacks import Callback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.config.config import Config
from core.models.sbdd_train_loop import SBDDTrainLoop
from core.callbacks.basic import GradientClip, NormalizerCallback, EMACallback
from core.callbacks.validation_callback import reconstruct_mol_and_filter_invalid
import core.utils.transforms as trans
from core.datasets import get_dataset
from core.datasets.pl_data import FOLLOW_BATCH, ProteinLigandData, torchify_dict
from core.datasets.utils import PDBProtein, parse_sdf_file


class TestSetDataset(torch.utils.data.Dataset):
    """直接从 test_set/ 目录现搭测试集，不走 lmdb。

    为什么要这样：仓库 scripts.mk 里那个 3.78 GB lmdb 的 Drive 链接已经 404
    （详见 run_download.py 的说明）。但 lmdb 本来就只是把 test_set 里的文件
    预处理了一遍，`PocketLigandPairDataset._process` 干的事逐字就是下面这几行：

        pocket_dict = PDBProtein(<...>_pocket10.pdb).to_dict_atom()
        ligand_dict = parse_sdf_file(<...>.sdf)
        data = ProteinLigandData.from_protein_ligand_dicts(
            protein_dict=torchify_dict(pocket_dict),
            ligand_dict=torchify_dict(ligand_dict))
        data.protein_filename = pocket_fn
        data.ligand_filename  = ligand_fn
        data = data.to_dict()                      # 存进 lmdb

    读出来时 DBReader.__getitem__ 再做 `ProteinLigandData(**data)` 并补 `data.id`。
    这里把这两步接在一起，所以 featurization 和走 lmdb 完全同一条路径。

    ligand_filename 存成相对路径（<口袋目录>/<sdf 名>），后面
    VinaDockingTask.from_generated_mol 要靠它拼出受体路径：
        protein_root/<dirname>/<basename[:10]>.pdb
    例如 ABL2_HUMAN_274_551_0/4xli_B_rec_4xli_1n1_lig_tt_min_0.sdf
      -> test_set/ABL2_HUMAN_274_551_0/4xli_B_rec.pdb

    **索引稳定性**：这里只按"有没有 *_pocket10.pdb"决定收不收一个条目，
    绝不看对接受体在不在。因为 shard 是按下标区间切的，而
    `run_download.py --only receptors` 会在跑的过程中往 Volume 里补受体 ——
    要是数据集长度随受体数量变化，排队中的 shard 启动时看到的总数就和
    先启动的那批不一样，分片区间会错位、口袋被漏算或重复算。
    缺受体的口袋留在集合里，由 eval 阶段单独标记跳过。
    """

    def __init__(self, test_set_root, transform=None):
        super().__init__()
        self.root = test_set_root.rstrip("/")
        self.transform = transform

        import glob

        sdfs = sorted(glob.glob(os.path.join(self.root, "*", "*.sdf")))
        self.items = []
        no_pocket, no_rec = [], []
        for sdf in sdfs:
            pocket = sdf[:-4] + "_pocket10.pdb"
            if not os.path.exists(pocket):
                no_pocket.append(os.path.relpath(sdf, self.root))
                continue
            self.items.append((
                os.path.relpath(pocket, self.root),
                os.path.relpath(sdf, self.root),
            ))
            # 只统计、不剔除：缺受体只影响对接，不影响采样，而剔除会让
            # 数据集长度随 Volume 内容变化，破坏 shard 的下标稳定性
            rec = os.path.join(os.path.dirname(sdf), os.path.basename(sdf)[:10] + ".pdb")
            if not os.path.exists(rec):
                no_rec.append(os.path.relpath(sdf, self.root))
        if no_pocket:
            print(f"[data] 跳过 {len(no_pocket)} 个缺 *_pocket10.pdb 的条目：{no_pocket[:3]}")
        if no_rec:
            print(f"[data] 注意：{len(no_rec)} 个口袋缺对接受体，照样会采样，"
                  f"但 eval 阶段会跳过（可用 run_download.py --only receptors 补）："
                  f"{no_rec[:3]}")
        if not self.items:
            raise RuntimeError(f"{self.root} 下没找到可用的 (sdf, _pocket10.pdb, _rec.pdb) 三件套")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        pocket_fn, ligand_fn = self.items[idx]
        pocket_dict = PDBProtein(os.path.join(self.root, pocket_fn)).to_dict_atom()
        ligand_dict = parse_sdf_file(os.path.join(self.root, ligand_fn))
        data = ProteinLigandData.from_protein_ligand_dicts(
            protein_dict=torchify_dict(pocket_dict),
            ligand_dict=torchify_dict(ligand_dict),
        )
        data.protein_filename = pocket_fn
        data.ligand_filename = ligand_fn
        # 和 lmdb 的存取往返保持一致
        data = ProteinLigandData(**data.to_dict())
        data.id = idx
        assert data.protein_pos.size(0) > 0
        if self.transform is not None:
            data = self.transform(data)
        return data


class DumpSamplesCallback(Callback):
    """把 test_step 产出的分子重建成 RDKit Mol 后存盘，不做任何对接。"""

    def __init__(self, out_path):
        super().__init__()
        self.out_path = out_path
        self.outputs = []

    def on_test_start(self, trainer, pl_module):
        self.outputs = []

    def on_test_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        self.outputs.extend(outputs)

    def on_test_epoch_end(self, trainer, pl_module):
        n_total = len(self.outputs)
        results, recon = reconstruct_mol_and_filter_invalid(self.outputs)

        # recon 里是比例，聚合多个 shard 时需要原始计数，这里一并存下来
        counts = {
            "n_total": n_total,
            "n_results": len(results),
            "n_complete": sum(1 for r in results if r.get("complete")),
            "n_valid": sum(1 for r in results if r.get("validity")),
        }
        os.makedirs(os.path.dirname(self.out_path), exist_ok=True)
        torch.save({"results": results, "recon": recon, "counts": counts}, self.out_path)
        print(f"[dump] {n_total} 个采样 -> {len(results)} 个可重建分子 -> {self.out_path}")
        print(f"[dump] counts={json.dumps(counts)}")


def build_args():
    parser = argparse.ArgumentParser()

    # ---- 以下逐字抄自 train_bfn.py，默认值不要改 ----
    parser.add_argument("--config_file", type=str, default="configs/default.yaml")
    parser.add_argument("--exp_name", type=str, default="official")
    parser.add_argument("--revision", type=str, default="default")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--wandb_resume_id", type=str, default=None)
    parser.add_argument("--empty_folder", action="store_true")
    parser.add_argument("--test_only", action="store_true", default=True)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--no_wandb", action="store_true", default=True)
    parser.add_argument("--logging_level", type=str, default="warning")
    parser.add_argument("--random_rot", action="store_true")
    parser.add_argument("--pos_noise_std", type=float, default=0)
    parser.add_argument("--pos_normalizer", type=float, default=2.0)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--v_loss_weight", type=float, default=1)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--scheduler", type=str, default="plateau", choices=["cosine", "plateau"])
    parser.add_argument("--weight_decay", type=float, default=0)
    parser.add_argument("--max_grad_norm", type=str, default="Q")
    parser.add_argument("--sigma1_coord", type=float, default=0.03)
    parser.add_argument("--beta1", type=float, default=1.5)
    parser.add_argument("--t_min", type=float, default=0.0001)
    parser.add_argument("--use_discrete_t", type=eval, default=True)
    parser.add_argument("--discrete_steps", type=int, default=1000)
    parser.add_argument("--destination_prediction", type=eval, default=True)
    parser.add_argument("--sampling_strategy", type=str, default="end_back_pmf",
                        choices=["vanilla", "end_back_pmf"])
    parser.add_argument("--time_emb_mode", type=str, default="simple",
                        choices=["simple", "sin", "rbf", "rbfnn"])
    parser.add_argument("--time_emb_dim", type=int, default=1)
    parser.add_argument("--pos_init_mode", type=str, default="zero", choices=["zero", "randn"])
    parser.add_argument("--ckpt_path", type=str, default="best")
    parser.add_argument("--num_samples", type=int, default=10)
    parser.add_argument("--sample_steps", type=int, default=100)
    parser.add_argument("--sample_num_atoms", type=str, default="ref", choices=["prior", "ref"])
    parser.add_argument("--visual_chain", action="store_true")
    parser.add_argument("--docking_mode", type=str, default="vina_score",
                        choices=["vina_score", "vina_dock"])

    # ---- 这几个是本脚本新加的 ----
    parser.add_argument("--data_root", type=str, default="/data",
                        help="Volume molcraft-data 的挂载点")
    parser.add_argument("--pocket_start", type=int, default=0)
    parser.add_argument("--pocket_end", type=int, default=100,
                        help="取测试集的 [start, end) 号口袋；完整测试集是 0–100")
    parser.add_argument("--eval_batch_size", type=int, default=10,
                        help="一个 batch 里放几个口袋。yaml 里写死 100（= 一次全塞进去），显存吃不住就调小")
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--workdir", type=str, default="/tmp/molcraft_logs")
    parser.add_argument("--force_ema", action="store_true",
                        help="手动把 ckpt 里的 ema_state_dict 塞进 EMACallback。"
                             "不加这个开关就和仓库一致（= 用非 EMA 的原始权重），"
                             "原因见本文件开头的说明")
    parser.add_argument("--source", type=str, default="test_set", choices=["test_set", "lmdb"],
                        help="test_set = 从 test_set/ 目录现搭（默认，lmdb 的 Drive 链接已失效）；"
                             "lmdb = 走仓库原来那条路，需要 data_root 下有 "
                             "crossdocked_v1.1_rmsd1.0_pocket10_processed_final.lmdb 和 split")
    return parser.parse_args()


def main():
    args = build_args()

    # time_emb_dim 的坑：train_bfn.py 的 argparse 默认是 0，但 README 里官方
    # 训练命令写的是 --time_emb_dim 1，官方 ckpt 是按 1 训的。这里默认 1。

    cfg = Config(**args.__dict__)

    # 路径改到 Volume 上。data.path 不带后缀，数据集类会自己拼成
    # <path>_processed_final.lmdb（而且 lmdb.open 用的是 subdir=False，是单个文件）
    cfg.data.path = os.path.join(args.data_root, "crossdocked_v1.1_rmsd1.0_pocket10")
    cfg.data.split = os.path.join(args.data_root, "crossdocked_pocket10_pose_split.pt")
    cfg.evaluation.docking_config.protein_root = os.path.join(args.data_root, "test_set")
    cfg.evaluation.batch_size = args.eval_batch_size
    cfg.evaluation.ckpt_path = args.ckpt_path

    cfg.accounting.logdir = args.workdir
    cfg.accounting.checkpoint_dir = os.path.join(args.workdir, "checkpoints")
    cfg.accounting.test_outputs_dir = os.path.join(args.workdir, "test_outputs")
    cfg.accounting.generated_mol_dir = os.path.join(args.workdir, "generated_mol")
    cfg.accounting.val_outputs_dir = os.path.join(args.workdir, "val_outputs")
    cfg.accounting.dump_config_path = os.path.join(args.workdir, "config.yaml")
    os.makedirs(args.workdir, exist_ok=True)

    seed_everything(cfg.seed, workers=True)

    # 数据集：和 train_bfn.py 的 get_dataloader 同一套 featurizer
    protein_featurizer = trans.FeaturizeProteinAtom()
    ligand_featurizer = trans.FeaturizeLigandAtom(cfg.data.transform.ligand_atom_mode)
    transform = Compose([protein_featurizer, ligand_featurizer])
    cfg.dynamics.protein_atom_feature_dim = protein_featurizer.feature_dim
    cfg.dynamics.ligand_atom_feature_dim = ligand_featurizer.feature_dim

    if args.source == "test_set":
        test_set = TestSetDataset(cfg.evaluation.docking_config.protein_root, transform=transform)
    else:
        _, subsets = get_dataset(config=cfg.data, transform=transform)
        test_set = subsets["test"]
    n_pockets = len(test_set)
    start, end = args.pocket_start, min(args.pocket_end, n_pockets)
    if start >= end:
        raise SystemExit(f"口袋区间空：[{start}, {end})，测试集一共 {n_pockets} 个")
    shard_set = Subset(test_set, list(range(start, end)))

    print(f"[data] source={args.source}  测试集 {n_pockets} 个口袋"
          f"（论文是 100），本 shard 取 [{start}, {end}) 共 {len(shard_set)} 个")
    print(f"[data] protein_dim={cfg.dynamics.protein_atom_feature_dim} "
          f"ligand_dim={cfg.dynamics.ligand_atom_feature_dim}")

    test_loader = DataLoader(
        shard_set,
        batch_size=cfg.evaluation.batch_size,
        shuffle=False,
        follow_batch=FOLLOW_BATCH,
        exclude_keys=["ligand_nbh_list"],
    )

    model = SBDDTrainLoop(config=cfg)
    dump_cb = DumpSamplesCallback(args.out)
    ema_cb = EMACallback(decay=cfg.train.ema_decay, ema_device="cuda")

    if args.force_ema:
        # Lightning 在 test 时不会调 on_load_checkpoint，所以自己把 EMA 权重
        # 填进去；填好后 on_test_start 就会把它换进模型
        ck = torch.load(args.ckpt_path, map_location="cpu")
        if "ema_state_dict" not in ck:
            raise SystemExit(f"{args.ckpt_path} 里没有 ema_state_dict，不能 --force_ema")
        ema_cb.ema_state_dict = ck["ema_state_dict"]
        ema_cb._ema_state_dict_ready = True
        del ck
        print(f"[ema ] --force_ema：已手动载入 {len(ema_cb.ema_state_dict)} 个 EMA 张量")

    trainer = pl.Trainer(
        default_root_dir=args.workdir,
        max_epochs=cfg.train.epochs,
        devices=1,
        logger=False,
        enable_checkpointing=False,
        num_sanity_val_steps=0,
        inference_mode=False,          # 和 train_bfn.py 的 test 分支一致
        callbacks=[
            GradientClip(max_grad_norm=cfg.train.max_grad_norm),
            NormalizerCallback(normalizer_dict=cfg.data.normalizer_dict),
            ema_cb,
            dump_cb,
        ],
    )

    t0 = time.time()
    trainer.test(model, dataloaders=test_loader, ckpt_path=cfg.evaluation.ckpt_path)
    elapsed = time.time() - t0

    # 显式打出用的是哪套权重。默认 False 是**预期行为**（和仓库一致），不是故障
    print(f"[ema ] _ema_state_dict_ready={ema_cb._ema_state_dict_ready} "
          f"({'EMA 权重' if ema_cb._ema_state_dict_ready else '原始权重，和仓库 make evaluate 一致'})")
    print(f"[time] {elapsed:.0f}s  口袋 {end-start} 个 × 每个 {cfg.evaluation.num_samples} 个分子"
          f" × {cfg.evaluation.sample_steps} 步")

    meta = {
        "pocket_start": start,
        "pocket_end": end,
        "num_samples": cfg.evaluation.num_samples,
        "sample_steps": cfg.evaluation.sample_steps,
        "sample_num_atoms": cfg.evaluation.sample_num_atoms,
        "eval_batch_size": cfg.evaluation.batch_size,
        "seed": cfg.seed,
        "ema_ready": bool(ema_cb._ema_state_dict_ready),
        "force_ema": bool(args.force_ema),
        "source": args.source,
        "elapsed_s": round(elapsed, 1),
    }
    with open(args.out + ".meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[meta] {json.dumps(meta)}")


if __name__ == "__main__":
    main()
