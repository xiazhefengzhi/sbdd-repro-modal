"""几何诊断：生成的分子到底落在哪里。

起因：评估结果里有一批口袋的 Vina Score / Min / Dock **全是 0.00**，
clash 也恰好是 0。论文里 clash 是 7.09（参考分子 5.51），一个真正落在
口袋里的配体不可能 100 个分子全都零碰撞 —— 所以怀疑生成的分子根本不在
蛋白附近，Vina 的盒子里没有受体原子，于是返回 0。

这个脚本对若干口袋量四件事：
  1. 生成分子的质心
  2. pocket10 蛋白（采样时模型看到的那个）的质心
  3. 完整受体 *_rec.pdb（对接时用的那个）的质心
  4. 分子每个原子到最近受体原子的距离

如果 1 和 2 很近、但 1 和 3 很远，说明两个 PDB 不在同一个坐标系；
如果 1 和 2 就很远，说明是坐标还原（去中心化 + 反归一化）出了问题。

用法：
  python -I diagnose.py --run official_s100_n100 --limit 6
"""

import argparse
import os
import sys

import modal

from modal_common import DATA_DIR, DATA_VOL, OUT_DIR, OUT_VOL, WORK, image

app = modal.App("molcraft-diagnose", image=image)


@app.function(volumes={DATA_DIR: DATA_VOL, OUT_DIR: OUT_VOL}, cpu=4, memory=16384, timeout=3600)
def geom(run, limit):
    import glob

    import numpy as np
    import torch

    sys.path.insert(0, WORK)
    os.chdir(WORK)

    OUT_VOL.reload()
    DATA_VOL.reload()
    shards = sorted(glob.glob(f"{OUT_DIR}/{run}/sample/shard_*.pt"))
    if not shards:
        raise RuntimeError(f"{OUT_DIR}/{run}/sample 下没有 shard")

    def pdb_coords(path):
        """只取 ATOM/HETATM 的 xyz，不依赖任何解析库。"""
        xs = []
        with open(path) as f:
            for ln in f:
                if ln.startswith(("ATOM", "HETATM")) and len(ln) >= 54:
                    try:
                        xs.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
                    except ValueError:
                        pass
        return np.asarray(xs, dtype="float64")

    rows = []
    seen = set()
    for sp in shards:
        blob = torch.load(sp, map_location="cpu")
        for res in blob["results"]:
            lf = res["ligand_filename"]
            if lf in seen:
                continue
            seen.add(lf)

            pos = np.asarray(res["pred_pos"], dtype="float64")
            d = os.path.dirname(lf)
            base = os.path.basename(lf)
            pocket_p = os.path.join(DATA_DIR, "test_set", lf[:-4] + "_pocket10.pdb")
            rec_p = os.path.join(DATA_DIR, "test_set", d, base[:10] + ".pdb")
            ref_p = os.path.join(DATA_DIR, "test_set", lf)

            row = {"ligand_filename": lf, "n_atoms": int(pos.shape[0]),
                   "mol_center": pos.mean(0).round(2).tolist()}

            pk = pdb_coords(pocket_p) if os.path.exists(pocket_p) else np.empty((0, 3))
            rc = pdb_coords(rec_p) if os.path.exists(rec_p) else np.empty((0, 3))

            if pk.size:
                row["pocket_center"] = pk.mean(0).round(2).tolist()
                row["d_mol_pocket"] = round(float(np.linalg.norm(pos.mean(0) - pk.mean(0))), 2)
                dmin = np.sqrt(((pos[:, None, :] - pk[None, :, :]) ** 2).sum(-1)).min()
                row["min_dist_to_pocket"] = round(float(dmin), 2)
            if rc.size:
                row["rec_center"] = rc.mean(0).round(2).tolist()
                row["d_mol_rec"] = round(float(np.linalg.norm(pos.mean(0) - rc.mean(0))), 2)
                # 分块算，受体可能几万个原子
                dmin = min(
                    float(np.sqrt(((pos[:, None, :] - rc[i:i + 4000][None, :, :]) ** 2).sum(-1)).min())
                    for i in range(0, len(rc), 4000)
                )
                row["min_dist_to_rec"] = round(dmin, 2)
                row["n_rec_atoms"] = int(len(rc))
            # 参考配体的质心：模型本该在它附近生成
            if os.path.exists(ref_p):
                rf = pdb_coords(ref_p)
                if rf.size == 0:
                    from rdkit import Chem
                    m = next(iter(Chem.SDMolSupplier(ref_p, sanitize=False)), None)
                    if m is not None and m.GetNumConformers():
                        rf = m.GetConformer().GetPositions()
                if len(rf):
                    row["ref_lig_center"] = np.asarray(rf).mean(0).round(2).tolist()
                    row["d_mol_reflig"] = round(
                        float(np.linalg.norm(pos.mean(0) - np.asarray(rf).mean(0))), 2)
            rows.append(row)
            if len(rows) >= limit:
                break
        if len(rows) >= limit:
            break

    def fmt(r):
        return (f"{r['ligand_filename'][:45]:46s} {r['n_atoms']:4d} "
                f"{r.get('d_mol_pocket', float('nan')):10.2f} {r.get('min_dist_to_pocket', float('nan')):6.2f} "
                f"{r.get('d_mol_rec', float('nan')):8.2f} {r.get('min_dist_to_rec', float('nan')):6.2f} "
                f"{r.get('d_mol_reflig', float('nan')):10.2f}")

    hdr = (f"{'口袋':46s} {'原子':>4s} {'到pocket10':>10s} {'最近':>6s} "
           f"{'到受体':>8s} {'最近':>6s} {'到参考配体':>10s}")

    # min_dist_to_rec 才是判据（质心距离对大蛋白没意义）：
    # 分子和受体没有任何接触，说明两个 PDB 不在同一坐标系
    BAD = 5.0
    bad = [r for r in rows if (r.get("min_dist_to_rec") is None
                               or r["min_dist_to_rec"] > BAD)]
    no_rec = [r for r in rows if r.get("min_dist_to_rec") is None]

    print(f"\n口袋总数 {len(rows)}")
    print(f"分子与 pocket10 有正常接触（最近原子 < 5 Å）: "
          f"{sum(1 for r in rows if (r.get('min_dist_to_pocket') or 99) < BAD)}/{len(rows)}")
    print(f"分子质心距参考配体质心中位数: "
          f"{np.median([r['d_mol_reflig'] for r in rows if 'd_mol_reflig' in r]):.2f} Å")
    print(f"\n受体坐标系不匹配（最近原子 > {BAD} Å 或缺受体）: {len(bad)}/{len(rows)}")

    if len(rows) <= 15:
        print(f"\n{hdr}\n{'-' * len(hdr)}")
        for r in rows:
            print(fmt(r))
    if bad:
        print(f"\n{hdr}\n{'-' * len(hdr)}")
        for r in bad:
            print(fmt(r))
    for r in bad[:3]:
        print(f"\n{r['ligand_filename']}")
        print(f"  分子质心     {r['mol_center']}")
        print(f"  pocket10质心 {r.get('pocket_center')}")
        print(f"  受体质心     {r.get('rec_center')}  ({r.get('n_rec_atoms')} 原子)")
        print(f"  参考配体质心 {r.get('ref_lig_center')}")
    return {"rows": rows, "bad": [r["ligand_filename"] for r in bad],
            "no_rec": [r["ligand_filename"] for r in no_rec]}


@app.function(volumes={DATA_DIR: DATA_VOL, OUT_DIR: OUT_VOL}, cpu=4, memory=32768, timeout=3600)
def split_check(run):
    """确认已有的采样结果对应的口袋，是否就是 lmdb+split 里那 100 个测试口袋。

    之前因为官方 lmdb 链接 404，采样走的是"从 test_set 的 *_pocket10.pdb
    现搭数据集"那条路，口袋集合是按文件名排序得到的。现在拿到了 Zenodo 上
    TargetDiff 原版的 lmdb + 整数下标 split，可以直接对照：

      相同 -> 已有的采样结果有效，只需换上正确受体重跑评估，省掉重新采样
      不同 -> 必须用 --source lmdb 重新采样
    """
    import glob

    import torch

    sys.path.insert(0, WORK)
    os.chdir(WORK)
    DATA_VOL.reload()
    OUT_VOL.reload()

    from core.datasets.pl_pair_dataset import PocketLigandPairDataset

    root = os.path.join(DATA_DIR, "crossdocked_v1.1_rmsd1.0_pocket10")
    split_p = os.path.join(DATA_DIR, "crossdocked_pocket10_pose_split.pt")
    for p in (root + "_processed_final.lmdb", split_p):
        if not os.path.exists(p):
            raise SystemExit(f"缺文件：{p}（先跑 run_download.py --only zenodo）")

    ds = PocketLigandPairDataset(root)
    split = torch.load(split_p, map_location="cpu")
    print(f"[split] lmdb {len(ds)} 条；split: "
          + ", ".join(f"{k}={len(v)}" for k, v in split.items()))

    test_idx = split["test"]
    lmdb_names = []
    for i in test_idx:
        lmdb_names.append(ds[int(i)].ligand_filename)
    print(f"[split] 测试集 {len(lmdb_names)} 个条目，前 3 个：{lmdb_names[:3]}")

    # 已有采样结果覆盖的口袋
    sampled = set()
    for sp in sorted(glob.glob(f"{OUT_DIR}/{run}/sample/shard_*.pt")):
        blob = torch.load(sp, map_location="cpu")
        for r in blob["results"]:
            sampled.add(r["ligand_filename"])
    print(f"[split] 已采样口袋 {len(sampled)} 个")

    L, S = set(lmdb_names), sampled
    inter = L & S
    print(f"\n交集 {len(inter)}  仅在 lmdb {len(L - S)}  仅在已采样 {len(S - L)}")
    if L - S:
        print(f"  仅在 lmdb 的前 3 个: {sorted(L - S)[:3]}")
    if S - L:
        print(f"  仅在已采样的前 3 个: {sorted(S - L)[:3]}")
    verdict = ("一致：已有采样结果可直接复用，只需换正确受体重跑评估"
               if not (L - S) and not (S - L)
               else "不一致：必须用 --source lmdb 重新采样")
    print(f"\n结论：{verdict}")
    return {"n_lmdb_test": len(L), "n_sampled": len(S), "n_inter": len(inter),
            "only_lmdb": sorted(L - S)[:20], "only_sampled": sorted(S - L)[:20],
            "identical": not (L - S) and not (S - L)}


@app.local_entrypoint()
def main(run: str = "official_s100_n100", limit: int = 6, split: bool = False):
    if split:
        split_check.remote(run)
        return
    rows = geom.remote(run, limit)
    bad = [r for r in rows if (r.get("min_dist_to_rec") or 99) > 6]
    print(f"\n离受体最近原子距离 > 6 Å 的口袋：{len(bad)}/{len(rows)}")
    if bad:
        print("这些口袋的分子不在蛋白表面附近，Vina 盒子里没有受体原子，分数必然是 0")
