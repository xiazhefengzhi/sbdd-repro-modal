"""容器内运行：对一个口袋生成的分子做完整评估。一个 shard = 一个口袋。

为什么按口袋切：受体准备（pdb2pqr 加氢 + prepare_receptor4 转 pdbqt）很慢，
而同一个口袋的 100 个分子共用同一个受体。仓库的 PrepProt 里本来就有
`if not os.path.exists(...)` 的缓存，所以只要同一个容器只处理一个口袋，
受体就只准备一次，后面 100 个分子直接复用。

算的东西（对应论文 Table 2）：
  Vina Score   mode='score_only'   直接给生成姿势打分
  Vina Min     mode='minimize'     局部能量最小化后打分
  Vina Dock    mode='dock'         整个盒子重新搜索（exhaustiveness=16）
  SE           posecheck 的 strain energy（RDKit UFF 算配体自身张力）
  Clash        posecheck 的 clashes（要先给蛋白加氢，用 reduce）
  RMSD         生成姿势 vs 重对接姿势的对称性校正 RMSD（spyrmsd）
  QED / SA     scoring_func.get_chem
  Div          口袋内两两 Tanimoto 的 1 - 均值

两点偏离，都写在 README 里：
  1. Vina 的 seed。仓库 VinaDock.dock 的默认 seed=0，而 Vina 把 0 当成
     "随机种子"，所以重对接结果每次都不一样。默认保持 seed=0 和仓库一致，
     要可复现就传 --vina_seed 42。
  2. Diversity 仓库主流程里没算（metrics.py 里没有），这里按 similarity.py
     的 Chem.RDKFingerprint 自己实现。

用法（Modal 容器内）：
  python modal_scripts/eval_shard.py \
      --run_dir /out/<run> --ligand_filename <xxx/yyy.sdf> \
      --data_root /data --exhaustiveness 16 --workers 8 \
      --out /out/<run>/eval/<key>.json
"""

import argparse
import contextlib
import glob
import json
import math
import os
import shutil
import sys
import tempfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rdkit import Chem, DataStructs, RDLogger

RDLogger.DisableLog("rdApp.*")

from core.evaluation.docking_vina import PrepProt, VinaDockingTask
from core.evaluation.utils import scoring_func

# 每个 worker 进程里复用的全局量（fork 之后各自持有）
_G = {}


def stage_protein(data_root, ligand_filename, workdir):
    """把受体 PDB 拷到容器本地可写目录，并提前把受体准备好（只做一次）。

    不能直接在 Volume 上做：PrepProt 会在 PDB 旁边写 .pqr 和 .pdbqt，
    上百个容器同时往同一个 Volume 路径写会冲突。
    """
    rel_pdb = os.path.join(
        os.path.dirname(ligand_filename),
        os.path.basename(ligand_filename)[:10] + ".pdb",   # PDBId_Chain_rec.pdb
    )
    src = os.path.join(data_root, "test_set", rel_pdb)
    if not os.path.exists(src):
        # 退出码 3 = 缺受体，驱动据此标成 no_receptor 而不是失败
        print(f"[skip] 缺受体 PDB：{src}")
        sys.exit(3)

    dst = os.path.join(workdir, rel_pdb)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)

    # 在 fork 之前把 .pqr / .pdbqt 生成好，否则多个 worker 会同时跑 pdb2pqr 写同一个文件
    t0 = time.time()
    prot = PrepProt(dst)
    pqr = dst[:-4] + ".pqr"
    pdbqt = dst[:-4] + ".pdbqt"
    prot.addH(pqr)
    prot.get_pdbqt(pdbqt)
    if not os.path.exists(pdbqt) or os.path.getsize(pdbqt) == 0:
        raise RuntimeError(f"受体准备失败（pdb2pqr / prepare_receptor4 没产出）：{pdbqt}")
    print(f"[prot] 受体就绪 {time.time()-t0:.0f}s  {pdbqt}")
    return workdir, rel_pdb


def _init_worker(protein_root, tmp_root, exhaustiveness, vina_seed, do_dock, ligand_filename):
    _G.update(
        protein_root=protein_root,
        tmp_root=tmp_root,
        exhaustiveness=exhaustiveness,
        vina_seed=vina_seed,
        do_dock=do_dock,
        ligand_filename=ligand_filename,
    )


def _dock_one(payload):
    """在 worker 进程里跑三次 Vina。返回能 JSON 化的结果 + 重对接的 pose 字符串。

    mol 直接以对象传进来（RDKit Mol 可 pickle）。不走 MolBlock round-trip，
    因为 VinaDockingTask 里要 Chem.AddHs(mol, addCoords=True)，
    而 sanitize=False 读回来的分子缺环信息，加氢会失败。
    """
    idx, mol, pred_pos = payload
    out = {"idx": idx, "vina_score": None, "vina_min": None, "vina_dock": None,
           "dock_pose": None, "error": None}
    try:
        if mol is None:
            out["error"] = "mol is None"
            return out
        pos = np.asarray(pred_pos, dtype="float64")

        tmp_dir = os.path.join(_G["tmp_root"], f"w{os.getpid()}")
        os.makedirs(tmp_dir, exist_ok=True)

        kw = dict(protein_root=_G["protein_root"], tmp_dir=tmp_dir, pos=pos)
        exh = _G["exhaustiveness"]
        # cpu=1 很关键。仓库的 VinaDock.dock() 从不给 Vina() 传 cpu，Vina 就默认
        # 抢占全部核心 —— 仓库是串行对接所以无所谓，但这里有 N 个 worker 并行，
        # 每个 Vina 都想用满 N 核就是 N² 倍超订，日志里会刷
        # "At low exhaustiveness, it may be impossible to utilize all CPUs"。
        # 固定成每个 worker 一核，N 个 worker 刚好铺满容器。
        # exhaustiveness 只决定 MC 跑多少次，cpu 只决定怎么分到线程上，
        # 而仓库默认 seed=0（Vina 视作随机种子）本来就不可复现，
        # 所以钉 cpu=1 不会让结果比原来更不可比。
        vkw = dict(seed=_G["vina_seed"], cpu=1)

        task = VinaDockingTask.from_generated_mol(mol, _G["ligand_filename"], **kw)
        r = task.run(mode="score_only", exhaustiveness=exh, **vkw)
        out["vina_score"] = _aff(r)

        task = VinaDockingTask.from_generated_mol(mol, _G["ligand_filename"], **kw)
        r = task.run(mode="minimize", exhaustiveness=exh, **vkw)
        out["vina_min"] = _aff(r)

        if _G["do_dock"]:
            task = VinaDockingTask.from_generated_mol(mol, _G["ligand_filename"], **kw)
            r = task.run(mode="dock", exhaustiveness=exh, **vkw)
            out["vina_dock"] = _aff(r)
            pose = r[0].get("pose")
            if isinstance(pose, str) and pose != "None":
                out["dock_pose"] = pose
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def _aff(r):
    try:
        v = float(r[0]["affinity"])
        return None if math.isnan(v) else v
    except Exception:
        return None


def pdbqt_to_mol(pdbqt_block):
    """重对接出来的 pose 是 PDBQT 字符串，用 openbabel 转成 RDKit Mol。

    和仓库 test/eval_rmsd.py 的 get_pdbqt_mol 同一条路径。
    """
    from openbabel import openbabel as ob

    ob.obErrorLog.SetOutputLevel(0)
    with tempfile.NamedTemporaryFile("w", suffix=".pdbqt", delete=False) as f:
        f.write(pdbqt_block)
        path = f.name
    try:
        conv = ob.OBConversion()
        conv.SetInAndOutFormats("pdbqt", "pdb")
        obmol = ob.OBMol()
        if not conv.ReadFile(obmol, path):
            return None
        return Chem.MolFromPDBBlock(conv.WriteString(obmol), sanitize=False)
    finally:
        os.unlink(path)


def symmetry_rmsd(gen_mol, dock_mol):
    """对称性校正 RMSD。苯环上 6 个碳等价，逐原子配对会算出假的大值。"""
    from spyrmsd import molecule, rmsd as srmsd

    a = molecule.Molecule.from_rdkit(Chem.RemoveHs(gen_mol))
    b = molecule.Molecule.from_rdkit(Chem.RemoveHs(dock_mol))
    if a.coordinates.shape != b.coordinates.shape:
        return None
    return float(srmsd.symmrmsd(
        b.coordinates, a.coordinates,
        b.atomicnums, a.atomicnums,
        b.adjacency_matrix, a.adjacency_matrix,
    ))


def diversity(mols):
    """口袋内多样性 = 1 - 两两 Tanimoto 的均值。指纹和 similarity.py 一致。"""
    fps = []
    for m in mols:
        try:
            fps.append(Chem.RDKFingerprint(m))
        except Exception:
            pass
    if len(fps) < 2:
        return None
    sims = []
    for i in range(len(fps)):
        for j in range(i + 1, len(fps)):
            sims.append(DataStructs.TanimotoSimilarity(fps[i], fps[j]))
    return float(1.0 - np.mean(sims))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--ligand_filename", required=True, help="口袋的标识，来自采样结果")
    ap.add_argument("--sample_shard", default="",
                    help="只读这一个采样 shard。每个口袋只会落在一个 shard 里，"
                         "由 run_eval.py 的 plan 算好传进来，省掉把全部 shard "
                         "都反序列化一遍（100 个容器 × 10 个 shard 的无谓 I/O）")
    ap.add_argument("--data_root", default="/data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--exhaustiveness", type=int, default=16, help="yaml 里是 16")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--vina_seed", type=int, default=0, help="0 = Vina 自己随机，和仓库一致")
    ap.add_argument("--mode", default="vina_dock", choices=["vina_score", "vina_dock"])
    ap.add_argument("--skip_posecheck", action="store_true")
    ap.add_argument("--reference", action="store_true",
                    help="评参考配体（晶体结构里的真实配体）而不是生成的分子。"
                         "用来标定整条管道：论文 Table 2 有一行 Reference，"
                         "如果我们算出来的数字接近那一行，说明测试集、受体处理、"
                         "对接协议都对，Vina 的差距只能归因于生成的分子本身。")
    args = ap.parse_args()

    t_start = time.time()
    workdir = tempfile.mkdtemp(prefix="eval_")

    # ---- 1a. 参考配体模式：直接读晶体配体，不碰采样产物 ----
    if args.reference:
        ref_path = os.path.join(args.data_root, "test_set", args.ligand_filename)
        if not os.path.exists(ref_path):
            raise SystemExit(f"找不到参考配体：{ref_path}")
        mol = next(iter(Chem.SDMolSupplier(ref_path, sanitize=False)), None)
        if mol is None or mol.GetNumConformers() == 0:
            raise SystemExit(f"参考配体读不出构象：{ref_path}")
        try:
            Chem.SanitizeMol(mol)
            smi = Chem.MolToSmiles(mol)
        except Exception:
            smi = None
        items = [{
            "mol": mol,
            "ligand_filename": args.ligand_filename,
            "pred_pos": mol.GetConformer().GetPositions(),
            "smiles": smi,
            "complete": bool(smi and "." not in smi),
            "validity": bool(smi),
        }]
        print(f"[load] 参考配体模式：{args.ligand_filename} {mol.GetNumAtoms()} 个原子")

    # ---- 1. 从采样产物里挑出这个口袋的分子 ----
    elif args.sample_shard:
        shards = [args.sample_shard]
    else:
        shards = sorted(glob.glob(os.path.join(args.run_dir, "sample", "shard_*.pt")))

    if not args.reference:
        if not shards:
            raise SystemExit(f"{args.run_dir}/sample 下没有 shard_*.pt，先跑 run_sample.py")
        items = []
        for sp in shards:
            blob = torch.load(sp, map_location="cpu")
            for res in blob["results"]:
                if res["ligand_filename"] == args.ligand_filename:
                    items.append(res)
        print(f"[load] 口袋 {args.ligand_filename}: {len(items)} 个可重建分子"
              f"（扫了 {len(shards)} 个 shard）")
        if not items:
            raise SystemExit("这个口袋一个分子都没有")

    # ---- 2. 受体准备（fork 之前做完）----
    protein_root, rel_pdb = stage_protein(args.data_root, args.ligand_filename, workdir)

    # ---- 3. 三次 Vina，进程池并行 ----
    payloads = [
        (i, res["mol"], np.asarray(res["pred_pos"]).tolist())
        for i, res in enumerate(items)
    ]

    t0 = time.time()
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(protein_root, os.path.join(workdir, "tmp"),
                  args.exhaustiveness, args.vina_seed, args.mode == "vina_dock",
                  args.ligand_filename),
    ) as pool:
        dock_results = list(pool.map(_dock_one, payloads))
    print(f"[vina] {len(dock_results)} 个分子 {time.time()-t0:.0f}s "
          f"(workers={args.workers}, exhaustiveness={args.exhaustiveness})")

    # ---- 4. PoseCheck：strain 和 clash，整批一次算 ----
    mols = [r["mol"] for r in items]
    strains = [None] * len(mols)
    clashes = [None] * len(mols)
    if not args.skip_posecheck:
        from posecheck import PoseCheck

        # Strain Energy 和 Clash 必须分开算，不能共用一个 try：
        #   strain 是 RDKit UFF 算配体自身张力，**不碰蛋白**
        #   clash 要先用 reduce 给蛋白加氢，再走 prolif/MDAnalysis，
        #         而 MDAnalysis 对某些受体推不出化学键，会抛 NoDataError
        # 放在同一个 try 里的话，蛋白一加载失败就把本来能算的 strain 也丢了。
        try:
            pc = PoseCheck()
            pc.load_ligands_from_mols(mols)
            with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
                s = pc.calculate_strain_energy()
            for i in range(len(mols)):
                sv = s[i] if i < len(s) else None
                strains[i] = None if sv is None or (isinstance(sv, float) and math.isnan(sv)) else float(sv)
            print(f"[pose] strain 完成 {sum(1 for x in strains if x is not None)}/{len(mols)}")
        except Exception:
            print("[pose] strain 失败：\n" + traceback.format_exc())

        try:
            pc2 = PoseCheck()
            pc2.load_protein_from_pdb(os.path.join(protein_root, rel_pdb))
            pc2.load_ligands_from_mols(mols)
            with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
                c = pc2.calculate_clashes()
            for i in range(len(mols)):
                cv = c[i] if i < len(c) else None
                clashes[i] = None if cv is None else float(cv)
            print(f"[pose] clash 完成 {sum(1 for x in clashes if x is not None)}/{len(mols)}")
        except Exception as e:
            # 这类失败只影响 Clash 一项，照常继续
            print(f"[pose] clash 失败（{type(e).__name__}: {e}），这个口袋没有 Clash 数据")

    # ---- 5. QED / SA / RMSD ----
    records = []
    for i, res in enumerate(items):
        d = dock_results[i]
        chem = scoring_func.get_chem(res["mol"])

        rmsd_val = None
        if d["dock_pose"]:
            try:
                dm = pdbqt_to_mol(d["dock_pose"])
                if dm is not None:
                    rmsd_val = symmetry_rmsd(res["mol"], dm)
            except Exception:
                rmsd_val = None

        def _f(x):
            return None if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)

        records.append({
            "ligand_filename": args.ligand_filename,
            "smiles": res.get("smiles"),
            "complete": bool(res.get("complete")),
            "validity": bool(res.get("validity")),
            "atom_num": res["mol"].GetNumAtoms(),
            "vina_score": d["vina_score"],
            "vina_min": d["vina_min"],
            "vina_dock": d["vina_dock"],
            "qed": _f(chem.get("qed")),
            "sa": _f(chem.get("sa")),
            "lipinski": _f(chem.get("lipinski")),
            "logp": _f(chem.get("logp")),
            "strain": strains[i],
            "clash": clashes[i],
            "rmsd": rmsd_val,
            "error": d["error"],
        })

    out = {
        "ligand_filename": args.ligand_filename,
        "n_mols": len(records),
        "diversity": diversity(mols),
        "exhaustiveness": args.exhaustiveness,
        "vina_seed": args.vina_seed,
        "mode": args.mode,
        "elapsed_s": round(time.time() - t_start, 1),
        "records": records,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f)

    ok = sum(1 for r in records if r["vina_score"] is not None)
    okd = sum(1 for r in records if r["vina_dock"] is not None)
    print(f"[done] {args.out}  score成功 {ok}/{len(records)}  dock成功 {okd}/{len(records)}  "
          f"{out['elapsed_s']}s")
    shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    main()
