"""阶段 2+3：并行跑 Vina / PoseCheck，然后汇总成论文 Table 2 的对照表。

一个口袋一个 CPU 容器（受体只准备一次，100 个分子复用），100 个口袋并行。
算完再把所有 shard 的 JSON 汇总成指标，和论文 arXiv:2404.12141v4 Table 2
的 "Ours" / "Reference" 两行并排打出来。

幂等：某个口袋的 JSON 已经在 Volume 上就跳过，加 --force 才重算。

用法：
  python -I run_eval.py --run smoke --smoke        # 只评 1 个口袋，exhaustiveness 降到 8
  python -I run_eval.py --run official_s100_n100   # 完整 100 个口袋
  python -I run_eval.py --run <run> --table-only   # 不重算，只重新汇总打表
  python -I run_eval.py --run <run> --vina-seed 42 # 固定 Vina 种子（仓库默认 0 = 随机）
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime

import modal

from modal_common import (
    BF_RMSD, BF_STRAIN, BF_VINA_SCORE, DATA_DIR, DATA_VOL, OUT_DIR, OUT_VOL,
    PAPER, SR_QED, SR_SA, SR_VINA_DOCK, WORK, image,
)

app = modal.App("molcraft-eval", image=image)

HERE = os.path.dirname(os.path.abspath(__file__))


@app.function(volumes={OUT_DIR: OUT_VOL}, cpu=2, memory=16384, timeout=3600)
def plan(run):
    """扫一遍采样产物，列出所有口袋，并统计重建成功率的分母。"""
    import glob

    import torch

    OUT_VOL.reload()
    shards = sorted(glob.glob(f"{OUT_DIR}/{run}/sample/shard_*.pt"))
    if not shards:
        raise RuntimeError(f"{OUT_DIR}/{run}/sample 下没有 shard_*.pt，先跑 run_sample.py")

    pockets, counts = [], {"n_total": 0, "n_results": 0, "n_complete": 0, "n_valid": 0}
    seen = set()
    for sp in shards:
        blob = torch.load(sp, map_location="cpu")
        for k in counts:
            counts[k] += blob["counts"].get(k, 0)
        for res in blob["results"]:
            lf = res["ligand_filename"]
            if lf not in seen:
                seen.add(lf)
                # 记下这个口袋落在哪个 shard，评估时只读那一个文件
                pockets.append({"ligand_filename": lf, "shard": sp})
    print(f"[plan] {len(shards)} 个采样 shard，{len(pockets)} 个口袋，counts={counts}")
    return {"pockets": pockets, "counts": counts, "n_shards": len(shards)}


@app.function(
    volumes={DATA_DIR: DATA_VOL, OUT_DIR: OUT_VOL},
    cpu=8,
    memory=16384,
    timeout=86400,
    retries=modal.Retries(max_retries=2, initial_delay=10.0),
)
def eval_pocket(job):
    key = job["ligand_filename"].replace("/", "__").replace(".sdf", "")
    # 参考配体的结果单独放一个目录，绝不和生成分子的结果混在一起
    sub = "eval_ref" if job.get("reference") else "eval"
    out_path = f"{OUT_DIR}/{job['run']}/{sub}/{key}.json"

    OUT_VOL.reload()
    if os.path.exists(out_path) and not job["force"]:
        print(f"[skip] {key} 已存在")
        return {"key": key, "status": "exists", "out": out_path}

    cmd = [
        "python", "modal_scripts/eval_shard.py",
        "--run_dir", f"{OUT_DIR}/{job['run']}",
        "--ligand_filename", job["ligand_filename"],
        "--data_root", DATA_DIR,
        "--exhaustiveness", str(job["exhaustiveness"]),
        "--workers", str(job["workers"]),
        "--vina_seed", str(job["vina_seed"]),
        "--mode", job["mode"],
        "--sample_shard", job["shard"],
        "--out", out_path,
    ]
    if job.get("reference"):
        cmd.append("--reference")
    print("[cmd]", " ".join(cmd))
    code = subprocess.run(cmd, cwd=WORK).returncode
    OUT_VOL.commit()

    if code == 3:
        # 这个口袋没有完整受体 PDB，没法对接。不算失败，但要在汇总里显式记一笔
        return {"key": key, "status": "no_receptor"}
    if code != 0:
        if code < 0 or code == 137:
            raise RuntimeError(f"{key} 被信号中断（{code}），交给 Modal 重试")
        return {"key": key, "status": "failed", "code": code}
    return {"key": key, "status": "ok", "out": out_path}


@app.function(volumes={OUT_DIR: OUT_VOL}, cpu=2, memory=16384, timeout=3600)
def drop_degenerate(run, dry_run=True):
    """删掉"Vina 分数全是 0"的口袋结果，好让它们被重新评估。

    这种结果的成因是受体 PDB 和 pocket10 不在同一坐标系（HF 镜像里一半如此，
    见 run_download.py 的说明）：Vina 盒子里没有受体原子，score/min/dock
    全返回 0.0，clash 也是 0。0.0 不是 NaN，所以不会被当成失败过滤掉，
    必须显式识别并重算，否则会把 0 当成真实亲和力算进均值。

    判据：这个口袋所有分子的 |vina_score| 都 < 1e-9。
    """
    import glob

    OUT_VOL.reload()
    files = sorted(glob.glob(f"{OUT_DIR}/{run}/eval/*.json"))
    bad = []
    for fp in files:
        try:
            blob = json.load(open(fp))
        except Exception:
            bad.append(fp)
            continue
        vals = [r.get("vina_score") for r in blob.get("records", [])]
        have = [v for v in vals if v is not None]
        if have and all(abs(v) < 1e-9 for v in have):
            bad.append(fp)

    print(f"[drop] {len(files)} 个口袋里，{len(bad)} 个是 Vina 全 0 的退化结果")
    for fp in bad[:5]:
        print(f"       {os.path.basename(fp)}")
    if not dry_run:
        for fp in bad:
            os.remove(fp)
        OUT_VOL.commit()
        print(f"[drop] 已删除 {len(bad)} 个，重跑 run_eval.py 会重新评估它们")
    else:
        print("[drop] dry-run，没有删除。加 --drop-degenerate 才真删")
    return {"n_total": len(files), "n_bad": len(bad),
            "bad": [os.path.basename(p) for p in bad]}


@app.function(volumes={OUT_DIR: OUT_VOL}, cpu=2, memory=16384, timeout=3600)
def aggregate(run, counts, reference=False, ref_gate=True, whitelist=None):
    """把每个口袋的 JSON 汇总成论文 Table 2 的那一行。"""
    import glob

    import numpy as np

    sub = "eval_ref" if reference else "eval"
    OUT_VOL.reload()
    files = sorted(glob.glob(f"{OUT_DIR}/{run}/{sub}/*.json"))
    if not files:
        raise RuntimeError(f"{OUT_DIR}/{run}/{sub} 下没有结果")

    # 阳性对照门控：参考配体（晶体结构里的真实配体）就是每个口袋的阳性对照。
    # 真实配体在自己的受体里必须打出合理分数；打不出来，就是这个受体不可用
    # （坐标系错位有两种表现：完全错开 -> Vina 全 0；部分错位 -> 配体撞进蛋白
    #  密度里，分数变成很大的正值、clash 几十次）。后者骗过了"全 0"过滤，
    # 只有阳性对照能抓到。抓到就把整个口袋从统计里剔除。
    # 门控对两种模式都生效：坏受体的口袋必须同时从"生成分子"和"参考配体"
    # 两行里剔掉，否则相对量（生成 − 参考）是在不同口袋集合上相减，没有意义。
    bad_receptor = {}
    if ref_gate:
        for rp in sorted(glob.glob(f"{OUT_DIR}/{run}/eval_ref/*.json")):
            try:
                rb = json.load(open(rp))
            except Exception:
                continue
            rr = rb.get("records") or []
            if not rr:
                continue
            vs = rr[0].get("vina_score")
            # 真实配体打出 >0 分 = 和受体严重重叠 = 受体不可用
            if vs is None or vs > 0:
                bad_receptor[os.path.basename(rp)] = vs
        if bad_receptor:
            print(f"[agg] 阳性对照门控：{len(bad_receptor)} 个口袋的参考配体"
                  f"打出非负 Vina 分数，判定受体不可用，整个口袋剔除")

    wl = set(whitelist) if whitelist else None
    recs, divs, degenerate, gated, used = [], [], [], [], []
    for fp in files:
        base = os.path.basename(fp)
        # whitelist：只用两行共有的口袋，这样相对量才是在同一批口袋上相减
        if wl is not None and base not in wl:
            continue
        if base in bad_receptor:
            gated.append(base)
            continue
        blob = json.load(open(fp))
        # 防御性剔除：受体与 pocket10 坐标系不符的口袋，Vina 会把 score/min/dock
        # 全返回 0.0。0.0 不是 NaN，混进均值会把结果拉向 0，必须按口袋整个剔掉。
        vals = [r.get("vina_score") for r in blob.get("records", [])]
        have = [v for v in vals if v is not None]
        if have and all(abs(v) < 1e-9 for v in have):
            degenerate.append(os.path.basename(fp))
            continue
        used.append(base)
        recs.extend(blob["records"])
        if blob.get("diversity") is not None:
            divs.append(blob["diversity"])
    if degenerate:
        print(f"[agg] 剔除 {len(degenerate)} 个 Vina 全 0 的退化口袋"
              f"（受体坐标系不符）：{degenerate[:3]}")

    def col(name):
        return np.array([r[name] for r in recs if r.get(name) is not None], dtype="float64")

    def avg_med(name):
        a = col(name)
        if a.size == 0:
            return None, None, 0
        return float(np.mean(a)), float(np.median(a)), int(a.size)

    vs_avg, vs_med, vs_n = avg_med("vina_score")
    vm_avg, vm_med, vm_n = avg_med("vina_min")
    vd_avg, vd_med, vd_n = avg_med("vina_dock")

    strain = col("strain")
    se = (
        [float(x) for x in np.percentile(strain, [25, 50, 75])]
        if strain.size else [None, None, None]
    )
    clash = col("clash")
    rmsd = col("rmsd")
    qed = col("qed")
    sa = col("sa")

    n = len(recs)

    def ratio(pred):
        hits = sum(1 for r in recs if pred(r))
        return 100.0 * hits / n if n else None

    # BF：Vina Score、Strain、RMSD 三个条件同时满足。缺任何一项就算不满足。
    def bf_ok(r):
        return (
            r.get("vina_score") is not None and r["vina_score"] < BF_VINA_SCORE
            and r.get("strain") is not None and r["strain"] < BF_STRAIN
            and r.get("rmsd") is not None and r["rmsd"] < BF_RMSD
        )

    def sr_ok(r):
        return (
            r.get("vina_dock") is not None and r["vina_dock"] < SR_VINA_DOCK
            and r.get("qed") is not None and r["qed"] > SR_QED
            and r.get("sa") is not None and r["sa"] > SR_SA
        )

    n_total = counts.get("n_total", 0)
    metrics = {
        "vina_score_avg": vs_avg, "vina_score_med": vs_med,
        "vina_min_avg": vm_avg, "vina_min_med": vm_med,
        "vina_dock_avg": vd_avg, "vina_dock_med": vd_med,
        "se_25": se[0], "se_50": se[1], "se_75": se[2],
        "clash_avg": float(np.mean(clash)) if clash.size else None,
        "rmsd_lt2_pct": 100.0 * float((rmsd < BF_RMSD).mean()) if rmsd.size else None,
        "rmsd_avg": float(np.mean(rmsd)) if rmsd.size else None,
        "qed_avg": float(np.mean(qed)) if qed.size else None,
        "sa_avg": float(np.mean(sa)) if sa.size else None,
        "div_pct": 100.0 * float(np.mean(divs)) if divs else None,
        "bf_pct": ratio(bf_ok),
        "sr_pct": ratio(sr_ok),
        # Generation Success：能重建成完整分子的 / 采样次数
        "complete_pct": 100.0 * counts.get("n_complete", 0) / n_total if n_total else None,
        "valid_pct": 100.0 * counts.get("n_valid", 0) / n_total if n_total else None,
    }
    diag = {
        # 必须用实际参与统计的口袋数。不能写成 len(files) - 剔除数：
        # 传了 whitelist（两行取交集）时 files 仍是全部文件，那样会虚报
        "n_pockets": len(used),
        "n_pockets_seen": len(files),
        "n_pockets_degenerate": len(degenerate),
        "n_pockets_bad_receptor": len(gated),
        "n_molecules": n,
        "n_sampled": n_total,
        "vina_score_ok": vs_n, "vina_min_ok": vm_n, "vina_dock_ok": vd_n,
        "strain_ok": int(strain.size), "clash_ok": int(clash.size), "rmsd_ok": int(rmsd.size),
        "errors": sum(1 for r in recs if r.get("error")),
    }
    print(f"[agg] {json.dumps(diag)}")

    report = {"run": run, "reference": bool(reference), "metrics": metrics, "diag": diag,
              "pockets_used": used,
              "generated_at": datetime.utcnow().isoformat() + "Z"}
    name = "report_ref.json" if reference else "report.json"
    with open(f"{OUT_DIR}/{run}/{name}", "w") as f:
        json.dump(report, f, indent=2)
    OUT_VOL.commit()
    return report


# 表格行：(显示名, metrics 的 key, 小数位, 方向)  方向 ↓ = 越小越好
ROWS = [
    ("Vina Score Avg",  "vina_score_avg", 2, "↓"),
    ("Vina Score Med",  "vina_score_med", 2, "↓"),
    ("Vina Min Avg",    "vina_min_avg",   2, "↓"),
    ("Vina Min Med",    "vina_min_med",   2, "↓"),
    ("Vina Dock Avg",   "vina_dock_avg",  2, "↓"),
    ("Vina Dock Med",   "vina_dock_med",  2, "↓"),
    ("SE 25%",          "se_25",          0, "↓"),
    ("SE 50%",          "se_50",          0, "↓"),
    ("SE 75%",          "se_75",          0, "↓"),
    ("Clash Avg",       "clash_avg",      2, "↓"),
    ("RMSD %<2A",       "rmsd_lt2_pct",   1, "↑"),
    ("RMSD Avg",        "rmsd_avg",       2, "↑"),
    ("SA Avg",          "sa_avg",         2, "↑"),
    ("QED Avg",         "qed_avg",        2, "↑"),
    ("Div (%)",         "div_pct",        1, "↑"),
    ("BF (%)",          "bf_pct",         1, "↑"),
    ("SR (%)",          "sr_pct",         1, "↑"),
    ("Complete (%)",    "complete_pct",   1, "↑"),
]


def print_table(report):
    m = report["metrics"]
    is_ref = report.get("reference")
    # 评参考配体时，对标的是论文的 Reference 行；评生成分子时对标 Ours 行
    paper = PAPER["Reference"] if is_ref else PAPER["MolCRAFT"]
    ref = PAPER["MolCRAFT"] if is_ref else PAPER["Reference"]
    col_main = "论文 Ref" if is_ref else "论文 Ours"
    col_side = "论文 Ours" if is_ref else "论文 Ref"

    print("\n" + "=" * 78)
    title = "参考配体标定" if is_ref else "生成分子"
    print(f"论文 Table 2 (arXiv:2404.12141v4) vs 本次复现 —— {title}")
    print("=" * 78)
    print(f"{'指标':<16}{'方向':<5}{col_main:>11}{'复现':>11}{'差值':>10}{col_side:>11}")
    print("-" * 78)
    for label, key, nd, direction in ROWS:
        p = paper.get(key)
        o = m.get(key)
        r = ref.get(key)
        ps = f"{p:.{nd}f}" if isinstance(p, (int, float)) else "-"
        os_ = f"{o:.{nd}f}" if isinstance(o, (int, float)) else "-"
        rs = f"{r:.{nd}f}" if isinstance(r, (int, float)) else "-"
        if isinstance(p, (int, float)) and isinstance(o, (int, float)):
            gap = o - p
            gs = f"{gap:+.{nd}f}"
        else:
            gs = "-"
        print(f"{label:<16}{direction:<5}{ps:>11}{os_:>11}{gs:>10}{rs:>11}")
    print("-" * 78)
    d = report["diag"]
    print(f"口袋 {d['n_pockets']}  分子 {d['n_molecules']}  采样次数 {d['n_sampled']}  "
          f"报错 {d['errors']}")

    # 相对量比较：如果测试集难度和论文不同，绝对值不可比，但
    # "生成分子 − 参考配体" 这个差值是协议无关的，论文真正的主张就在这个相对量上
    # （论文：Vina Dock Ours -7.92 vs Ref -7.45，即比真实配体好 0.47）
    ref_report = report.get("_ref_metrics")
    if ref_report and not is_ref:
        print("\n" + "-" * 78)
        print("相对量（生成分子 − 参考配体）：测试集难度不同时，这个差值才可比")
        print(f"{'指标':<16}{'论文':>12}{'复现':>12}{'一致?':>10}")
        print("-" * 78)
        for label, key, nd, direction in ROWS:
            po, pr = PAPER["MolCRAFT"].get(key), PAPER["Reference"].get(key)
            oo, orf = m.get(key), ref_report.get(key)
            if not all(isinstance(x, (int, float)) for x in (po, pr, oo, orf)):
                continue
            pd_, od = po - pr, oo - orf
            # 方向一致（都是生成分子更好或都更差）才算复现了这个趋势
            same = "✓" if (pd_ >= 0) == (od >= 0) else "✗"
            print(f"{label:<16}{pd_:>+12.{nd}f}{od:>+12.{nd}f}{same:>10}")
    if d.get("n_pockets_bad_receptor"):
        print(f"[注意] 另有 {d['n_pockets_bad_receptor']} 个口袋被阳性对照门控剔除"
              f"（参考配体在自己的受体里打出非负 Vina 分数 = 受体不可用）")
    if d.get("n_pockets_degenerate"):
        print(f"[注意] 另有 {d['n_pockets_degenerate']} 个口袋因受体坐标系不符被剔除"
              f"（Vina 全 0）。先跑 `run_download.py --only receptors`，"
              f"再 `run_eval.py --run {report['run']} --drop-degenerate`")
    print(f"各指标有效样本数: vina_score={d['vina_score_ok']} vina_min={d['vina_min_ok']} "
          f"vina_dock={d['vina_dock_ok']} strain={d['strain_ok']} clash={d['clash_ok']} "
          f"rmsd={d['rmsd_ok']}")


@app.local_entrypoint()
def main(
    run: str = "official_s100_n100",
    exhaustiveness: int = 16,
    workers: int = 8,
    vina_seed: int = 0,
    mode: str = "vina_dock",
    only: str = "",
    force: bool = False,
    table_only: bool = False,
    drop_degenerate_flag: bool = False,
    list_degenerate: bool = False,
    reference: bool = False,
    ref_gate: bool = True,
    smoke: bool = False,
):
    if smoke:
        run = run if run != "official_s100_n100" else "smoke"
        exhaustiveness, only = 8, "1"

    if list_degenerate or drop_degenerate_flag:
        r = drop_degenerate.remote(run, dry_run=not drop_degenerate_flag)
        print(f"\n退化口袋 {r['n_bad']}/{r['n_total']}")
        if not drop_degenerate_flag:
            print("加 --drop-degenerate-flag 才真删；删完重跑 run_eval.py 会重评它们")
            return

    info = plan.remote(run)
    pockets, counts = info["pockets"], info["counts"]

    if only:
        k = int(only)
        pockets = pockets[:k]
        print(f"[only] 只评前 {k} 个口袋")

    if not table_only:
        jobs = [{
            "run": run, "ligand_filename": p["ligand_filename"], "shard": p["shard"],
            "exhaustiveness": exhaustiveness, "workers": workers,
            "vina_seed": vina_seed, "mode": mode, "force": force,
            "reference": reference,
        } for p in pockets]

        if reference:
            print("【参考配体标定】评的是晶体结构里的真实配体，对标论文 Table 2 "
                  "的 Reference 行。对上了就说明测试集、受体、对接协议都没问题。")
        print(f"run={run}  {len(jobs)} 个口袋  exhaustiveness={exhaustiveness}  "
              f"workers={workers}  vina_seed={vina_seed}"
              f"{'（0 = Vina 自己随机，和仓库一致）' if vina_seed == 0 else ''}\n")
        results = list(eval_pocket.map(jobs, order_outputs=True))
        bad = [r for r in results if r["status"] == "failed"]
        norec = [r for r in results if r["status"] == "no_receptor"]
        print(f"\n完成 {len(results) - len(bad) - len(norec)}/{len(results)} 个口袋")
        if norec:
            print(f"[跳过] {len(norec)} 个口袋没有完整受体 PDB，无法对接。"
                  f"用 `python -I run_download.py --only receptors` 补回来再重跑。")
        if bad:
            print(f"[失败] {[r['key'] for r in bad]}")

    report = aggregate.remote(run, counts, reference, ref_gate)

    # 相对量要求两行算在**同一批口袋**上。两边各自的可用口袋集合不一定相同
    # （同一个坏受体，对 100 个生成分子和对 1 个参考配体的表现可能不同），
    # 所以取交集后把两边都重算一遍，再相减。
    if not reference:
        try:
            ref_rep = aggregate.remote(run, counts, True, ref_gate)
            common = sorted(set(report.get("pockets_used", []))
                            & set(ref_rep.get("pockets_used", [])))
            if common and len(common) < max(len(report.get("pockets_used", [])),
                                            len(ref_rep.get("pockets_used", []))):
                print(f"[ref] 两行共有口袋 {len(common)} 个"
                      f"（生成 {len(report.get('pockets_used', []))}、"
                      f"参考 {len(ref_rep.get('pockets_used', []))}），按交集重算")
                report = aggregate.remote(run, counts, False, ref_gate, common)
                ref_rep = aggregate.remote(run, counts, True, ref_gate, common)
            if common:
                report["_ref_metrics"] = ref_rep["metrics"]
                report["_common_pockets"] = len(common)
        except Exception as e:
            print(f"[ref] 参考标定不可用，跳过相对量比较：{e}")

    print_table(report)

    local_dir = os.path.join(HERE, "results")
    os.makedirs(local_dir, exist_ok=True)
    local_path = os.path.join(local_dir, f"{run}{'_ref' if reference else ''}.json")
    with open(local_path, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n报告已存到 {local_path}")
    print(f"Volume 上的原始数据: modal volume ls molcraft-out {run}")
