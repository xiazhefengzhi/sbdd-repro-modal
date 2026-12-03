"""阶段 1：在 Modal GPU 上用官方 checkpoint 采样，产物存到 Volume molcraft-out。

把 100 个测试口袋切成若干 shard，每个 shard 一个 GPU 容器并行跑，
每个容器只负责生成分子（不对接），输出 shard_XXX.pt。

幂等：某个 shard 的 .pt 已经在 Volume 上就跳过，加 --force 才重算。

用法：
  python -I run_sample.py --smoke                    # 2 个口袋 × 5 个分子，验证链路
  python -I run_sample.py                            # 论文规模：100 口袋 × 100 分子
  python -I run_sample.py --shards 20 --num-samples 100
  python -I run_sample.py --only 0,3                 # 只跑第 0 和第 3 个 shard
  python -I run_sample.py --steps 50 --run s50       # 换采样步数做消融

论文 5.3 节用的是 100 步（训练是 1000 步的 schedule），所以默认 --steps 100。
"""

import argparse
import json
import os
import subprocess
import sys

import modal

from modal_common import DATA_DIR, DATA_VOL, GPU, OUT_DIR, OUT_VOL, WORK, image

app = modal.App("molcraft-sample", image=image)


@app.function(
    volumes={DATA_DIR: DATA_VOL, OUT_DIR: OUT_VOL},
    gpu=GPU,
    cpu=4,
    memory=32768,
    timeout=86400,
    retries=modal.Retries(max_retries=2, initial_delay=10.0),
)
def sample(job):
    """一个 shard = 一段连续的测试口袋。"""
    out_path = f"{OUT_DIR}/{job['run']}/sample/shard_{job['shard']:03d}.pt"

    OUT_VOL.reload()
    if os.path.exists(out_path) and not job["force"]:
        print(f"[skip] shard {job['shard']} 已存在 -> {out_path}")
        return {"shard": job["shard"], "status": "exists", "out": out_path}

    cmd = [
        "python", "modal_scripts/sample_pockets.py",
        "--data_root", DATA_DIR,
        "--ckpt_path", f"{DATA_DIR}/checkpoints/last.ckpt",
        "--pocket_start", str(job["start"]),
        "--pocket_end", str(job["end"]),
        "--num_samples", str(job["num_samples"]),
        "--sample_steps", str(job["steps"]),
        "--eval_batch_size", str(job["eval_bs"]),
        "--sample_num_atoms", job["sample_num_atoms"],
        "--source", job["source"],
        "--out", out_path,
    ]
    if job["force_ema"]:
        cmd.append("--force_ema")
    print("[cmd]", " ".join(cmd))
    code = subprocess.run(cmd, cwd=WORK).returncode
    OUT_VOL.commit()

    if code != 0:
        # 被信号打断（抢占 / OOM）才值得让 Modal 重试；程序自己报错重试也没用
        if code < 0 or code == 137:
            raise RuntimeError(f"shard {job['shard']} 被信号中断（{code}），交给 Modal 重试")
        return {"shard": job["shard"], "status": "failed", "code": code}

    meta = {}
    meta_path = out_path + ".meta.json"
    if os.path.exists(meta_path):
        meta = json.load(open(meta_path))
    return {"shard": job["shard"], "status": "ok", "out": out_path, "meta": meta}


@app.local_entrypoint()
def main(
    run: str = "",
    pockets: int = 100,
    num_samples: int = 100,
    steps: int = 100,
    shards: int = 10,
    eval_bs: int = 0,
    sample_num_atoms: str = "ref",
    source: str = "test_set",
    force_ema: bool = False,
    only: str = "",
    force: bool = False,
    smoke: bool = False,
):
    if smoke:
        run = run or "smoke"
        pockets, num_samples, shards = 2, 5, 1

    # 两条权重臂的产物不能混在同一个 run 下
    run = run or f"official_s{steps}_n{num_samples}" + ("_ema" if force_ema else "")
    # 一个 batch 里放几个口袋。默认让一个 batch 装完整个 shard，但最多 10 个，
    # 免得 A10G 显存爆（yaml 里写死的 100 是一次把 100 个口袋全塞进去）
    per_shard = max(1, -(-pockets // shards))
    eval_bs = eval_bs or min(10, per_shard)

    jobs = []
    for i in range(shards):
        start = i * per_shard
        end = min(pockets, start + per_shard)
        if start >= end:
            break
        jobs.append({
            "run": run, "shard": i, "start": start, "end": end,
            "num_samples": num_samples, "steps": steps,
            "eval_bs": eval_bs, "sample_num_atoms": sample_num_atoms,
            "source": source, "force_ema": force_ema, "force": force,
        })

    if only:
        want = {int(x) for x in only.split(",") if x.strip()}
        jobs = [j for j in jobs if j["shard"] in want]
        if not jobs:
            sys.exit(f"--only {only} 没匹配到任何 shard（一共 {shards} 个）")

    print(f"run={run}  GPU={GPU}  口袋 0–{pockets}  每口袋 {num_samples} 个分子  "
          f"{steps} 步  {len(jobs)} 个 shard  eval_batch_size={eval_bs}")
    print(f"原子数来源：--sample_num_atoms {sample_num_atoms}"
          f"（ref = 用参考配体的原子数，这是仓库 make evaluate 的默认行为）")
    print(f"权重：{'EMA（--force-ema）' if force_ema else '原始权重，和仓库 make evaluate 一致'}\n")

    results = list(sample.map(jobs, order_outputs=True))

    ok = [r for r in results if r["status"] in ("ok", "exists")]
    bad = [r for r in results if r["status"] == "failed"]
    print("\n=== 采样结果 ===")
    for r in sorted(results, key=lambda x: x["shard"]):
        meta = r.get("meta") or {}
        extra = ""
        if meta:
            extra = (f"  口袋[{meta.get('pocket_start')},{meta.get('pocket_end')})"
                     f"  {meta.get('elapsed_s')}s  ema={meta.get('ema_ready')}")
        print(f"  shard {r['shard']:3d}  {r['status']:8s}{extra}")

    metas = [r.get("meta") or {} for r in results]
    if force_ema and any(m.get("ema_ready") is False for m in metas if m):
        print("\n[警告] 要求了 --force-ema，但有 shard 的 ema_ready=False，EMA 没生效")

    if bad:
        sys.exit(f"\n{len(bad)} 个 shard 失败：{[r['shard'] for r in bad]}，日志见上面")

    print(f"\n{len(ok)} 个 shard 就位。下一步：python -I run_eval.py --run {run} --smoke"
          if smoke else f"\n{len(ok)} 个 shard 就位。下一步：python -I run_eval.py --run {run}")
