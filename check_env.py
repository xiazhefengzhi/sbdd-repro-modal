"""先把镜像构建出来并逐项验证，再跑真任务。

依赖链很深（torch + PyG + openbabel + vina + meeko + AutoDockTools + posecheck
+ reduce），任何一环缺了，后面都会在"跑了半小时才报错"的地方炸。这里一次性
全部点一遍，顺便把仓库自己的模块 import 一遍。

用法：
  python -I check_env.py            # CPU 容器，只验依赖
  python -I check_env.py --gpu      # 顺带验 GPU 和 torch-scatter 的 CUDA 扩展
"""

import sys

import modal

from modal_common import DATA_DIR, DATA_VOL, GPU, WORK, image

app = modal.App("molcraft-checkenv", image=image)

CHECKS = r'''
import importlib, os, shutil, subprocess, sys, traceback
ok, bad = [], []

def chk(label, fn):
    try:
        v = fn()
        ok.append(f"{label}: {v}")
    except Exception as e:
        bad.append(f"{label}: {type(e).__name__}: {e}")

chk("python", lambda: sys.version.split()[0])
chk("numpy", lambda: __import__("numpy").__version__)
chk("scipy", lambda: __import__("scipy").__version__)
chk("torch", lambda: __import__("torch").__version__)
chk("torch_scatter", lambda: __import__("torch_scatter").__version__)
chk("torch_geometric", lambda: __import__("torch_geometric").__version__)
chk("pytorch_lightning", lambda: __import__("pytorch_lightning").__version__)
chk("rdkit", lambda: __import__("rdkit").__version__)
chk("lmdb", lambda: __import__("lmdb").__version__)
chk("overrides", lambda: __import__("overrides").overrides.__name__)  # 这个包没有 __version__
chk("spyrmsd", lambda: __import__("spyrmsd").__version__)
chk("torchdiffeq", lambda: __import__("torchdiffeq").__name__)
chk("imageio", lambda: __import__("imageio").__version__)

# openbabel 的 python 绑定：numpy 被升到 2.x 时这里最先炸
chk("openbabel.pybel", lambda: __import__("openbabel.pybel", fromlist=["pybel"]).__name__)
chk("vina", lambda: __import__("vina").__version__ if hasattr(__import__("vina"), "__version__") else "imported")
chk("meeko", lambda: __import__("meeko").__version__ if hasattr(__import__("meeko"), "__version__") else "imported")
chk("AutoDockTools", lambda: os.path.dirname(__import__("AutoDockTools").__path__[0]))
chk("posecheck", lambda: __import__("posecheck").PoseCheck.__name__)

# 把 core/ 和 test/ 里用到的第三方包一次点完（扫 import 得到的清单），
# 免得每次都靠跑真任务来发现少了哪个
for _m in ["wandb", "easydict", "fire", "pebble", "absl", "sklearn", "yaml",
           "py3Dmol", "matplotlib", "pandas", "seaborn", "tqdm", "pytz"]:
    chk(_m, (lambda m: (lambda: __import__(m).__name__))(_m))

# 两个外部可执行文件
chk("pdb2pqr30", lambda: shutil.which("pdb2pqr30") or (_ for _ in ()).throw(RuntimeError("不在 PATH 上")))
chk("reduce", lambda: shutil.which("reduce") or (_ for _ in ()).throw(RuntimeError("不在 PATH 上")))
chk("prepare_receptor4.py", lambda: (
    os.path.join(__import__("AutoDockTools").__path__[0], "Utilities24/prepare_receptor4.py")
    if os.path.exists(os.path.join(__import__("AutoDockTools").__path__[0], "Utilities24/prepare_receptor4.py"))
    else (_ for _ in ()).throw(RuntimeError("脚本不存在"))))

# 仓库自己的模块
sys.path.insert(0, os.environ.get("WORKDIR", "/workspace/MolCRAFT"))
os.chdir(os.environ.get("WORKDIR", "/workspace/MolCRAFT"))
chk("core.models.sbdd_train_loop", lambda: __import__("core.models.sbdd_train_loop", fromlist=["SBDDTrainLoop"]).SBDDTrainLoop.__name__)
chk("core.evaluation.docking_vina", lambda: __import__("core.evaluation.docking_vina", fromlist=["VinaDockingTask"]).VinaDockingTask.__name__)
chk("core.evaluation.metrics", lambda: __import__("core.evaluation.metrics", fromlist=["CondMolGenMetric"]).CondMolGenMetric.__name__)
chk("core.callbacks.basic", lambda: __import__("core.callbacks.basic", fromlist=["EMACallback"]).EMACallback.__name__)
chk("configs/default.yaml", lambda: "exists" if os.path.exists("configs/default.yaml") else (_ for _ in ()).throw(RuntimeError("缺文件")))
chk("modal_scripts", lambda: sorted(os.listdir("modal_scripts")))

if os.environ.get("CHECK_GPU") == "1":
    import torch
    chk("cuda.is_available", lambda: torch.cuda.is_available())
    chk("cuda.device", lambda: torch.cuda.get_device_name(0))
    def _scatter():
        import torch
        from torch_scatter import scatter_sum
        x = torch.ones(6, 3, device="cuda")
        idx = torch.tensor([0,0,1,1,2,2], device="cuda")
        return tuple(scatter_sum(x, idx, dim=0).sum(-1).tolist())
    chk("torch_scatter on cuda", _scatter)

    # 真的调一次 knn_graph：模型 config 是 cutoff_mode=knn，少了 torch-cluster
    # 会在采样第一次 forward 时才炸，自检必须覆盖到
    def _knn():
        import torch
        from torch_geometric.nn import knn_graph
        x = torch.randn(40, 3, device="cuda")
        b = torch.zeros(40, dtype=torch.long, device="cuda")
        return tuple(knn_graph(x, k=8, batch=b, flow="source_to_target").shape)
    chk("knn_graph on cuda (torch-cluster)", _knn)

print("\n=== OK ===")
for line in ok:
    print("  " + line)
if bad:
    print("\n=== 失败 ===")
    for line in bad:
        print("  " + line)
print(f"\n{len(ok)} 项通过, {len(bad)} 项失败")
sys.exit(1 if bad else 0)
'''


def _run():
    import os
    import subprocess

    env = dict(os.environ, WORKDIR=WORK)
    r = subprocess.run([sys.executable, "-c", CHECKS], cwd=WORK, env=env)
    return r.returncode


@app.function(volumes={DATA_DIR: DATA_VOL}, cpu=2, memory=8192, timeout=3600)
def check_cpu():
    return _run()


@app.function(volumes={DATA_DIR: DATA_VOL}, gpu=GPU, cpu=2, memory=8192, timeout=3600)
def check_gpu():
    import os

    os.environ["CHECK_GPU"] = "1"
    return _run()


@app.function(volumes={DATA_DIR: DATA_VOL}, cpu=2, memory=16384, timeout=1800)
def inspect_ckpt():
    """看官方 checkpoint 里到底有什么。

    EMACallback.on_load_checkpoint 要读 checkpoint['ema_state_dict'] 和
    ['_ema_state_dict_ready']。采样日志里 ema_ready=False 时用这个排查：
    是权重里没存，还是 Lightning 没调 on_load_checkpoint。
    """
    import os

    import torch

    path = os.path.join(DATA_DIR, "checkpoints", "last.ckpt")
    ck = torch.load(path, map_location="cpu")
    print(f"顶层 key: {sorted(ck.keys())}")
    print(f"epoch={ck.get('epoch')}  global_step={ck.get('global_step')}")
    for k in ("ema_state_dict", "_ema_state_dict_ready"):
        if k in ck:
            v = ck[k]
            n = len(v) if hasattr(v, "__len__") else v
            print(f"  {k}: 有，{type(v).__name__}, 长度/值 = {n}")
        else:
            print(f"  {k}: 没有")
    sd = ck.get("state_dict", {})
    print(f"state_dict 参数数: {len(sd)}")
    cbs = ck.get("callbacks")
    if isinstance(cbs, dict):
        print(f"callbacks 里的 key: {list(cbs.keys())}")

    # 如果两边都有，对比一下 EMA 权重和原始权重差多少 —— 差为 0 说明没意义
    if "ema_state_dict" in ck and sd:
        import numpy as np

        diffs = []
        for k, v in list(sd.items()):
            e = ck["ema_state_dict"].get(k)
            if e is not None and hasattr(v, "float") and v.dtype.is_floating_point:
                diffs.append(float((e.float() - v.float()).abs().mean()))
        if diffs:
            print(f"EMA vs raw 平均绝对差: mean={np.mean(diffs):.3e} max={np.max(diffs):.3e}")
    return {"keys": sorted(ck.keys()), "has_ema": "ema_state_dict" in ck,
            "ready_flag": ck.get("_ema_state_dict_ready")}


@app.local_entrypoint()
def main(gpu: bool = False, ckpt: bool = False):
    if ckpt:
        inspect_ckpt.remote()
        return
    code = check_gpu.remote() if gpu else check_cpu.remote()
    if code:
        sys.exit("环境检查有失败项，见上面的日志")
    print("环境检查全部通过")
