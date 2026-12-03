"""阶段 0：把测试集和官方 checkpoint 下到 Volume molcraft-data。

## 为什么不是按仓库 README 走

仓库 scripts.mk 里写死的四个 Google Drive 文件 ID，**现在有三个是 404**
（2026-12 实测，`curl` 直接返回 Error 404，不是配额问题）：

    1jjJzc8Ur5igaYwRhWOJbdMxdbJCsA-YB  ...pocket10_processed_final.lmdb   404
    1WMo-i38KG1ZZSt6A5tTV7G7GzzbSGmXc  crossdocked_pocket10_pose_split.pt 404
    17jLiXNWY6EpfZhQgtGu_6reXJ1nuK439  test_set.zip                       404
    1a1laBFYRNqaMpcS3Id0L0R6XoLEk4gDG  last.ckpt                          还活着

TargetDiff 那个共享文件夹（1j21cc7-...）现在也列不出内容了。

## 换的路线：不要 lmdb

那个 3.78 GB 的 lmdb 其实只是把 `test_set/` 里的文件预处理了一遍。
`PocketLigandPairDataset._process` 做的事就是：

    pocket_dict = PDBProtein(<...>_pocket10.pdb).to_dict_atom()
    ligand_dict = parse_sdf_file(<...>.sdf)
    ProteinLigandData.from_protein_ligand_dicts(...)

而 `*_pocket10.pdb` 和 `*.sdf` 都在 test_set 里现成放着。所以只要拿到
test_set，就能在内存里现搭出和 lmdb 完全同一条 featurization 路径
（见 scripts/sample_pockets.py 的 TestSetDataset）。

test_set 从 HuggingFace 的 `THU-ATOM/crossdocked` 取，里面 `crossdocked_test/`
就是 TargetDiff 的 test_set：93 个口袋目录、100 个参考配体 SDF、完整受体
`*_rec.pdb`（Vina 对接要用）、预裁好的 `*_pocket10.pdb`。一共只有 33 MB。

切分文件也不需要了：test_set 本身就是那 100 个测试口袋。

用法：
  python -I run_download.py                # 下测试集 + checkpoint
  python -I run_download.py --only ckpt
  python -I run_download.py --force
  python -I run_download.py --list-drive   # 重新列 Drive 文件夹（排查链接）
"""

import os
import subprocess
import sys

import modal

from modal_common import DATA_DIR, DATA_VOL, TRAIN_DIR, TRAIN_VOL

app = modal.App("molcraft-download")

image = (
    modal.Image.debian_slim(python_version="3.11")
    # curl 和 ca-certificates 都得显式装：debian_slim 里两个都没有。
    # 少了 curl，`curl | tar` 管道变成空输入；装了 curl 但少了根证书，
    # 会是 `curl: (60) SSL certificate problem`——两种情况 tar 都只报一句
    # "Child returned status 1"，看不出真正原因。
    .apt_install("unzip", "curl", "ca-certificates", "tar", "gzip")
    .pip_install("gdown==5.2.0", "huggingface_hub==0.26.2")
    .pip_install("torch==2.5.1", index_url="https://download.pytorch.org/whl/cpu")
    .add_local_python_source("modal_common")
)

# 官方权重，仓库 scripts.mk 里唯一还活着的 Drive 链接
CKPT_DRIVE_ID = "1a1laBFYRNqaMpcS3Id0L0R6XoLEk4gDG"

# test_set 的替代源
HF_REPO = "THU-ATOM/crossdocked"
HF_SUBDIR = "crossdocked_test"

# MolCRAFT / TargetDiff README 指的那个文件夹，留着排查用
DRIVE_FOLDER = "https://drive.google.com/drive/folders/1j21cc7-97TedKh_El5E34yI8o5ckI7eK"


@app.function(image=image, cpu=2, memory=8192, timeout=1800)
def list_folder(url=DRIVE_FOLDER):
    """列出 Drive 文件夹里的文件名和当前 ID（不下载）。链接失效时用来确认。"""
    import gdown

    try:
        items = gdown.download_folder(url=url, skip_download=True, quiet=False, remaining_ok=True)
    except Exception as e:
        print(f"列目录失败：{type(e).__name__}: {e}")
        return []
    out = []
    for it in items or []:
        fid = getattr(it, "id", None) or (it[0] if isinstance(it, (list, tuple)) else None)
        path = getattr(it, "path", None) or getattr(it, "local_path", None) or (
            it[1] if isinstance(it, (list, tuple)) and len(it) > 1 else str(it))
        out.append({"id": fid, "path": path})
        print(f"{fid}  {path}")
    return out


@app.function(image=image, volumes={DATA_DIR: DATA_VOL}, cpu=4, memory=16384, timeout=10800)
def get_ckpt(force=False):
    dest = os.path.join(DATA_DIR, "checkpoints", "last.ckpt")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest) and not force:
        print(f"[skip] checkpoint 已存在 ({os.path.getsize(dest)/1e6:.0f} MB)")
        return {"status": "exists", "bytes": os.path.getsize(dest)}

    url = f"https://drive.google.com/file/d/{CKPT_DRIVE_ID}/view?usp=share_link"
    print(f"[get ] checkpoint <- {url}")
    r = subprocess.run(["gdown", url, "--fuzzy", "-O", dest],
                       capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(dest):
        print((r.stdout + r.stderr)[-1500:])
        return {"status": "failed"}

    size = os.path.getsize(dest)
    DATA_VOL.commit()
    print(f"[ok  ] checkpoint {size/1e6:.0f} MB -> {dest}")

    # 顺便确认权重里有 EMA 权重 —— 没有的话采样会用非 EMA 权重，数字对不上
    import torch

    ck = torch.load(dest, map_location="cpu")
    has_ema = "ema_state_dict" in ck
    print(f"[check] ema_state_dict in ckpt: {has_ema}; "
          f"epoch={ck.get('epoch')}, global_step={ck.get('global_step')}")
    return {"status": "downloaded", "bytes": size, "has_ema": has_ema,
            "epoch": ck.get("epoch"), "global_step": ck.get("global_step")}


@app.function(image=image, volumes={DATA_DIR: DATA_VOL}, cpu=4, memory=16384, timeout=7200)
def get_test_set(force=False):
    """从 HuggingFace 取 100 个测试口袋，落到 /data/test_set。"""
    import glob
    import shutil

    from huggingface_hub import snapshot_download

    dest = os.path.join(DATA_DIR, "test_set")
    if os.path.isdir(dest) and not force:
        n = len(glob.glob(f"{dest}/*/*.sdf"))
        print(f"[skip] test_set 已存在，{n} 个参考配体")
        return {"status": "exists", "n_sdf": n}

    print(f"[get ] {HF_REPO}:{HF_SUBDIR}/ -> {dest}")
    local = snapshot_download(
        repo_id=HF_REPO, repo_type="dataset",
        allow_patterns=f"{HF_SUBDIR}/*",
        local_dir="/tmp/hf_crossdocked",
    )
    src = os.path.join(local, HF_SUBDIR)
    if not os.path.isdir(src):
        return {"status": "failed", "reason": f"{src} 不存在"}

    if os.path.isdir(dest):
        shutil.rmtree(dest)
    shutil.copytree(src, dest)
    DATA_VOL.commit()

    sdfs = sorted(glob.glob(f"{dest}/*/*.sdf"))
    pockets = [p for p in glob.glob(f"{dest}/*/*_pocket10.pdb")]
    recs = [p for p in glob.glob(f"{dest}/*/*_rec.pdb")]
    # 每个 SDF 都要有配对的 _pocket10.pdb（采样用）和 _rec.pdb（对接用）
    missing_pocket, missing_rec = [], []
    for s in sdfs:
        stem = s[:-4]
        if not os.path.exists(stem + "_pocket10.pdb"):
            missing_pocket.append(os.path.relpath(s, dest))
        rec = os.path.join(os.path.dirname(s), os.path.basename(s)[:10] + ".pdb")
        if not os.path.exists(rec):
            missing_rec.append(os.path.relpath(s, dest))

    report = {
        "status": "downloaded",
        "n_sdf": len(sdfs),
        "n_pocket10": len(pockets),
        "n_rec": len(recs),
        "n_dirs": len({os.path.dirname(s) for s in sdfs}),
        "missing_pocket10": missing_pocket[:10],
        "missing_rec": missing_rec[:10],
    }
    print(f"[ok  ] test_set: {report['n_sdf']} 个配体 / {report['n_dirs']} 个目录 / "
          f"{report['n_pocket10']} 个 pocket10 / {report['n_rec']} 个受体")
    if missing_pocket:
        print(f"[警告] {len(missing_pocket)} 个 SDF 没有配对的 _pocket10.pdb，例如 {missing_pocket[:3]}")
    if missing_rec:
        print(f"[警告] {len(missing_rec)} 个 SDF 没有配对的受体 PDB，例如 {missing_rec[:3]}")
    return report


CROSSDOCKED_TGZ = "https://bits.csb.pitt.edu/files/crossdock2020/v1.1/CrossDocked2020_v1.1.tgz"

# 训练数据的候选来源。官方 Drive 链接（1jjJzc8Ur...）已 404。
#   zenodo: SeFMol 的数据包，1.685 GB。原 lmdb 是 3.78 GB，gzip 压 2.2 倍合理，
#           有可能就是同一份 _processed_final.lmdb + 原始 split（最理想）
#   hf:     THU-ATOM/crossdocked 的 fullatom lmdb（3.83 GB，166,500 条）
#           + crossdocked_name2id.pt + split_by_name_10m.pt。
#           CBGBench 的 README 写明 TargetDiff 的 de novo 训练读的就是这份
#           fullatom lmdb，所以结构大概兼容，但 split 是按名字索引的，
#           得用 name2id 转成整数下标（仓库的 get_dataset 要整数）
ZENODO_SEFMOL = "https://zenodo.org/api/records/17790890"

# 仓库写死要找的文件名（configs/default.yaml 里的相对路径）
LMDB_NAME = "crossdocked_v1.1_rmsd1.0_pocket10_processed_final.lmdb"
SPLIT_NAME = "crossdocked_pocket10_pose_split.pt"


@app.function(
    image=image,
    volumes={DATA_DIR: DATA_VOL, TRAIN_DIR: TRAIN_VOL},
    cpu=8, memory=32768, timeout=14400,
)
def get_zenodo(force=False):
    """从 Zenodo 的 SeFMol 数据包里取出 TargetDiff 原版的三件套。

    这一个 1.685 GB 的包同时解决三个问题（都是官方 Drive 链接 404 造成的）：

      crossdocked_v1.1_rmsd1.0_pocket10_processed_final.lmdb
          训练数据，就是 404 的那个文件本身（3.78 GB，解压后）
      crossdocked_pocket10_pose_split.pt
          权威切分（整数下标，和上面那个 lmdb 配套）。有了它才能确认
          测试集到底是哪 100 个口袋
      test_set/   100 个 *_rec.pdb + 100 个 *_rec.pdbqt + 100 个 sdf
          TargetDiff 原版测试集，受体坐标系是对的，连 pdbqt 都预处理好了。
          用它替换 HuggingFace 那份 —— 后者一半的 *_rec.pdb 和 pocket10
          不在同一坐标系（diagnose.py 实测 45/90），Vina 分数全是 0。

    比从 Pitt 官方档流式读 46 GB 省 27 倍流量。
    """
    import glob
    import json as _json
    import shutil
    import subprocess
    import urllib.request

    with urllib.request.urlopen(ZENODO_SEFMOL, timeout=60) as r:
        rec = _json.load(r)
    tgt = {f["key"]: f for f in rec.get("files", [])}.get("data.tar.gz")
    if not tgt:
        return {"status": "no_data_tar"}
    url = tgt.get("links", {}).get("self") or tgt.get("links", {}).get("download")

    stage = "/tmp/zen"
    shutil.rmtree(stage, ignore_errors=True)
    os.makedirs(stage, exist_ok=True)

    # 只解需要的三样，跳过 molecule3D（那是 SeFMol 另一个实验用的）
    pats = " ".join([
        "'./data/test_set*'",
        f"'./data/{SPLIT_NAME}'",
        f"'./data/{LMDB_NAME}'",
    ])
    cmd = (f"set -o pipefail; curl -fsSL --retry 3 --max-time 7200 '{url}' | "
           f"tar -xz -C {stage} --wildcards --no-same-owner {pats}")
    print(f"[zenodo] 开始流式解包 {tgt['size']/1e9:.3f} GB")
    r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)
    print(f"[zenodo] tar 退出码 {r.returncode}")
    if r.returncode != 0:
        print("stderr:", r.stderr[-1500:])

    src = os.path.join(stage, "data")
    got = {
        "lmdb": os.path.join(src, LMDB_NAME),
        "split": os.path.join(src, SPLIT_NAME),
        "test_set": os.path.join(src, "test_set"),
    }
    for k, p in got.items():
        exists = os.path.exists(p)
        size = (os.path.getsize(p) if os.path.isfile(p)
                else sum(os.path.getsize(x) for x in glob.glob(f"{p}/**/*", recursive=True)
                         if os.path.isfile(x)) if exists else 0)
        print(f"[zenodo] {k}: {'有' if exists else '没有'} {size/1e9:.3f} GB")
    if not all(os.path.exists(p) for p in got.values()):
        return {"status": "incomplete", "got": {k: os.path.exists(p) for k, p in got.items()}}

    # ---- 写到两个 Volume ----
    report = {"status": "ok"}
    for base, vol, label in ((DATA_DIR, DATA_VOL, "molcraft-data"),
                             (TRAIN_DIR, TRAIN_VOL, "molcraft-train")):
        d = os.path.join(base, "data") if base == TRAIN_DIR else base
        os.makedirs(d, exist_ok=True)

        ts_dst = os.path.join(d, "test_set")
        if os.path.isdir(ts_dst):
            # HF 那份受体坐标系有问题，整个换掉而不是合并
            print(f"[{label}] 替换旧的 test_set（HF 那份受体坐标系不可靠）")
            shutil.rmtree(ts_dst)
        shutil.copytree(got["test_set"], ts_dst)

        for k in ("split", "lmdb"):
            dst = os.path.join(d, os.path.basename(got[k]))
            if os.path.exists(dst) and not force:
                print(f"[{label}] {os.path.basename(dst)} 已存在，跳过")
                continue
            shutil.copy2(got[k], dst)
        vol.commit()

        n_rec = len(glob.glob(f"{ts_dst}/*/*_rec.pdb"))
        n_sdf = len(glob.glob(f"{ts_dst}/*/*.sdf"))
        n_pk = len(glob.glob(f"{ts_dst}/*/*_pocket10.pdb"))
        print(f"[{label}] test_set: {n_sdf} sdf / {n_rec} 受体 / {n_pk} pocket10")
        report[label] = {"n_sdf": n_sdf, "n_rec": n_rec, "n_pocket10": n_pk}

    shutil.rmtree(stage, ignore_errors=True)
    return report


@app.function(
    image=image,
    volumes={DATA_DIR: DATA_VOL, TRAIN_DIR: TRAIN_VOL},
    cpu=4, memory=16384, timeout=14400,
)
def probe_train_source(source="zenodo"):
    """只看一眼候选来源里有什么，不解压、不落到最终位置。

    先确认文件对不对，再决定要不要花时间下全量 —— 训练数据这条路前面已经
    踩过两次死链，不想再盲下。
    """
    import subprocess

    if source == "zenodo":
        import json as _json
        import urllib.request

        with urllib.request.urlopen(ZENODO_SEFMOL, timeout=60) as r:
            rec = _json.load(r)
        files = {f["key"]: f for f in rec.get("files", [])}
        print(f"[zenodo] {rec.get('metadata', {}).get('title')}")
        for k, f in files.items():
            print(f"  {f['size']/1e9:7.3f} GB  {k}")
        tgt = files.get("data.tar.gz")
        if not tgt:
            return {"status": "no_data_tar"}
        url = tgt.get("links", {}).get("self") or tgt.get("links", {}).get("download")
        print(f"[zenodo] 列出 data.tar.gz 的内容（流式，不落盘）：{url}")
        # 不要 `| head -N`：head 关掉管道会让 curl 以 (23) Failure writing output
        # 中断，清单只拿到开头一截。先整份存成文本（清单本身很小），再分析。
        listing = "/tmp/zenodo_listing.txt"
        r = subprocess.run(
            ["bash", "-c",
             f"set -o pipefail; curl -fsSL --max-time 7200 '{url}' | tar -tz > {listing}"],
            capture_output=True, text=True,
        )
        if r.returncode != 0:
            print("stderr:", r.stderr[-800:])
        names = [l.strip() for l in open(listing)] if os.path.exists(listing) else []
        print(f"[zenodo] 条目总数 {len(names)}")

        import collections

        tops = collections.Counter(n.split("/")[1] for n in names if n.count("/") > 1)
        print(f"[zenodo] 顶层目录: {dict(tops.most_common(10))}")
        # 训练要的就是 lmdb + split；受体要的是 test_set 下的 *_rec.pdb
        key = [n for n in names if n.endswith(".lmdb") or n.endswith(".pt")
               or "split" in n or "name2id" in n or n.endswith(".lmdb/data.mdb")]
        print(f"[zenodo] lmdb / .pt / split 相关条目 {len(key)} 个：")
        for n in key[:25]:
            print(f"    {n}")
        n_rec = sum(1 for n in names if n.endswith("_rec.pdb"))
        n_sdf = sum(1 for n in names if n.endswith(".sdf"))
        n_pdbqt = sum(1 for n in names if n.endswith("_rec.pdbqt"))
        print(f"[zenodo] test_set 相关: {n_rec} 个 *_rec.pdb, {n_pdbqt} 个 *_rec.pdbqt, {n_sdf} 个 sdf")
        return {"status": "listed", "n_entries": len(names), "key_entries": key[:40],
                "n_rec_pdb": n_rec, "n_rec_pdbqt": n_pdbqt, "n_sdf": n_sdf,
                "url": url, "size": tgt["size"]}

    if source == "hf":
        from huggingface_hub import HfApi

        api = HfApi()
        info = api.repo_info(HF_REPO, repo_type="dataset", files_metadata=True)
        for s in info.siblings:
            if s.rfilename.startswith("pl/") or "/" not in s.rfilename:
                sz = (s.size or 0) / 1e9
                print(f"  {sz:7.3f} GB  {s.rfilename}")
        return {"status": "listed"}

    return {"status": "unknown_source"}


@app.function(image=image, volumes={DATA_DIR: DATA_VOL}, cpu=4, memory=8192, timeout=21600)
def recover_receptors(mode="all"):
    """从官方 CrossDocked2020 档里取对接用的完整受体 PDB。

    为什么非得去官方档拿（而不是用 HF 镜像里现成的，也不是从 RCSB 下）：

      1. HF 镜像 `crossdocked_test/` 里的 `*_rec.pdb`，**有一半和同目录的
         `*_pocket10.pdb` 不在同一个坐标系**（diagnose.py 实测 45/90，
         最近原子距离最大到 100 Å）。CrossDocked 会把同一口袋内的结构对齐到
         统一参考系，镜像放的显然是未对齐的那份。拿它对接，Vina 盒子里
         一个受体原子都没有，分数只能是 0、clash 也是 0。
      2. 参考配体 SDF 和 pocket10 是自洽的（生成分子质心距参考配体中位数
         0.77 Å），所以对不上的是 `_rec.pdb` 那一方。
      3. 从 RCSB 下原始 PDB 也不行：那是原始坐标系，同样对不上 CrossDocked
         的对齐系。只有官方档里的 `_rec.pdb` 与 pocket10 同源 —— TargetDiff 的
         extract_pockets.py 就是从它上面裁出 pocket10 的。

    mode="all"（默认）取测试集用到的全部受体，整个测试集就用同一个权威来源，
    不会出现"一半镜像、一半官方档"的不一致；mode="missing" 只补缺的。

    档子 46 GB，用 `curl | tar -xz` 管道流式解，不落盘（本机只有 10 GB 盘），
    磁盘占用约等于 0，代价是要把 46 GB 读一遍（tar 流不能 seek）。
    """
    import glob
    import os
    import shutil

    DATA_VOL.reload()
    root = os.path.join(DATA_DIR, "test_set")

    needed = {}   # rec 文件名 -> [要放进去的口袋目录, ...]
    for sdf in sorted(glob.glob(f"{root}/*/*.sdf")):
        d = os.path.dirname(sdf)
        rec = os.path.basename(sdf)[:10] + ".pdb"
        if mode == "all" or not os.path.exists(os.path.join(d, rec)):
            needed.setdefault(rec, []).append(d)

    if not needed:
        print("[skip] 没有要取的受体")
        return {"status": "nothing_to_do", "n": 0}

    print(f"[need] 缺 {len(needed)} 个受体：{sorted(needed)}")
    stage = "/tmp/recover"
    shutil.rmtree(stage, ignore_errors=True)
    os.makedirs(stage, exist_ok=True)

    # 先确认 curl 在、根证书在、URL 真能下到字节。
    # 不要用 `curl ... | head` 这种写法做探针：管道会把 curl 的退出码吃掉。
    probe = subprocess.run(
        ["bash", "-c",
         f"command -v curl && curl -fsS -r 0-1023 -o /tmp/probe.bin -w '%{{http_code}} %{{size_download}}' "
         f"--max-time 120 {CROSSDOCKED_TGZ}"],
        capture_output=True, text=True,
    )
    print(f"[probe] rc={probe.returncode} out={probe.stdout.strip()!r} err={probe.stderr.strip()[:300]!r}")
    if probe.returncode != 0:
        return {"status": "failed",
                "reason": f"探针失败（curl 退出 {probe.returncode}）",
                "probe": (probe.stdout + probe.stderr)[-500:]}

    patterns = " ".join(f"'*/{r}'" for r in sorted(needed))
    # --no-anchored + --wildcards：按文件名匹配，不管在哪个口袋目录下
    cmd = (
        f"set -o pipefail; curl -fL --retry 3 --max-time 18000 {CROSSDOCKED_TGZ} | "
        f"tar -xz -C {stage} --wildcards --no-anchored --no-same-owner {patterns}"
    )
    print(f"[tar ] 开始流式解包（要读 46 GB，耐心等）")
    r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)
    # tar 提前退出会报 13（SIGPIPE），只要文件拿到了就不算失败
    found = glob.glob(f"{stage}/**/*.pdb", recursive=True)
    print(f"[tar ] 退出码 {r.returncode}，解出 {len(found)} 个文件")
    if r.returncode != 0 and not found:
        print((r.stdout + r.stderr)[-2000:])
        return {"status": "failed", "code": r.returncode}

    by_name = {}
    for p in found:
        by_name.setdefault(os.path.basename(p), p)

    copied, still_missing = [], []
    for rec, dirs in needed.items():
        src = by_name.get(rec)
        if not src:
            still_missing.append(rec)
            continue
        for d in dirs:
            shutil.copy2(src, os.path.join(d, rec))
            copied.append(os.path.join(os.path.basename(d), rec))
    DATA_VOL.commit()
    shutil.rmtree(stage, ignore_errors=True)

    print(f"[ok  ] 写入 {len(copied)} 个受体")
    if still_missing:
        print(f"[警告] 档里也没找到：{still_missing}")

    # 自校验：受体必须和同目录的 pocket10 在同一坐标系，否则这趟白跑。
    # 判据是"受体里有原子紧贴 pocket10"，而不是质心距离（大蛋白质心没意义）。
    import numpy as np

    def coords(p):
        xs = []
        with open(p) as f:
            for ln in f:
                if ln.startswith(("ATOM", "HETATM")) and len(ln) >= 54:
                    try:
                        xs.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
                    except ValueError:
                        pass
        return np.asarray(xs, dtype="float64")

    n_sdf, n_have, n_frame_ok, bad_frame = 0, 0, 0, []
    for s in sorted(glob.glob(f"{root}/*/*.sdf")):
        n_sdf += 1
        rec_p = os.path.join(os.path.dirname(s), os.path.basename(s)[:10] + ".pdb")
        pk_p = s[:-4] + "_pocket10.pdb"
        if not (os.path.exists(rec_p) and os.path.exists(pk_p)):
            continue
        n_have += 1
        rc, pk = coords(rec_p), coords(pk_p)
        if rc.size == 0 or pk.size == 0:
            continue
        # pocket10 的原子应当就是受体原子的子集，取 pocket10 质心附近最小距离
        c = pk.mean(0)
        dmin = float(np.sqrt(((rc - c) ** 2).sum(-1)).min())
        if dmin < 12.0:
            n_frame_ok += 1
        else:
            bad_frame.append(os.path.relpath(s, root))

    print(f"[check] {n_have}/{n_sdf} 个口袋有受体；其中坐标系吻合 {n_frame_ok}/{n_have}")
    if bad_frame:
        print(f"[警告] 仍有 {len(bad_frame)} 个坐标系不吻合：{bad_frame[:5]}")
    return {"status": "ok", "n_copied": len(copied), "still_missing": still_missing,
            "n_have": n_have, "n_total": n_sdf, "n_frame_ok": n_frame_ok,
            "bad_frame": bad_frame}


@app.local_entrypoint()
def main(only: str = "", force: bool = False, list_drive: bool = False,
         rec_mode: str = "all", probe: str = ""):
    if probe:
        probe_train_source.remote(probe)
        return

    if list_drive:
        items = list_folder.remote()
        print(f"\n共 {len(items)} 个条目。")
        return

    names = [n.strip() for n in only.split(",") if n.strip()] if only else ["zenodo", "ckpt"]
    unknown = [n for n in names if n not in ("test_set", "ckpt", "receptors", "zenodo")]
    if unknown:
        sys.exit(f"未知的名字 {unknown}，可选：zenodo, ckpt, test_set, receptors")

    out = {}
    if "zenodo" in names:
        out["zenodo"] = get_zenodo.remote(force)
        print("\n=== Zenodo 三件套 ===")
        for k, v in out["zenodo"].items():
            print(f"  {k}: {v}")
        names = [n for n in names if n != "zenodo"]

    calls = []
    if "test_set" in names:
        calls.append(("test_set", get_test_set.spawn(force)))
    if "ckpt" in names:
        calls.append(("ckpt", get_ckpt.spawn(force)))
    for name, handle in calls:
        out[name] = handle.get()

    # 补受体要读 46 GB，放在最后单独跑
    if "receptors" in names:
        out["receptors"] = recover_receptors.remote(rec_mode)

    print("\n=== 下载结果 ===")
    failed = []
    for name, info in out.items():
        if info.get("status") == "failed":
            failed.append(name)
            print(f"  {name:10s} 失败 {info.get('reason','')}")
        else:
            print(f"  {name:10s} {info['status']}")
    if "test_set" in out and out["test_set"].get("n_sdf") is not None:
        n = out["test_set"]["n_sdf"]
        print(f"  测试口袋 {n} 个（论文是 100）")
        if n != 100:
            print("  [警告] 不等于 100，复现结果和论文不可直接对比")
    if "ckpt" in out and out["ckpt"].get("has_ema") is not None:
        print(f"  checkpoint 含 ema_state_dict: {out['ckpt']['has_ema']}")
    if "receptors" in out:
        r = out["receptors"]
        print(f"  受体：写入 {r.get('n_copied')} 个，"
              f"{r.get('n_have')}/{r.get('n_total')} 个口袋有受体，"
              f"坐标系吻合 {r.get('n_frame_ok')}/{r.get('n_have')}")
        if r.get("bad_frame"):
            print(f"  [警告] {len(r['bad_frame'])} 个口袋坐标系仍不吻合，"
                  f"这些口袋的 Vina 分数会是 0，不能计入结果")

    if failed:
        sys.exit(f"\n{failed} 没下成功，日志见上面。")
    print("\n数据就位。下一步：python -I check_env.py && python -I run_sample.py --smoke")
