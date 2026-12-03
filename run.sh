#!/usr/bin/env bash
# MolCRAFT 复现的总驱动。每一步都是幂等的，断在哪里重跑哪里。
#
#   ./run.sh setup       数据 + 权重 + 环境自检
#   ./run.sh smoke       2 个口袋 × 5 个分子，验证整条链路
#   ./run.sh full        论文规模：100 口袋 × 100 分子
#   ./run.sh ema         同上，但用 EMA 权重（对照臂，见 README）
#   ./run.sh table       不重算，只重新汇总打表
#   ./run.sh all         setup -> smoke -> full
#
# 覆盖项：MOLCRAFT_PROFILE（Modal profile，默认用当前激活的）
#         MOLCRAFT_SRC（MolCRAFT 官方源码 clone 的路径，必填）
#         PYTHON（python 解释器，默认 python）
#         MOLCRAFT_GPU（默认 A10G）
set -euo pipefail

cd "$(dirname "$0")"
PY="${PYTHON:-python}"
[ -n "${MOLCRAFT_PROFILE:-}" ] && export MODAL_PROFILE="$MOLCRAFT_PROFILE"
export MODAL_DISABLE_API_PROXY=1   # 本地 HTTP(S)_PROXY 会打断 Modal 的 gRPC

RUN_FULL="official_s100_n100"
RUN_EMA="official_s100_n100_ema"

step() { echo; echo "=== $* ==="; }

case "${1:-all}" in
  setup)
    step "数据和权重"
    $PY -I run_download.py
    step "补上缺失的对接受体（要流式读 46 GB，慢）"
    $PY -I run_download.py --only receptors || echo "[warn] 受体没补全，后面按实际口袋数算"
    step "环境自检"
    $PY -I check_env.py --gpu
    ;;
  smoke)
    step "冒烟：采样"
    $PY -I run_sample.py --smoke
    step "冒烟：对接 + 评估"
    $PY -I run_eval.py --run smoke --smoke
    ;;
  full)
    step "采样 ($RUN_FULL)"
    $PY -I run_sample.py
    step "对接 + 评估 ($RUN_FULL)"
    $PY -I run_eval.py --run "$RUN_FULL"
    ;;
  ema)
    step "采样，EMA 权重 ($RUN_EMA)"
    $PY -I run_sample.py --force-ema
    step "对接 + 评估 ($RUN_EMA)"
    $PY -I run_eval.py --run "$RUN_EMA"
    ;;
  table)
    $PY -I run_eval.py --run "${2:-$RUN_FULL}" --table-only
    ;;
  all)
    "$0" setup
    "$0" smoke
    "$0" full
    ;;
  *)
    sed -n '2,18p' "$0"
    exit 1
    ;;
esac
