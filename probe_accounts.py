"""探测哪些 Modal 账号真的能跑函数。

`modal app list` / `volume ls` 在被停用的 workspace 上**照样能读**，所以列目录
测不出健康度 —— 被停用的账号就是这样：能列 Volume，但一提交函数就
`ConflictError: workspace ... is disabled`。只有真跑一次函数才算验证。

用法：
  MODAL_PROFILE=<profile> python -I probe_accounts.py
  ./probe_accounts.sh            # 遍历 ~/.modal.toml 里所有 profile
"""

import modal

app = modal.App("molcraft-probe")
image = modal.Image.debian_slim(python_version="3.11")


@app.function(image=image, cpu=1, memory=512, timeout=120)
def ping():
    import platform
    import socket

    return {"host": socket.gethostname(), "py": platform.python_version()}


@app.local_entrypoint()
def main():
    print("OK", ping.remote())
