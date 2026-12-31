"""Render the measured sessions in their original process boundaries. Never run them."""

import os
import shlex
from unittest.mock import patch

from corpus import HERE, load
from measure import CONFIG, profile_for

OVERRIDES = {
    "ep_tile": "B1_EP_TILE",
    "fi_tile_tokens": "B1_FI_TILE",
    "resident": "B1_SG_KEEP",
    "trim_before_decode": "B1_TRIM_DECODE",
}


def session(run):
    name = run["run"].split("_")[0]
    config = run["profile"]
    env = {
        variable: str(int(config[field]))
        for field, variable in OVERRIDES.items()
        if field in config and config[field] != CONFIG["profiles"][name].get(field)
    }
    with patch.dict(os.environ, env, clear=True):
        assert profile_for(name) == config, run["run"]
    completed = set(run["completed"])
    ordered = [j["id"] for j in CONFIG["jobs"] if j["id"] in completed]
    assert ordered == run["jobs"][: len(completed)] and len(ordered) == len(completed)
    assert run["idle"] and run["cards"] == list(range(config["n"]))
    flags = [f"{k}={v}" for k, v in env.items()]
    return shlex.join([*flags, "python3", "-u", "run.py", name, "--only", *ordered])


def render():
    runs = sorted(
        (
            r
            for f in (HERE / "runs").glob("*.json")
            if not f.name.endswith(".env.json") and (r := load(f))["completed"]
        ),
        key=lambda r: r["started"],
    )
    ids = [k for r in runs for k in r["completed"]]
    assert len(ids) == len(set(ids))
    assert set(ids) == {p.stem for p in (HERE / "raw").glob("*.json")}
    blocks = [
        "## 按实测进程复现",
        (
            f"以下 {len(runs)} 个进程组覆盖 {len(ids)} 条单副本成功记录。每行独立启动，"
            "按原进程的顺序保留计时请求，包含配对预热；末尾失败请求和纯失败进程不重放。"
            "先按 [环境与准备](README.md) 设置全新的 WORK、OUT。每一节只在已登记、复读并实机核验空闲的卡上运行。"
            "驱动缓存、JIT 和故障前后的历史状态不能由命令恢复。"
        ),
    ]
    for n in (8, 4):
        devices = ",".join(map(str, range(n)))
        blocks.append(f"### {n} 卡 · 单副本")
        lines = [
            'test -n "$WORK" && test -n "$OUT" || exit 1',
            "unset " + " ".join(OVERRIDES.values()) + " B1_NATIVE B1_TILED B1_GATE",
            f"export CUDA_VISIBLE_DEVICES={devices} B1_RESERVED={devices}",
            "export MAGI2_DISABLE_QUACK=1 NCCL_NVLS_ENABLE=0 NCCL_ALGO='^NVLS' PYTORCH_ALLOC_CONF=expandable_segments:True",
        ]
        for run in runs:
            if run["profile"]["n"] != n:
                continue
            cmd = session(run)
            if len("\n".join(lines)) + len(cmd) > 1600:
                blocks.append("```bash\n" + "\n".join(lines) + "\n```")
                lines = []
            lines.append(cmd)
        blocks.append("```bash\n" + "\n".join(lines) + "\n```")
        if n == 8:
            blocks.extend(
                [
                    "### 8 卡 · 两个四卡副本",
                    "沿用本节八卡设置，使用未写入过双副本结果的 OUT。完成后核验空闲并释放不再使用的卡。",
                    "```bash\npython3 -u replicas.py\n```",
                ]
            )
    return "\n\n".join(blocks) + "\n"


if __name__ == "__main__":
    (HERE / "sessions.md").write_text(render())
