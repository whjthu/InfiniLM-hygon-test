"""Build the domain-model launch ledger from reviewed job catalogues and receipts."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import shlex


STATES = {
    "READY": "可立即提交", "RUNNING": "训练中", "SUBMITTED": "已提交", "DATA_NEEDED": "缺生产数据",
    "RUNTIME_NEEDED": "入口待验证", "PROBE_ONLY": "仅试训可用", "EFFECT_PENDING": "待盲评", "DELIVERED": "已交付",
    "PREPARING": "准备中", "RECHECK": "待复核",
}
FIELDS = ("id", "model", "title", "artifact", "method", "data", "budget", "quality_gate", "status", "data_request")
ROOT = Path(__file__).resolve().parents[1]


def load_jobs(files):
    seen = set()
    ready_slots = set()
    jobs = []
    for path in files:
        report = json.loads(path.read_bytes())
        rows = report.get("jobs", report.get("items"))
        if not isinstance(rows, list):
            raise ValueError(f"{path.name} has no job catalogue")
        for job in rows:
            if not all(field in job for field in FIELDS) or job["id"] in seen:
                raise ValueError(f"Missing fields or duplicate goal in {path.name}: {job.get('id')}")
            status = job["status"]
            if status["state"] not in STATES:
                raise ValueError(f"Unknown state for {job['id']}")
            if status["state"] == "READY":
                if isinstance(status.get("ready_receipt"), str):
                    status["ready_receipt"] = resolve_receipt(status["ready_receipt"])
                verify_receipt(job)
                receipt = status["ready_receipt"]
                slots = {(receipt["parent"], node) for node in receipt["nodes"]}
                if ready_slots & slots:
                    raise ValueError(f"{job['id']} shares nodes with another READY job")
                ready_slots.update(slots)
            seen.add(job["id"])
            jobs.append(job)
    return jobs


def referenced_bytes(relative):
    path = (ROOT / relative).resolve(strict=True)
    if Path(relative).is_absolute() or not path.is_relative_to(ROOT):
        raise ValueError("Evidence must be inside this repository")
    return path.read_bytes()


def resolve_receipt(relative):
    source = json.loads(referenced_bytes(relative))
    if source.get("schema") != "bw1000.training.qwen-textocr-grid-ready.v1":
        raise ValueError("Unknown independent admission receipt schema")
    preflight = source["zero_dcu_preflight"]
    launch = source["launch"]
    check_step = str(preflight["step"])
    if (source["state"] != "READY" or source["training_gpu_submitted"] is not False or preflight["actual_gres"] != 0
        or not any(line.split("|")[:3] == [check_step, "COMPLETED", "0:0"] for line in preflight["terminal_accounting"])):
        raise ValueError("Independent admission has no completed preflight or training is already submitted")
    runtime = source["host_and_runtime"]["fresh_launch"]
    prepared = source["prepare"]
    if runtime["rows"] != prepared["rows"] or runtime["data_manifest_sha256"] != prepared["manifest_sha256"]:
        raise ValueError("Independent preflight changed the data identity")
    return dict(id=source["candidate"], observed_at=source["observed_utc"], command=launch,
                dataset_sha256=prepared["manifest_sha256"], preflight_sha256=preflight["receipt_sha256"],
                plan_sha256=sha256(referenced_bytes(source["claim"])).hexdigest(),
                rows={**prepared["rows"], "test": prepared["blind_images"]}, parent=runtime["parent"],
                nodes=runtime["nodes"], steps=int(launch[launch.index("--steps") + 1]), cards=source["dcu"],
                evidence_path=relative, test_unit="张盲测图")


def verify_receipt(job):
    status = job["status"]
    receipt = status.get("ready_receipt") or {}
    command = status.get("command")
    if (
        status.get("slurm_step") is not None or not isinstance(command, list) or not command
        or any(not isinstance(arg, str) or not arg or "$" in arg or "<" in arg or ">" in arg for arg in command)
        or not isinstance(receipt, dict) or not receipt.get("observed_at") or receipt.get("id") != job["id"]
        or receipt.get("command") != command or ("rows" in job["data"] and receipt.get("rows") != job["data"]["rows"])
        or set(receipt.get("rows", {})) != {"train", "dev", "test"}
        or any(type(count) is not int or count <= 0 for count in receipt["rows"].values())
        or any(not re.fullmatch(r"[0-9a-f]{64}", receipt.get(field, ""))
               for field in ("dataset_sha256", "preflight_sha256", "plan_sha256"))
        or len(set(receipt.get("nodes", []))) != job["budget"].get("nodes")
        or receipt.get("cards") != job["budget"].get("cards")
        or receipt.get("steps") != job["budget"].get("initial_updates")
    ):
        raise ValueError(f"{job['id']} is marked READY without a matching launch-ready receipt")


def cell(value):
    return str(value).replace("|", "\\|").replace("\n", " ")


def budget(job):
    plan = job["budget"]
    resources = plan.get("cards", plan.get("initial_cards"))
    updates = plan.get("initial_updates", plan.get("planned_first_updates"))
    samples = plan.get("effective_batch", plan.get("global_batch"))
    parts = [f"{resources} 卡" if resources else "", f"{updates} 步" if updates else "", f"全局 batch {samples}" if samples else ""]
    return " · ".join(part for part in parts if part) or "见详情"


def objective(job):
    artifact = job["artifact"]
    return artifact.get("product", artifact.get("type", "见原始配方")) if isinstance(artifact, dict) else artifact


def render(jobs):
    counts = Counter(job["status"]["state"] for job in jobs)
    versions = len({job["model"] for job in jobs})
    active = counts["RUNNING"] + counts["SUBMITTED"]
    out = ["# 领域模型长训队列", "", f"共 **{len(jobs)} 个目标、{versions} 个底座**。本轮有 **{counts['READY']} 项可立即提交**、"
           f"{active} 项已提交或运行、{counts['DATA_NEEDED']} 项缺生产数据。立即提交目标为 20 项，尚差 {max(0, 20-counts['READY'])} 项。", "",
           "可立即提交项有目标机预检回执、训练和盲测数据清单、实际启动参数及核对时的节点。现有运行、仅试训和仅评测分别记录。", "",
           "| 编号 | 模型和目标 | 当前状态 | 首段长训预算 | 交付物 |", "| ---- | ---- | ---- | ---- | ---- |"]
    for job in jobs:
        status = job["status"]
        state = STATES[status["state"]]
        if status.get("slurm_step"):
            state += " · " + status["slurm_step"]
        cells = (job["id"], f"{job['model']} · {job['title']}", state, budget(job), objective(job))
        out.append("| " + " | ".join(map(cell, cells)) + " |")
    out.extend(["", "## 可立即提交", ""])
    for job in (job for job in jobs if job["status"]["state"] == "READY"):
        status = job["status"]
        ev = status["ready_receipt"]
        data = ev["rows"]
        command = shlex.join(status["command"])
        out.extend([f"### {job['id']} {job['title']}", "",
                    f"冻结数据 {data['train']:,} 条训练、{data['dev']:,} 条开发、{data['test']:,} {ev.get('test_unit', '条盲测')}。"
                    f"{budget(job)}。确认时间为 {ev['observed_at']}。", "",
                    "```bash", command, "```", ""])
    if not counts["READY"]:
        out.extend(["本轮没有带完整准入回执的新任务。", ""])
    out.extend(["## 每项训练的详细配方", "",
                "原始条目包含训练方法、独立盲测与对照、第一段预算、续训条件、缺失数据和已有证据。",
                "训练中使用开发集判断是否续训。所有迭代结束后，用固定盲测及新进程加载来验收。", "",
                "- [视觉语言训练](domain-longrun-vlm-queue-v2.json)",
                "- [生成与动作训练](domain-longrun-generation-queue-v2.json)",
                "- [几何、材质和位姿训练](domain-longrun-geometry-queue-v2.json)",
                "- [MiniCPM 专项训练及实际预检回执](domain-longrun-textvqa-ready-v2.json)", ""])
    return "\n".join(out).rstrip() + "\n"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(render(load_jobs(args.inputs)), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
