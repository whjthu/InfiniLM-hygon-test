"""Make an executable MiniCPM OCR flow from the shared M01 public-data cache."""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import dataset
import minicpm

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
from run_training_flow import run_flow
from training_pipeline_contracts import need_shared_storage


def make_flow(run, project, source, annotations, smoke=None, train=None, resume=None, evaluation=None):
    here = Path(__file__).resolve().parent
    files = {name: dataset.file_hash(here / name)
             for name in ("textvqa.py", "minicpm.py", "minicpm_progress.py", "dataset.py")}
    data_receipt = ["dataset/receipt.json", "dataset/train.jsonl", "dataset/dev.jsonl", "dataset/heldout-answerless.jsonl"]
    plans = [dict(name="data", does="读取现有官方 TextVQA 缓存，冻结训练、开发与按图分组留出",
                  command=[sys.executable, "-B", str(here / "textvqa.py"), str(source), str(run), str(annotations),
                           "--source-sha256", dataset.file_hash(source / "data.json"), "--code-sha256", files["textvqa.py"],
                           "--dataset-code-sha256", files["dataset.py"]], outputs=data_receipt)]
    command_prefix = [sys.executable, "-B", str(here / "minicpm.py")]
    params = {}
    if smoke or train or resume:
        scope = train or resume or smoke
        plans.append(dict(name="preflight", does="核对共享存储、配置所列模型和运行时，以及 Slurm 节点归属",
                          command=[*command_prefix, "preflight", str(scope), str(run), str(run / "preflight"),
                                   str(project), str(run / "preflight.json"), "--config-sha256", dataset.file_hash(scope),
                                   "--code-sha256", files["minicpm.py"], "--progress-sha256", files["minicpm_progress.py"],
                                   "--dataset-code-sha256", files["dataset.py"]], outputs=["preflight.json"]))
    for stage, cfg in (("smoke", smoke), ("train", train), ("resume", resume)):
        if cfg is None:
            continue
        config = minicpm.validate(json.loads(cfg.read_bytes()))
        params[stage] = config
        if ((len(config["nodes"]) == 1) != (stage == "smoke") or
                bool(config.get("resume_from")) != (stage == "resume")):
            raise ValueError(f"Wrong {stage} configuration")
        command = [*command_prefix, "launch", str(cfg), str(run), str(run / stage), str(project),
                   str(run / stage / "result.json"), "--config-sha256", dataset.file_hash(cfg),
                   "--code-sha256", files["minicpm.py"], "--progress-sha256", files["minicpm_progress.py"],
                   "--dataset-code-sha256", files["dataset.py"]]
        plans.append(dict(name=stage, does="运行冻结 MiniCPM Swift LoRA 并核验原编号 Slurm 步、loss 与完整检查点",
                          command=command, outputs=[f"{stage}/result.json", f"{stage}/loss.jsonl"]))
    if len({config["port"] for config in params.values()}) != len(params):
        raise ValueError("Smoke, training and resume require different ports")
    if train and resume:
        plans.append(dict(name="resume-check", does="逐步核训练和恢复后的 loss、LoRA、优化器、调度器和 RNG",
                          command=[sys.executable, "-B", str(here / "resume_check.py"), str(run / "train"),
                                   str(run / "resume"), str(run / "resume-check.json"), "--loss-atol", "0.000001"],
                          outputs=["resume-check.json"]))
    if evaluation:
        if not train:
            raise ValueError("Full evaluation needs an actual train stage")
        scope = json.loads(evaluation.read_bytes())
        plans.append(dict(name="evaluate", does="在独立 GPU 步跑冻结基座和适配器，按官方 TextVQA 分母评分",
                          command=[sys.executable, "-B", str(here / "minicpm_eval.py"), "launch", str(run), str(project),
                                   str(train), str(run / "train/result.json"), str(annotations), str(run / "eval"),
                                   "--parent", str(scope["parent"]), "--node", scope["node"], "--minutes", str(scope["minutes"]),
                                   "--policy", scope["policy"]], outputs=["eval/result.json"]))
    return dict(schema=1, stages=plans)


def main():
    parser = ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    for name in ("plan", "execute"):
        flow = subparsers.add_parser(name)
        for key in ("run", "project", "source", "annotations"):
            flow.add_argument(key, type=Path)
        flow.add_argument("--smoke", type=Path)
        flow.add_argument("--train", type=Path)
        flow.add_argument("--resume", type=Path)
        flow.add_argument("--evaluation", type=Path)
    config = subparsers.add_parser("configure")
    config.add_argument("project", type=Path)
    config.add_argument("output", type=Path)
    config.add_argument("--parent", required=True)
    config.add_argument("--nodes", nargs="+", required=True)
    config.add_argument("--port", type=int, required=True)
    config.add_argument("--steps", type=int, required=True)
    config.add_argument("--save-steps", type=int, required=True)
    config.add_argument("--minutes", type=int, required=True)
    config.add_argument("--resume-from", type=Path)
    args = parser.parse_args()
    if args.action == "configure":
        value = {key: getattr(args, key) for key in ("nodes", "steps", "save_steps", "parent", "minutes", "port")}
        value["assets"] = minicpm.default_assets(args.project.resolve())
        if args.resume_from is not None:
            value["resume_from"] = str(args.resume_from.resolve())
        dataset.write(args.output, minicpm.validate(value))
        return 0
    plan = make_flow(*(getattr(args, k).resolve() if getattr(args, k) is not None else None
                       for k in ("run", "project", "source", "annotations", "smoke", "train", "resume", "evaluation")))
    if args.action == "plan":
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0
    import fcntl
    run = args.run.resolve()
    run.mkdir(parents=True, exist_ok=True)
    for path in (run, args.source, args.annotations):
        need_shared_storage(path)
    with (run / ".flow.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return 0 if run_flow(run, plan) else 1


if __name__ == "__main__":
    raise SystemExit(main())
