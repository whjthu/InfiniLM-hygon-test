"""Admit the original Qwen TP4/PP4/EP4 technical run with the combined DTK provider."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from check_primus_dtk_provider import read_pinned
from launch_glm53_dsa_hip_backward import slurm
from launch_qwen235b_original_megatron_technical import RUNNER_DEPENDENCIES, verify_nodes
from launch_qwen235b_original_layer_tp4 import boot_identity, physical, store
from qwen235b_v4_technical_contract import DATA_HELPER, HELPER_SHA, NORM, NORM_SHA, OLD_PLAN_PIN, OLD_SCOPE, SCOPE, json_sha, verify_plan


PARENT = "1194900"
NODES = ("f13r4n14", "f13r4n15")
PORT = 44088
QUALIFICATION_BASE = "incoming/qwen235b-megatron-provider-plus-prebuilt-helper-v1"
QUALIFICATION_NORM = "incoming/qwen235b-megatron-local-rmsnorm-sp-v1"
COMPOSED_PIN = "d9b1bd813a2d3b8a9903d78855fdc47c5edb74c3e4630476a94caad21963b356"
PRIMUS = "incoming/amd-primus-v26.10.0-b66e63e1-source-v1"
OUTPUT = "results/" + SCOPE


def accounting(job):
    columns = "JobIDRaw,JobName%128,State,ExitCode,ElapsedRaw,AllocTRES%1024,NodeList"
    rows = slurm("sacct", "-j", job, "--duplicates", "-n", "-P", "-o", columns)
    match, = [line.split("|") for line in rows if line.startswith(job + "|")]
    return dict(zip(columns.split(","), match, strict=True))


def verify_completed_cpu(job, expected_label=None):
    row = accounting(job)
    if (row["State"] != "COMPLETED" or row["ExitCode"] != "0:0" or "gres/" in row["AllocTRES%1024"]
            or (expected_label is not None and row["JobName%128"] != expected_label)):
        raise ValueError("Expected the original successful zero-GRES Slurm terminal")
    return row


def provider_path(project):
    helper = project / QUALIFICATION_BASE
    norm = project / QUALIFICATION_NORM
    helper_result = json.loads(read_pinned(helper / "qualification-receipt.json",
        "8bbca141ed32c90a45177ee564ef97fab0a51f161d78a4945977b13643dd8694"))
    norm_result = json.loads(read_pinned(norm / "qualification-receipt.json",
        "a513994cf429c2f5602e1f8c35d25b9c794128ff962dd91fa54beb6c3731bb2d"))
    if (helper_result["rc"] != 0 or not helper_result["no_recompile"]
            or not helper_result["actual"][0].startswith("1194900.4471|")
            or {r["slurm_step"] for r in norm_result["ranks"]} != {"1194900.4481"} or norm_result["rc"] != 0):
        raise ValueError("Previous native helper or RMSNorm qualification differs")
    verify_completed_cpu("1194900.4471")
    verify_completed_cpu("1194900.4481")
    prior = json.loads(read_pinned(helper / "provider/provider-install-receipt.json",
        "7e31f937d157e6c31bc1d6aaa2dfda3ee9d661715e5a1db9cd210d3a89376202"))
    provider = (norm / "provider").resolve(strict=True)
    actual = json.loads(read_pinned(provider / "rmsnorm-provider-install-receipt.json", COMPOSED_PIN))
    expected = {**prior["source_tree"], DATA_HELPER: HELPER_SHA, NORM: NORM_SHA}
    if (actual["source_tree"] != expected or actual["changed_source_files"] != [NORM]
            or actual["unchanged_dataset_helper_sha256"] != HELPER_SHA):
        raise ValueError("The two native dependencies do not compose with exactly one changed file")
    for name, digest in expected.items():
        path = (provider / name).resolve(strict=True)
        if not path.is_relative_to(provider):
            raise ValueError("The native source closure escapes the pinned provider")
        read_pinned(path, digest)
    return provider


def inputs(path, claim_sha):
    claim = json.loads(read_pinned(path, claim_sha))
    bundle = path.resolve(strict=True).parent
    plan = json.loads(read_pinned(bundle / "plan.json", claim["plan_sha256"]))
    project = Path(plan["shared_root"]).resolve(strict=True)
    if (bundle != project / "incoming" / SCOPE or claim["scope"] != SCOPE
            or claim["resources"] != {"parent": PARENT, "nodes": list(NODES), "cards": 16, "memory_mib_per_node": 128000,
                                      "time_minutes": 45, "port": PORT}):
        raise ValueError("Wrong immutable bundle, Slurm parent or two-node scope")
    prior = json.loads(read_pinned(bundle / "prior-plan.json", OLD_PLAN_PIN))
    worker = bundle / "run_qwen235b_local_megatron_sft.py"
    read_pinned(worker, plan["entry_sha256"])
    verify_plan(plan, prior, plan["entry_sha256"])
    for name, expected in {**RUNNER_DEPENDENCIES, **claim["stage_sources"]}.items():
        if Path(name).name != name:
            raise ValueError("Stage only explicit leaf sources")
        read_pinned(bundle / name, expected)
    for name, pin in claim["hold_files"].items():
        hold = json.loads(read_pinned(bundle / name, pin))
        if hold["state"] != "RELEASED_BY_USER" and set(hold["nodes"]) & set(NODES):
            raise ValueError("A current node hold applies")
    before = accounting("1194900.4477")
    if before["State"] != "FAILED" or before["ExitCode"] != "1:0" or before["JobName%128"] != OLD_SCOPE:
        raise ValueError("The previous full-scope run has no matching original terminal")
    read_pinned(project / "results" / OLD_SCOPE / "stderr",
                "3dcccc223deac986afd0f82ce0f49bdcf7b895958a485d3154f5e8f748f678e5")
    read_pinned(project / PRIMUS / "source-receipt.json",
                "9e752119650fa28c6c3d2ff7cd07e07886767fa8b02a7a74772701a49b3f14ce")
    return claim, plan, bundle, project, provider_path(project)


def process_prefix(project, bundle, provider, plan, output=None):
    checkpoint = plan["checkpoint"]
    app = "/public/software/apps/apptainer/1.3.4/bin/apptainer"
    container = project / "containers/dtk26-sandbox-r1"
    if not Path(app).is_file() or not container.is_dir():
        raise ValueError("The exact existing DTK 26.04 container is unavailable")
    bind = [f"{project}:{project}:ro", f"{checkpoint}:{checkpoint}:ro", "/opt/hyhal:/opt/hyhal:ro"]
    if output is not None:
        bind.append(f"{output}:{output}:rw")
    pythonpath = os.pathsep.join(map(str, (project / PRIMUS, provider, bundle,
        project / "results/training-minicpm-hygon-processor-r2/cpu/runtime-site",
        project / "results/training-vlm-swift-offline-runtime-v1/site",
        project / "results/training-qwen-a68952c-swift-initial-CPU-v1/framework")))
    env = ["PYTHONNOUSERSITE=1", "OMP_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1",
           "CUDA_DEVICE_MAX_CONNECTIONS=1", "HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1", f"PYTHONPATH={pythonpath}"]
    env.extend(["HIP_VISIBLE_DEVICES=", "ROCR_VISIBLE_DEVICES=", "CUDA_VISIBLE_DEVICES="] if output is None else [f"HOME={output}"])
    return [app, "exec", "--no-home", "--pwd", "/", "--bind", ",".join(bind), str(container),
            "/bin/bash", "-c", 'set -e; source /opt/dtk/env.sh; exec "$@"', SCOPE, "env", *env, "python3", "-B"]


def step_prefix(label):
    return ["srun", "--threads=1", "--verbose", f"--jobid={PARENT}", "--nodes=2", "--ntasks=2", "--ntasks-per-node=1",
            "--exact", "--immediate=8", "--kill-on-bad-exit=1", f"--nodelist={','.join(NODES)}", f"--job-name={label}"]


def preflight_rank_records(path, tag):
    # Slurm expands %t on the executing host. Each complete JSON record retains its own
    # file, even when diagnostic bytes exceed the launcher's stdout framing limit.
    records = []
    for rank in (0, 1):
        raw = (path / f"{tag}-{rank}.json").read_bytes()
        if len(raw) > (1 << 20):
            raise ValueError("Unexpected per-node preflight record")
        docs = [json.loads(line) for line in raw.splitlines() if line.startswith(b"{")]
        if len(docs) != 1:
            raise ValueError("Expected one complete native rank record")
        records.append(docs[0])
    return records


def preflight(path, claim, bundle, project, provider, plan, claim_sha):
    now = time.monotonic()
    parts = path.with_suffix(".rank-logs")
    parts.mkdir(mode=0o700)
    # Slurm flags, including output, must precede the first executable.
    pattern = str(parts / "physical-%t.json")
    pref = step_prefix(SCOPE + "-placement") + ["--output=" + pattern]
    subprocess.run(pref + ["--gres=none", "--mem=256M", "--time=1",
        sys.executable, "-B", str(bundle / Path(__file__).name), "--physical"], check=True, timeout=38)
    pattern = str(parts / "dtk-%t.json")
    cpu_cmd = step_prefix(SCOPE + "-dtk") + ["--output=" + pattern, "--gres=none", "--mem=8192M", "--time=3"]
    subprocess.run(cpu_cmd + process_prefix(project,bundle,provider,plan) + [
        str(bundle / "check_qwen235b_v4_native_setup.py"), "--plan", str(bundle / "plan.json"),
        "--plan-sha256", claim["plan_sha256"], "--provider", str(provider),
        "--parent", PARENT, "--nodes", *NODES, "--port", str(PORT)], check=True, timeout=115)
    physical_rows = preflight_rank_records(parts, "physical")
    native = preflight_rank_records(parts, "dtk")
    proof = {"claim_sha256": claim_sha, "plan_sha256":claim["plan_sha256"], "boot":boot_identity(), "t0":now,
             "physical":physical_rows,"native":native,
             "rank_output_sha256":{f"{kind}-{rank}.json":sha256((parts / f"{kind}-{rank}.json").read_bytes()).hexdigest()
                                   for kind in ("physical","dtk") for rank in (0,1)}, "observed_at":datetime.now(timezone.utc).isoformat()}
    validate_proof(proof, claim, claim_sha, plan, native_terminal=False)
    store(path, proof)
    return proof


def validate_proof(proof, claim, claim_sha, plan, *, native_terminal):
    if (proof["claim_sha256"] != claim_sha or proof["plan_sha256"] != claim["plan_sha256"] or proof["boot"] != boot_identity()
            or not 0 <= time.monotonic() - proof["t0"] <= 420):
        raise ValueError("The fresh preflight is stale or points to a different launch")
    native = sorted(proof["native"], key=lambda row: row["rank"])
    if (len(native) != 2 or tuple(row["node"] for row in native) != NODES or any(
          not row["zero_gres_dtk"] or row["plan_sha256"] != claim["plan_sha256"]
          or row["argv_sha256"] != json_sha(plan["megatron_argv_candidate"])
          or row["available_host_memory_mib"] < 128000 for row in native)
          or any(native[0][k] != native[1][k] for k in ("shard_identity_sha256","data","rank_copy_plan","slurm_step"))):
        raise ValueError("Both nodes must attest the same parser, checkpoint, data and exact TP/PP partition")
    if (len(proof["physical"]) != 2 or {row["node"] for row in proof["physical"]} != set(NODES)
            or len({row["step"] for row in proof["physical"]}) != 1 or any(row["parent"] != PARENT
            or len(row["cards"]) != 8 or row["kfd_device_processes"] != 0 or row["host_mem_available_mib"] < 128000
            or row["port"] != PORT for row in proof["physical"])):
        raise ValueError("Both nodes must show eight physical DCUs and an empty KFD owner table")
    if native_terminal:
        verify_completed_cpu(PARENT + "." + proof["physical"][0]["step"], SCOPE + "-placement")
        verify_completed_cpu(native[0]["slurm_step"], SCOPE + "-dtk")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--claim", type=Path)
    p.add_argument("--claim-sha256")
    p.add_argument("--preflight-receipt", type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--physical", action="store_true")
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--dry", action="store_true")
    mode.add_argument("--execute", action="store_true")
    args = p.parse_args()
    if args.physical:
        physical(PORT, NODES[int(os.environ["SLURM_PROCID"])])
        return
    claim, plan, bundle, project, provider = inputs(args.claim, args.claim_sha256)
    output = project / OUTPUT
    if output.exists():
        raise ValueError("The new immutable native result scope already has an original attempt")
    verify_nodes(PARENT, NODES, SCOPE)
    receipt = args.preflight_receipt
    if not receipt or not receipt.resolve().is_relative_to(project / "results"):
        raise ValueError("Use the exact private proof under shared results")
    if args.preflight:
        if receipt.exists():
            raise ValueError("The original preflight receipt already exists")
        result = preflight(receipt, claim, bundle, project, provider, plan, args.claim_sha256)
        print(json.dumps({"scope":SCOPE,"sha256":sha256(receipt.read_bytes()).hexdigest(),
                          "node_checks":[{k:r[k] for k in ("node","slurm_step","data","shard_identity_sha256")} for r in result["native"]]}))
        return
    proof = json.loads(receipt.read_bytes())
    validate_proof(proof, claim, args.claim_sha256, plan, native_terminal=True)
    training = step_prefix(SCOPE) + ["--gres=dcu:8", "--mem=128000M", "--time=45"]
    training += process_prefix(project, bundle, provider, plan, output) + ["-m", "torch.distributed.run",
        "--nnodes=2", "--nproc_per_node=8", "--rdzv_backend=c10d", f"--rdzv_endpoint={NODES[0]}:{PORT}",
        f"--rdzv_id={SCOPE}", "--max_restarts=0", str(bundle / "run_qwen235b_local_megatron_sft.py"),
        "--qwen-plan", str(bundle / "plan.json"), "--qwen-plan-sha256", claim["plan_sha256"], *plan["megatron_argv_candidate"]]
    proof_sha = sha256(receipt.read_bytes()).hexdigest()
    if args.dry:
        print(json.dumps({"scope":SCOPE,"argv":training,"preflight_sha256":proof_sha}))
        return
    output.mkdir(mode=0o700)
    store(output / "intent.json", {"scope":SCOPE,"argv":training,"claim_sha256":args.claim_sha256,
        "plan_sha256":claim["plan_sha256"],"preflight_sha256":proof_sha,"preflight":str(receipt),
        "utc":datetime.now(timezone.utc).isoformat()})
    with (output/"stdout").open("xb") as stdout,(output/"stderr").open("xb") as stderr:
        s = subprocess.run(training, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr, timeout=2720)
    raise SystemExit(s.returncode)


if __name__ == "__main__":
    main()
