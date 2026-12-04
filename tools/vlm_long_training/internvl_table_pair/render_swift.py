"""Derive the isolated only-two-update Swift package from the published common launcher."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

BASE = "d11fe8f665ee36d6e1357719bffaa76c5f05fe45d29c3a839865d59e6d6653f9"
LOCAL = Path(__file__).resolve().parent
COMMON = LOCAL.parent
TOOLS = COMMON.parent
REPO = TOOLS.parent
SCRIPT_DEPS = (
    "cluster_node_heartbeat", "cluster_workbench_training", "collect_cluster_workbench_slurm",
    "m01_training", "prepare_m01_textvqa", "read_training_slurm_membership",
    "run_training_flow", "sample_training80_busy", "training_dispatch_allocation",
    "training_pipeline_contracts", "tuning_queue",
)
MODEL_HELPERS = ("isolated_training_mounts.py","progress.py","warm_start.py")


def once(source,before,after):
    if source.count(before)!=1:
        raise ValueError(f"Published source anchor does not uniquely match: {before}")
    return source.replace(before,after)


def derive():
    raw=(COMMON/"launch.py").read_bytes()
    if sha256(raw).hexdigest()!=BASE:
        raise ValueError("Original published common launcher changed")
    body=raw.decode()
    body=once(body,'ACCUMULATION_BY_NODES = {1: 4, 2: 8, 4: 4, 8: 2, 16: 1}',
                    'ACCUMULATION_BY_NODES = {1: 16}')
    body=once(body,'    options = forward(model)\n','''    options = forward(model)
    need(model == "internvl" and (nodes, steps) == (1, 1024) and resume is None,
         "This independent launcher admits only the fixed InternVL two-step qualification")
    options.update({"--group_by_length": "false", "--dataset_shuffle": "false",
                    "--truncation_strategy": "delete", "--strict": "true"})
''')
    body=once(body,'"isolated_training_view",\n','"isolated_training_view", "external_blind_root",\n')
    body=once(body,'''    if "training_continuous_dose" in runtime:
        members''','''    need(model == "internvl" and "external_blind_root" in runtime and "isolated_training_view" in runtime,
         "Both isolation roots are required")
    if "training_continuous_dose" in runtime:
        members''')
    body=once(body,'''    for name, digest in runtime["pins"].items():
        path = Path(name).resolve(strict=True)
        need(path.is_relative_to(project) and re.fullmatch(r"[0-9a-f]{64}", digest) and file_hash(path) == digest,
             f"Runtime byte check failed for {path.name}")''','''    from internvl_table_pair.prepare import verify_model, SWIFT, SWIFT_SHA

    model = Path(runtime["model"])
    pins = {str(model / name): value["SHA256"] for name, value in verify_model(project, model).items()}
    swift = project / SWIFT
    pins[str(swift)] = SWIFT_SHA
    need(runtime["pins"] == pins and file_hash(swift) == SWIFT_SHA,
         "The exact original InternVL model view or Swift entry changed")''')
    body=once(body,'''    need(not set(nodes) & user_held_nodes(REPO), "User/InfiniOps hold intersects the selected nodes")''',
                    '''    from internvl_table_pair.prepare import PARENT, NODE, HORIZON

    need((model, parent, nodes, steps, validation_updates, checkpoint_interval, initial_checkpoint)
         == ("internvl", PARENT, [NODE], HORIZON, 2, 128, None),
         "No other topology, full-dose training or checkpoint reuse belongs to this package")
    need(not set(nodes) & user_held_nodes(REPO), "User/InfiniOps hold intersects the selected nodes")''')
    body=once(body, '    label = "vlm-" + run.name', '    label = "vlm-internvl-table-path-4524-" + run.name')
    body=once(body, '    from internvl_table_pair.prepare import PARENT, NODE, HORIZON',
                    '    from internvl_table_pair.prepare import PARENT, NODE, HORIZON, ARMS, digest')
    body=once(body,'''    need(not set(nodes) & user_held_nodes(REPO), "User/InfiniOps hold intersects the selected nodes")
    runtime, initializer = training_runtime(project, runtime_path, model, verify_weights=True)
''','''    need(not set(nodes) & user_held_nodes(REPO), "User/InfiniOps hold intersects the selected nodes")
    suite = run.resolve(strict=True).parent
    cpu = suite / "native-cpu-result.json"
    need(run.name in ARMS and runtime_path.resolve(strict=True) == suite / "runtime.json"
         and digest(cpu) == "4d7dd33169e29eb7f7c5a3fe4e5a118c5552d1aab1bc9050e42568e0e9e5dc5f",
         "The two-step scope must use the already qualified processor-only suite")
    verified_cpu = read(cpu)
    host = verified_cpu["host_proof"]
    need(digest(runtime_path) == host["runtime_sha256"]
         and digest(run/"data/data.json") == host["data"]["manifest_sha256"][run.name],
         "Runtime or exact arm data differs from the actual native CPU verification")
    if run.name == "control":
        candidate = suite / "candidate" / "train-result.json"
        need(candidate.is_file() and prior_accounting(read(candidate)["slurm"]) == ("COMPLETED", "0:0"),
             "Run the frozen candidate arm and independently close its native step first")
    runtime, initializer = training_runtime(project, runtime_path, model, verify_weights=True)
''')
    body=once(body,'''    env = {"NNODES": nodes,''','''    validate_runtime_bytes(runtime, project)
    env = {"NNODES": nodes,''')
    body=once(body,'''        preflight_shell = "test ! -e " + shlex.quote(str(evaluation)) + "; "''',
                    '''        from internvl_table_pair.prepare import contains, deny_roots
        denied = deny_roots(project)
        need(evaluation == denied[0] and Path(runtime["external_blind_root"]).resolve(strict=True) == denied[1],
             "The separate external blind root is not bound to the declared release")
        for binding in bind:
            source, target, _ = binding.split(":")
            need(not any(contains(Path(source), folder) or contains(Path(target), folder) for folder in denied),
                 "A mount would expose independent evaluation")
        preflight_shell = "".join("test ! -e " + shlex.quote(str(path)) + "; " for path in denied)''')
    files={"tools/vlm_long_training/launch.py":body.encode(),
           "tools/internvl_table_pair/prepare.py":(LOCAL/"prepare.py").read_bytes()}
    for helper in MODEL_HELPERS:
        files["tools/vlm_long_training/"+helper]=(COMMON/helper).read_bytes()
    for name in SCRIPT_DEPS:
        files["tools/"+name+".py"]=(TOOLS/(name+".py")).read_bytes()
    for name in ("user-slurm-node-holds.json","infiniops-slurm-node-hold.json"):
        n="coordination/training/"+name
        files[n]=(REPO/n).read_bytes()
    reference="code/bw1000/training-internvl-A100-first-updates-v1/original-launch.json"
    files[reference]=(REPO/reference).read_bytes()
    for n,raw in files.items():
        if n.endswith(".py"):
            compile(raw,n,"exec")
    return files


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    result=derive()
    a.output.mkdir()
    pins={}
    for name,b in result.items():
        leaf=a.output/name
        leaf.parent.mkdir(parents=True,exist_ok=True)
        with leaf.open("xb") as f:
            f.write(b)
        pins[name]=sha256(b).hexdigest()
    print(json.dumps(pins,sort_keys=True))
