"""Render a distinct 64-DCU, two-update InternVL qualification from the frozen paired launcher."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

from render_local_rendezvous import LAUNCH_SHA, ORIGINAL_LABEL, read_pinned, replace_once


USE = "control/multimodal-data-observation/usage-audits/internvl-merged-table-header-path-paired-64dcu-two-updates-use-v1.json"
USE_SHA = "2c8b5db64bda2ca37e1dae7274fe9a77e89b62f7ae64230d536077dbde6aa35e"
LABEL = "vlm-internvl-table-path-native64-"


def derive(original):
    body = read_pinned(original, LAUNCH_SHA)
    rules = (
        ('ACCUMULATION_BY_NODES = {1: 16}', 'ACCUMULATION_BY_NODES = {8: 2}'),
        ('(nodes, steps) == (1, 1024)', '(nodes, steps) == (8, 1024)'),
        (ORIGINAL_LABEL, LABEL),
        ('''        preflight_shell = "".join("test ! -e " + shlex.quote(str(path)) + "; " for path in denied)''',
         '''        preflight_shell = "".join("test ! -e " + shlex.quote(str(path)) + "; " for path in denied)
        mounted_manifests = [run / "data" / name for name in ("train.jsonl", "dev.jsonl")]
        preflight_shell += "".join("test -s " + shlex.quote(str(path)) + "; " for path in mounted_manifests)'''),
        ('''    need((model, parent, nodes, steps, validation_updates, checkpoint_interval, initial_checkpoint)
         == ("internvl", PARENT, [NODE], HORIZON, 2, 128, None),''',
         '''    need((model, len(nodes), steps, validation_updates, checkpoint_interval, initial_checkpoint)
         == ("internvl", 8, HORIZON, 2, 128, None) and len(set(nodes)) == 8,'''),
        ('    verified_cpu = read(cpu)', f'''    use = project / {USE!r}
    need(digest(use) == {USE_SHA!r}, "Exact 64-card data use is required")
    usage = read(use)
    dose = usage["dose"]
    need(usage["decision"] == "authorized_for_internvl_table_path_paired_native64_two_updates_only"
         and usage["arms_in_sequence"] == ["candidate", "control"]
         and usage["fresh_initialization_each_arm"] is True
         and usage["blind_inputs_authorized"] is False
         and (dose["nodes"], dose["devices"], dose["per_device_microbatch"], dose["gradient_accumulation"],
              dose["effective_batch"], dose["updates_per_arm"], dose["total_presentations"])
             == (8, 64, 1, 2, 128, 2, 512)
         and usage["arms"][run.name]["data_sha256"] == digest(run / "data/data.json"),
         "64-card contract does not match the frozen two-step experiment")
    verified_cpu = read(cpu)'''),
        ('''    env = {"NNODES": nodes, "NODE_RANK": rank, "NPROC_PER_NODE": 8, "MASTER_ADDR": roster[0], "MASTER_PORT": port,''',
         '''    master_ip = node_ipv4(roster[0])
    peer_ip = master_ip if rank else node_ipv4(roster[1])
    route = subprocess.check_output(["ip", "-4", "route", "get", peer_ip], text=True, timeout=5).split()
    interface = route[route.index("dev") + 1]
    need(interface != "lo" and re.fullmatch(r"[a-zA-Z0-9_.-]+", interface),
         "Multi-node training requires a real interface toward the rendezvous network")
    if rank == 0:
        need(route[route.index("src") + 1] == master_ip, "Leader NodeAddr is not the selected fabric address")
    write_snapshot(run / f"rendezvous-node-{rank}.json", {"rank": rank, "node": roster[rank],
                   "interface": interface, "leader_node": roster[0]})
    env = {"NNODES": nodes, "NODE_RANK": rank, "NPROC_PER_NODE": 8, "MASTER_ADDR": master_ip, "MASTER_PORT": port,
           "NCCL_SOCKET_IFNAME": "=" + interface, "GLOO_SOCKET_IFNAME": interface,'''),
        ('def worker(model, run, project, runtime_path, nodes, steps, port, lr, attempt, resume, checkpoint_interval=None,',
         '''def node_ipv4(node):
    from ipaddress import IPv4Address

    [row] = scheduler("scontrol", "show", "node", "-o", node)
    record = fields(row)
    need(record.get("NodeName") == node, "Slurm NodeAddr belongs to the wrong host")
    address = IPv4Address(record["NodeAddr"])
    need(not (address.is_loopback or address.is_unspecified or address.is_multicast),
         "Unexpected numeric rendezvous address")
    return str(address)


def worker(model, run, project, runtime_path, nodes, steps, port, lr, attempt, resume, checkpoint_interval=None,'''),
    )
    for before, after in rules:
        body = replace_once(body, before, after)
    raw = body.encode()
    compile(raw, str(original), "exec")
    return raw


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    launcher = derive(args.original)
    with args.output.open("xb") as stream:
        stream.write(launcher)
    print(sha256(launcher).hexdigest())
