"""Bind the verified checkpoint continuation to the qualified Slurm owner launcher."""

from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path


REPO = Path(__file__).resolve().parents[3]
BASE = REPO / "tools/launch_minicpm_miopen_v4_owner.py"
BASE_SHA = "d4fdfa75dc59ebc76de6d23d5b16be57c6f5433db8ab641344268ef81949dd11"
SCHEMA = "training80.minicpm-off-5725-resume25-owner.v1"
FILES = {
    "ordinary_roster": "coordination/tasks/training80-20261129-0022utc-53-frozen-natural-rollover-windows-v1.json",
    "parent_layout": "coordination/training/training80-active-node-task-map-v1.json",
    "user_hold": "coordination/training/user-slurm-node-holds.json",
    "infiniops_hold": "coordination/training/infiniops-slurm-node-hold.json",
}


def digest(data):
    return sha256(data).hexdigest()


def render():
    raw = BASE.read_bytes()
    if digest(raw) != BASE_SHA:
        raise ValueError("Qualified MiniCPM launcher source changed")
    source = raw.decode()
    for old, new in (
        ("SCHEMA = 'training80.minicpm-miopen-v4-owner.v1'", f"SCHEMA = {SCHEMA!r}"),
        ("claim['planned_optimizer_updates'] == 2,", "claim['planned_optimizer_updates'] == 23\n"
         "          and claim['planned_native_forwards'] == 736,"),
        ("{'claim', 'ordinary_roster', 'parent_layout'}", "{'claim', 'ordinary_roster', 'parent_layout', 'user_hold', 'infiniops_hold'}"),
        ("    roster = json.loads(members['ordinary_roster'])", """    for name, state in (('user_hold', 'HELD_BY_USER'), ('infiniops_hold', 'HELD_FOR_INFINIOPS')):
        hold = json.loads(members[name])
        check(digest(members[name]) == claim[name + '_SHA256'] and hold['state'] == state
              and NODE not in hold['nodes'], 'MiniCPM target is excluded by a current handover')
    roster = json.loads(members['ordinary_roster'])"""),
        ("terminal['stage_result']['asset_stage_complete_SHA256'] == claim['ready_SHA256']",
         "terminal['stage_result']['asset_stage_complete_SHA256'] == claim['ready_SHA256']\n"
         "          and terminal['stage_result']['planned_optimizer_updates'] == 23\n"
         "          and terminal['stage_result']['planned_native_forwards'] == 736"),
    ):
        if source.count(old) != 1:
            raise ValueError(f"Launcher anchor changed: {old}")
        source = source.replace(old, new, 1)
    compile(source, "resume launcher", "exec")
    return source


def packet(claim_raw, publication):
    claim = json.loads(claim_raw)
    source = render()
    if digest(source.encode()) != claim["launcher_SHA256"]:
        raise ValueError("Published MiniCPM launcher does not match the rendered bytes")
    records = {"claim": claim_raw, **{name: (REPO / file).read_bytes() for name, file in FILES.items()}}
    data = json.dumps({name: b64encode(raw).decode() for name, raw in records.items()}, sort_keys=True).encode()
    binding = (claim["transport_request"], digest(claim_raw), publication)
    namespace = {"__name__": "resume_stage_verify"}
    exec(compile(source, "resume launcher", "exec"), namespace)
    namespace["authenticate"](data, *binding)
    return f"BINDING = {binding!r}\n" + source, data
