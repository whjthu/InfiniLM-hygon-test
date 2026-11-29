"""Connect the paired evaluation to the actual independently reloaded CP25."""

import json

from contract import CP25, CP_ADAPTER, CP_FILES, CP_INVENTORY_SHA, ROOT, TRAIN, need, sha, small


TRAINING_REQUEST = "5be85fdaad2d4dfba7b6d08f2b0063df"
GPU_STEP = "1103606.5746"
POST_STEP = "1103606.5747"
CPU_STEP = "1103606.5749"
CPU_LABEL = "minicpm-resume25-reload-ce2592444d9b"
CPU_RESULT = ROOT / "results/minicpm-resume25-checkpoint-readback-ce2592444d9b494d9df07ab9fcf25f0d/stdout.log"
CPU_RESULT_SHA = "7e0b49dfa3d58b0c7250b5a2c9ece19fad54a172b745c1b727fcbd10ed35211b"
GPU_OUTCOME_SHA = "fc4853141417b9cfa748cc32c36f3385fa1b645fb25ac37fe69a7b60a2bec2db"
GPU_RESULT_SHA = "9c21c9d3c3a61f81bf6240ab9445c461aa722d349658c38155009db7f8938cff"
ENV_PREFIX = (
    "3c0be4a9c32b7124cb091fe0e9862e8a886438fd80098d6b0ea09eff699eaa39",
    "4a119dcea95fe43032059f97e3bdefa05d7571d6e35a136789f1b88d4fd20a1a",
    "a9c9bf11206a65332e68072ef27f338183ab053a931e5d3f31818b8f27a61d19",
    "0580f4e9530ff7d231cac0948d85836781508f58316b12b4ff92bb2c2a5b8fd0",
)


def reload_record(raw):
    lines = raw.splitlines()
    need(sha(raw) == CPU_RESULT_SHA and len(lines) == 5
         and tuple(sha(line) for line in lines[:-1]) == ENV_PREFIX, "Exact archived zero-DCU stdout differs")
    result = json.loads(lines[-1])
    need(result["request"] == TRAINING_REQUEST and result["actual_step"] == CPU_STEP
         and result["actual_DCU"] == 0 and result["passed"] is True
         and result["source_GPU"] == GPU_STEP and result["source_post"] == POST_STEP
         and [row["global_step"] for row in result["verified"]] == [10, 20, 25],
         "Independent CP25 readback scope differs")
    row = result["verified"][-1]
    need(row["file_pin"]["SHA256"] == CP_INVENTORY_SHA and row["inventoried_files"] == 14
         and row["ancillary_files_hashed"] == 3 and row["rng_states"] == 8,
         "Independent CP25 readback data differs")
    return result


def verify(query, columns):
    host_result = reload_record(small(CPU_RESULT, 65536, CPU_RESULT_SHA))
    [row] = [line.split("|") for line in query("sacct", "-nP", "-j", CPU_STEP, "-o", columns)
             if line.split("|", 1)[0] == CPU_STEP]
    need(row[:7] == [CPU_STEP, CPU_LABEL, "COMPLETED", "0:0", "13", "f13r1n19", "cpu=4,mem=8G,node=1"],
         "Independent checkpoint load lacks the original CPU accounting")
    owner = json.loads(small(TRAIN / "training-outcome.json", 32768, GPU_OUTCOME_SHA))
    native = json.loads(small(TRAIN / "off-resume25.json", 32768, GPU_RESULT_SHA))
    need(owner["request"] == native["request"] == TRAINING_REQUEST and owner["completed"] is owner["clean_post"] is True
         and owner["phases"]["gpu"]["row"][0] == GPU_STEP and owner["phases"]["post"]["row"][0] == POST_STEP
         and native["actual_optimizer_updates"] == 23 and native["native_forwards"] == 736 and native["rank_agreement"] is True,
         "Exact completed native CP25 producer differs")
    pin = native["checkpoint_inventories"]["25"]
    need(pin["SHA256"] == CP_INVENTORY_SHA == host_result["verified"][-1]["file_pin"]["SHA256"],
         "Independent readback and producer disagree on the CP25 inventory")
    inventory = json.loads(small(TRAIN / "resumed-checkpoint-25-files.json", 32768, CP_INVENTORY_SHA))
    need(inventory["global_step"] == 25 and inventory["member_count"] == 14 and CP25.is_dir()
         and {name: inventory["files"][name] for name in CP_FILES} == CP_FILES, "Exact CP25 files differ")
    for rank, ref in enumerate(native["rank_records"]):
        artifact = TRAIN / "resumed/train/minicpm-usgs-witness" / f"rank-{rank:02d}" / "result.json"
        result = json.loads(small(artifact, 8 << 20, ref["result"]["SHA256"]))
        need(result["rank"] == ref["rank"] == rank and result["steps"][-1]["global_step"] == 25
             and result["steps"][-1]["state"]["adapter"] == CP_ADAPTER, "CP25 adapter rank fingerprint differs")
    return inventory, dict(accounting_step=CPU_STEP, result_SHA256=CPU_RESULT_SHA, adapter=CP_ADAPTER)
