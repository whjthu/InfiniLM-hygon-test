"""Verify the pinned Qwen235B whole-model technical inputs and exact four training rows."""

from hashlib import sha256
import json
from math import prod
from pathlib import Path, PurePosixPath

from check_primus_dtk_provider import read_pinned
from primus_qwen235b_hf_partition import layer_bounds, rank_plan
from qwen235b_frozen_megatron_data import FrozenTokenDataset

SCOPE = "qwen235b-instruct-2507-local-bf16-tp4-pp4-ep4-16dcu-rmsnorm-v4-rank-logs"
OLD_SCOPE = "qwen235b-instruct-2507-local-bf16-tp4-pp4-ep4-16dcu-readonly-helper-v3"
OLD_PLAN_PIN = "c79186e86de0acad95fbdbb454db1d7f251af3048b016b54d9b942bc3526736e"
DATA_HELPER = "megatron/core/datasets/helpers_cpp.cpython-310-x86_64-linux-gnu.so"
NORM = "megatron/core/transformer/torch_norm.py"
HELPER_SHA = "1a09c475d7698a466aaa006dcdd8cbb30f139f5334ea8018a3d050a2d9dd08bf"
NORM_SHA = "07275786d962e3916b54a760e314faf327314c7f6d49372653c9969501825918"
ADDED_ARGV = ("--no-persist-layer-norm", "--num-workers", "0")


def json_sha(doc):
    return sha256(json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def verify_plan(plan, prior, worker_sha):
    exact = {**prior, "scope": SCOPE, "state": "NATIVE_UNSIGNED_16DCU_TECHNICAL",
             "entry": "tools/run_qwen235b_local_megatron_sft.py", "entry_sha256": worker_sha,
             "rank_receipt_directory": str(PurePosixPath(prior["shared_root"]) / "results" / SCOPE / "ranks"),
             "megatron_argv_candidate": prior["megatron_argv_candidate"] + list(ADDED_ARGV)}
    if plan != exact:
        raise ValueError("The full model, source checkpoint, data, dose, or original scope changed")
    if ((plan["tp"], plan["pp"], plan["ep"], plan["dp"], plan["global_batch"], plan["micro_batch"],
         plan["sequence_length"], plan["train_iterations"], plan["padded_vocab"]) !=
            (4, 4, 4, 1, 4, 1, 512, 1, 152064)):
        raise ValueError("Wrong original Qwen235B TP/PP/EP or technical dose")


def slice_bytes(copy):
    return 2 * prod(len(range(*axis.indices(n))) if axis is not None else n
                    for n, axis in zip(copy.shape, copy.source_index + (None,) * len(copy.shape)))


def expected_ranks(plan, index_weights):
    expected = []
    union = set()
    for pp in range(4):
        for slice_ in range(4):
            copies, destinations = rank_plan(pp=4, pp_rank=pp, tp=4, tp_rank=slice_,
                ep=4, ep_rank=slice_, padded_vocab=plan["padded_vocab"])
            union.update(item.source for item in copies)
            expected.append({"pp_rank": pp, "tp_rank": slice_, "ep_rank": slice_,
                "layer_range": list(layer_bounds(4, pp)), "source_bytes": sum(map(slice_bytes, copies)),
                "rank_tensor_copies": len(copies), "destination_parameters": len(destinations),
                "source_shards": len({index_weights[item.source] for item in copies})})
    if union != set(index_weights) or len(union) != 36945:
        raise ValueError("The sixteen exact rank plans do not cover the original index")
    return expected


def frozen_rows(plan):
    directory = Path(plan["data"])
    receipt_sha = plan["data_receipt_sha256"]
    receipt = json.loads(read_pinned(directory / "receipt.json", receipt_sha))
    sets = {}
    for kind in ("train", "dev"):
        dataset = FrozenTokenDataset(directory, receipt_sha, kind, sequence_length=plan["sequence_length"],
            vocab_size=plan["padded_vocab"], pad=plan["pad_token_id"])
        sets[kind] = dataset
    if len(sets["train"]) != 256 or len(sets["dev"]) != 64 or sets["train"].ids & sets["dev"].ids:
        raise ValueError("Frozen GSM8K train/dev split count or disjointness changed")
    rows = read_pinned(directory / "train.jsonl", receipt["splits"]["train"]["encoded_sha256"]).splitlines()
    first = []
    for i, raw in enumerate(rows[:4]):
        document = json.loads(raw)
        first.append({"offset": i, "row_sha256": sha256(raw).hexdigest(),
            "id_sha256": sha256(str(document["id"]).encode()).hexdigest(),
            "payload_row_sha256": json_sha(sets["train"].rows[i]),
            "sequence_tokens": len(document["input_ids"]),
            "supervised_tokens": sum(sets["train"].rows[i]["loss_mask"])})
    if len({row["id_sha256"] for row in first}) != 4 or not all(row["supervised_tokens"] > 0 for row in first):
        raise ValueError("The four authentic training rows are not distinct supervised examples")
    return {"verified_train_rows": 256, "verified_dev_rows": 64, "observed_overlap": 0,
            "encoded_train_sha256": receipt["splits"]["train"]["encoded_sha256"],
            "encoded_dev_sha256": receipt["splits"]["dev"]["encoded_sha256"],
            "first_update_rows": first}


class AuditedTrainRows(FrozenTokenDataset):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.actual_calls = []

    def __getitem__(self, index):
        value = super().__getitem__(index)
        self.actual_calls.append({"offset": int(index), "payload_row_sha256": json_sha(self.rows[index])})
        return value
