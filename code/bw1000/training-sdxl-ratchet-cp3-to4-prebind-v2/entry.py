"""Bind the separately sealed zero-GRES first-exposure proof to the actual GPU loader."""
import json
import os
from pathlib import Path
import re

from device_boundary import valid_receipt
from prebind import (CP3_PINS, CP3_RESULT, MINIMUM_STEP_EXCLUSIVE, NODE, NONREPLAY, ORIGINAL, PARENT, PAST_ROLES,
                     PROVIDERS, binding, project, require)


def authority(proof, original, scope):
    probe, row = proof["probe"], proof["accounting"]
    require((probe["scope"], probe["prior_CP3_request"], probe["prior_result_SHA256"]) == (scope, ORIGINAL, CP3_RESULT)
            and re.fullmatch("[a-f0-9]{32}", scope) and scope not in NONREPLAY | {probe["probe_request"]}
            and re.fullmatch("[a-f0-9]{32}", probe["probe_request"]) and probe["probe_request"] not in NONREPLAY
            and probe["prior_CP3_members"] == {name: dict(bytes=size, SHA256=pin)
                                              for name, (size, pin) in CP3_PINS.items()}
            and probe["provider_files"] == {name: dict(bytes=size, SHA256=pin)
                                           for name, (size, pin) in PROVIDERS.items()}
            and (probe["logical_epoch"], probe["skipped_batches"], probe["index_in_loader"], probe["workers"],
                 probe["saved_accelerator_step"], probe["nominal_steps"]) == (1, 0, 0, 2, 0, 25)
            and probe["uninterrupted_metadata_first_epoch"] == PAST_ROLES
            and probe["device_RNG_applied"] is False and probe["actual_optimizer_updates"] == 0
            and valid_receipt(probe.get("device_boundary")),
            "EXACT_CP3_PREBIND_AND_DISTINCT_SCOPE")
    label = "sdxl-ratchet-cp4-prebind-" + probe["probe_request"][:12]
    require(len(row) == 9 and row[0] == probe["actual_zero_GRES_step"] and row[1:4] == [label, "COMPLETED", "0:0"]
            and row[5] == NODE and re.fullmatch(PARENT + r"\.[0-9]+", row[0])
            and int(row[0].split(".")[1]) > MINIMUM_STEP_EXCLUSIVE and row[7] <= row[8]
            and len(row[6].split(",")) == 3
            and set(row[6].split(",")) in ({"cpu=2", "node=1", "mem=16G"}, {"cpu=2", "node=1", "mem=16384M"}),
            "EXACT_INDEPENDENT_PREBIND_ZERO_GRES_TERMINAL")
    resume, continuation = (probe[key] for key in ("resumed_first", "uninterrupted_metadata_first"))
    require(probe["input_drift"] is (resume != continuation) and proof["probe_SHA256"] == original,
            "EXACT_INDEPENDENT_CP4_UNINTERRUPTED_COMPARISON")
    require(probe["input_drift"] is False, "CP4_CONTINUITY_REQUIRES_EXPLICIT_NEW_DRIFT_SCOPE")
    return resume


def load_expected(scope):
    path = Path(os.environ["SDXL_CP4_PREBIND_PROOF"])
    raw, _ = binding(path, os.environ["SDXL_CP4_PREBIND_PROOF_SHA256"])
    wrapper = json.loads(raw)
    source = Path(os.environ["SDXL_CP4_PREBIND_CPU_RESULT"])
    result, pin = binding(source, wrapper["probe_SHA256"])
    require(wrapper["probe"] == json.loads(result), "EXACT_MATCHED_ORIGINAL_PREBIND_RESULT_BYTES")
    return authority(wrapper, pin["SHA256"], scope)


def first_batch(expected, global_step, epoch, first_epoch, skip, index, torch, batch, data, transform, match):
    require((global_step, epoch, first_epoch, skip, index) == (3, 1, 1, 0, 0),
            "EXACT_PRODUCTION_CP3_TO_CP4_FIRST_NATIVE_BATCH")
    actual = project(torch, batch, data, transform, match)
    require(actual == expected, "EXACT_GPU_FIRST_EXPOSURE_MATCHES_ZERO_GRES_PREBIND")
    return actual
