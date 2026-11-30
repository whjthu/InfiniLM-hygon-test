"""Narrow final argv/config binding over actual v5 compute run rebind output."""
from pathlib import PurePosixPath
import re

from freeze_inputs import ORIGINAL, need


PLUGIN = "/vizwiz-framework/vlm/runtime/gemma_vizwiz_resume4.py"
CALLBACK = "gemma_vizwiz_resume4_witness"
CP = "/vizwiz-cp3"


def resume_bind(argv, env, config, binding_path, binding_sha, accelerate_skip_sha):
    need(env["NPROC_PER_NODE"] == "8" and config["case"] == "T02.sft"
         and config["request"] != ORIGINAL and re.fullmatch("[a-f0-9]{32}", config["request"])
         and PurePosixPath(binding_path).is_absolute() and
         all(re.fullmatch("[a-f0-9]{64}", pin) for pin in (binding_sha, accelerate_skip_sha)),
         "EXACT_NEW_EIGHT_RANK_VIZWIZ_RESUME_SCOPE")
    argv = list(argv)
    pairs = {"--external_plugins": ("/vizwiz-framework/vlm/runtime/gemma_vizwiz_three_updates.py", PLUGIN),
             "--callbacks": ("gemma_vizwiz_three_updates_witness", CALLBACK)}
    for flag, (old, new) in pairs.items():
        need(argv.count(flag) == 1 and argv[argv.index(flag)+1] == old, "EXACT_V5_ORIGINAL_CALLBACK_CHAIN")
        argv[argv.index(flag)+1] = new
    for name, value in (("--max_steps", "25"), ("--gradient_accumulation_steps", "4"),
                        ("--per_device_train_batch_size", "1"), ("--save_steps", "10")):
        need(argv.count(name) == 1 and argv[argv.index(name)+1] == value, "EXACT_NATIVE_ORIGINAL_RECIPE_CLI")
    normalized = {token.split("=", 1)[0].replace("-", "_").lstrip("_") for token in argv if token.startswith("--")}
    need(not normalized & {"resume_from_checkpoint", "resume_only_model", "ignore_data_skip", "save_only_model"},
         "NO_CONFLICTING_RESUME_SWITCH")
    argv += ["--resume_from_checkpoint", CP, "--resume_only_model", "false", "--ignore_data_skip", "false",
             "--save_only_model", "false"]
    values = dict(config, initialization_mode="FULL_NATIVE_CP3_RESUME", resume4_inputs=binding_path,
                  resume4_inputs_SHA256=binding_sha, accelerate_skip_SHA256=accelerate_skip_sha)
    return argv, dict(env), values
