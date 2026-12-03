"""Validate the rendered MiniCPM qualification settings before acquiring devices."""

from pathlib import Path


def check(case, worker, swift_args):
    ranks = len(case["nodes"]) * 8
    updates = case["pilot_updates"]
    batch = case["global_batch"]
    if (case["production_inventory"] is not False or not ranks or type(batch) is not int or batch < ranks
            or batch % ranks or type(updates) is not int or not 0 < updates < case["save_steps"]
            or worker.get("pilot_updates") != updates or worker.get("pilot_global_batch") != batch
            or worker.get("steps") != case["steps"] or worker.get("nodes") != case["nodes"]):
        raise ValueError("Worker configuration lost the approved MiniCPM qualification limits")

    def arg(name):
        indexes = [i for i, value in enumerate(swift_args) if value == name]
        if len(indexes) != 1 or indexes[0] + 1 == len(swift_args):
            raise ValueError(f"Missing or duplicated MiniCPM qualification argument {name}")
        return swift_args[indexes[0] + 1]

    if (arg("--max_steps") != str(case["steps"]) or arg("--gradient_accumulation_steps") != str(batch // ranks)
            or arg("--callbacks") != "minicpm_long_progress" or arg("--remove_unused_columns") != "false"
            or Path(arg("--external_plugins")).name != "minicpm_progress.py"):
        raise ValueError("Rendered MiniCPM callback, horizon or microbatch disagrees with the qualification")
