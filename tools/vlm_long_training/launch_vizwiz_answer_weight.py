"""Run the original VizWiz launcher with native nonbinary Swift loss scaling enabled."""

from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys

from vizwiz_answer_weight_data import STRATEGY


ORIGINAL = "incoming/gemma-eurosat-full-horizon-pilot-7cb1fc0c89e5/tools/vlm_long_training/launch.py"
ORIGINAL_SHA = "084b9d7aee4fede479ca0b6bdcb56e65572ad9ac39a48d734a8dcca6163aaff8"


def run():
    if len(sys.argv) < 7 or sys.argv[1] not in {"train", "worker", "preflight"} or sys.argv[2] != "gemma":
        raise ValueError("Expected the original Gemma train, worker, or preflight argument shape")
    work = Path(sys.argv[3]).resolve(strict=True)
    project = Path(sys.argv[4]).resolve(strict=True)
    if not work.is_relative_to(project) or work == project:
        raise ValueError("Training must use the distinct shared output scope")
    data = json.loads((work / "data/data.json").read_bytes())
    weight = data.get("response_weight", {})
    if weight.get("strategy") != STRATEGY or weight.get("scale") != 1.5 or weight.get("rows") != 8974:
        raise ValueError("The run does not bind the frozen response-weight dataset")
    path = (project / ORIGINAL).resolve(strict=True)
    if not path.is_relative_to(project) or sha256(path.read_bytes()).hexdigest() != ORIGINAL_SHA:
        raise ValueError("The frozen VizWiz training implementation changed")
    spec = importlib.util.spec_from_file_location("vizwiz_frozen_launcher", path)
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    previous_file, previous_argv = native.__file__, native.swift_argv

    def swift_argv(*args, **kwargs):
        # Default Swift may discard non-binary weights unless this flag is explicit.
        return [*previous_argv(*args, **kwargs), "--is_binary_loss_scale", "false"]

    try:
        native.swift_argv = swift_argv
        native.__file__ = str(Path(__file__).resolve(strict=True))
        native.main()
    finally:
        native.swift_argv, native.__file__ = previous_argv, previous_file


if __name__ == "__main__":
    run()
