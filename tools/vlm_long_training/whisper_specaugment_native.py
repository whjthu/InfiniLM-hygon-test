"""Run the frozen Whisper loop with one explicitly pinned frequency-mask intervention."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys

from whisper_frequency_mask import POLICY, train_encoder


def run():
    parser = ArgumentParser(add_help=False)
    parser.add_argument("phase", choices=("verify-dose", "pipeline", "rank"))
    parser.add_argument("project", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--plan-sha256", required=True)
    args, _ = parser.parse_known_args()
    project = args.project.resolve(strict=True)
    plan = (project / args.plan).resolve(strict=True)
    if not plan.is_relative_to(project):
        raise ValueError("Expected the independently reviewed training plan inside the shared project")
    raw = plan.read_bytes()
    if sha256(raw).hexdigest() != args.plan_sha256:
        raise ValueError("The frequency-mask plan changed")
    case = json.loads(raw)
    method = case["frequency_augmentation"]
    if (method["policy"] != POLICY or case["output_root"] != method["unique_output_root"]
            or case["output_root"] == method["original_control_root"] or {"release20k"} != set(method["arms"])):
        raise ValueError("The original unmasked control and the frequency-masked run must be isolated")
    from whisper_matched_sampler import ARMS

    if args.phase != "verify-dose":
        arm = ArgumentParser(add_help=False)
        arm.add_argument("--arm", choices=ARMS, required=True)
        placement, _ = arm.parse_known_args()
        if placement.arm not in method["arms"]:
            raise ValueError("Only the fixed 20k arm is authorized")
    source = Path(__file__).parent / "whisper_matched_train.py"
    own = Path(__file__).resolve(strict=True)
    for item in (source, Path(__file__).with_name("whisper_frequency_mask.py"), own):
        if sha256(item.read_bytes()).hexdigest() != method["source_sha256"][item.name]:
            raise ValueError("Frozen runner or frequency masking source changed")
    import whisper_matched_train as engine

    if Path(engine.__file__).resolve(strict=True) != source.resolve(strict=True):
        raise ValueError("Unexpected Whisper training provider")
    # The frozen scheduler passes its entry file to torchrun, so rank processes re-enter this wrapper.
    # Override both names only for this process and restore them if the caller embeds the entry.
    original_entry, original_encode = engine.__file__, engine.encode_pinned
    try:
        engine.__file__ = str(own)
        engine.encode_pinned = train_encoder(original_encode)
        engine.main()
    finally:
        engine.__file__, engine.encode_pinned = original_entry, original_encode


if __name__ == "__main__":
    run()
