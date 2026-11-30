"""Execute the exact native SDXL trainer with a stop after the CP20 save and ledger row."""
from hashlib import sha256
import os
from pathlib import Path
import sys

TRAINER = "cc8bd4a3cdeb890c7ee2f13d8c7d2f1135fcc048c6b4a52dd4bc6beadd72b68f"
INNER = "            if global_step >= args.max_train_steps:\n                break\n"
OUTER = "\n        if accelerator.is_main_process:\n            if args.validation_prompt is not None and epoch % args.validation_epochs == 0:"


def replace_one(source, old, new):
    if source.count(old) != 1:
        raise ValueError("Exact SDXL update-termination anchor differs")
    return source.replace(old, new, 1)


def trainer_patch(raw):
    if sha256(raw).hexdigest() != TRAINER:
        raise ValueError("Original executable HIP trainer bytes differ")
    text = raw.decode()
    return replace_one(replace_one(text, INNER, INNER + "            if global_step == 20:\n                break\n"),
                       OUTER, "\n        if global_step == 20:\n            break\n" + OUTER).encode()


def backend_patch(raw):
    text = raw.decode()
    text = replace_one(text, "    expected = max_steps - resume_step\n",
        "    if (max_steps, resume_step) != (25, 10):\n"
        "        raise ValueError('EXACT_NOMINAL25_CP10_ONLY')\n"
        "    terminal_step = 20\n    expected = terminal_step - resume_step\n")
    text = replace_one(text, "    environment = dict(os.environ)\n",
        "    command.insert(1, config['stop_bootstrap'])\n    environment = dict(os.environ)\n")
    return replace_one(text, "range(resume_step + 1, max_steps + 1)", "range(resume_step + 1, terminal_step + 1)").encode()


def main():
    path = Path(sys.argv[1])
    args = sys.argv[2:]
    if not (os.environ.get("SDXL_SINGLE_DCU_OWNER_REQUEST") and path.is_absolute()
            and path.name == "train_text_to_image_lora_sdxl.py"
            and args.count("--max_train_steps") == 1 and args[args.index("--max_train_steps")+1] == "25"
            and args.count("--gencuda_external_resume_from_checkpoint") == 1
            and Path(args[args.index("--gencuda_external_resume_from_checkpoint")+1]).name == "checkpoint-10"):
        raise ValueError("Exact original native resume arguments required")
    code = compile(trainer_patch(path.read_bytes()), str(path), "exec")
    sys.argv = [str(path), *args]
    sys.path[0] = str(path.parent)
    exec(code, {"__name__": "__main__", "__file__": str(path), "__package__": None, "__spec__": None})


if __name__ == "__main__":
    main()
