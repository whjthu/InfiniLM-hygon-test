"""Plan and verify a train-only TextVQA teacher cache for a frozen Swift mixture."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import exp, fsum, isclose, isfinite
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_vlm_two_task_mix import digest, pinned


VQA = "scene_text_vqa"
OCR = "regional_ocr"
IDENTITY_FIELDS = {
    "base_config", "base_weight_index", "adapter_config", "adapter_weights",
    "tokenizer", "tokenizer_config", "processor_config", "swift_template", "runtime",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                       separators=(",", ":")) + "\n").encode("utf-8")


def sha_bytes(value):
    return sha256(value).hexdigest()


def is_sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def read_pin(root, item):
    require(set(item) == {"path", "sha256"} and is_sha(item["sha256"]), "Invalid file pin")
    return pinned(root, item["path"], item["sha256"])


def semantic_row(raw):
    row = json.loads(raw)
    image, = row["images"]
    question, answer = row["messages"]
    require((question["role"], answer["role"]) == ("user", "assistant")
            and isinstance(question["content"], str) and question["content"].startswith("<image>")
            and isinstance(answer["content"], str) and answer["content"].strip()
            and re.fullmatch(r"[a-f0-9]{16}\.jpg", Path(image).name),
            "Invalid frozen Swift row")
    # The published mixer rewrites only the image pathname; keep the exact messages.
    return image, sha_bytes(canonical([Path(image).name, row["messages"]]))


def freeze_plan(root, mixture, mixture_sha, spec, spec_sha, identity, identity_sha):
    root = root.resolve(strict=True)
    mixture = pinned(root, mixture, mixture_sha)
    spec = json.loads(pinned(root, spec, spec_sha).read_bytes())
    identity = json.loads(pinned(root, identity, identity_sha).read_bytes())
    require(set(identity) == IDENTITY_FIELDS, "Incomplete teacher, tokenizer or runtime identity")
    for item in identity.values():
        read_pin(root, item)
    receipt = json.loads(mixture.read_bytes())
    require(receipt["contract"] == "balanced-two-image-tasks-v1"
            and spec["schema"] == 1 and receipt["seed"] == spec["seed"],
            "Unexpected frozen mixture")
    require(len(spec["sources"]) == 2 and {item["task"] for item in spec["sources"]} == {VQA, OCR},
            "Expected the TextVQA and regional OCR sources")
    require(receipt["source_receipts"] == {item["task"]: item["sha256"] for item in spec["sources"]},
            "Source receipt differs from the mixture")
    require(all(is_sha(receipt["jsonl_sha256"][split]) for split in ("train", "dev")),
            "Mixture split SHA is malformed")
    train = pinned(root, mixture.parent / "train.jsonl", receipt["jsonl_sha256"]["train"])
    pinned(root, mixture.parent / "dev.jsonl", receipt["jsonl_sha256"]["dev"])
    membership = {}
    for source in spec["sources"]:
        task = source["task"]
        source_receipt = json.loads(read_pin(root, dict(path=source["receipt"], sha256=source["sha256"])).read_bytes())
        original = read_pin(root, dict(path=source["manifests"]["train"],
                                      sha256=source_receipt["jsonl_sha256"]["train"]))
        count = 0
        with original.open("rb") as stream:
            for raw in stream:
                _, key = semantic_row(raw)
                require(membership.setdefault(key, task) == task, "A frozen row occurs in both task sources")
                count += 1
        require(count == source_receipt["rows"]["train"], "Source train count differs")

    pictures = {}
    rows = []
    order = sha256()
    seen = {VQA: 0, OCR: 0}
    with train.open("rb") as stream:
        for ordinal, raw in enumerate(stream):
            image, key = semantic_row(raw)
            task = membership.get(key)
            require(task is not None, "Mixed training row is absent from both pinned source manifests")
            seen[task] += 1
            if task == VQA:
                image = pinned(root, image)
                if image not in pictures:
                    pictures[image] = digest(image)
                row_sha = sha_bytes(raw)
                order.update(canonical([ordinal, row_sha]))
                rows.append(dict(ordinal=ordinal, row_sha256=row_sha, image_sha256=pictures[image]))

    expected = {task: receipt["tasks"][task]["train"]["selected"] for task in (VQA, OCR)}
    require(seen == expected == {VQA: spec["train_rows_per_task"], OCR: spec["train_rows_per_task"]}
            and sum(seen.values()) == receipt["rows"]["train"], "Mixed training task counts differ")
    return dict(schema=1, split="train", task=VQA, mixture_sha256=mixture_sha,
                train_sha256=receipt["jsonl_sha256"]["train"], spec_sha256=spec_sha,
                identity_sha256=identity_sha, row_order_sha256=order.hexdigest(), rows=rows, task_counts=seen)


def visual_sha(pixel_bytes, shape, dtype, image_grid_thw):
    """Hash the actual row's processor outputs before padding or device normalization."""
    item_bytes = {"float32-le": 4, "bfloat16-le": 2}.get(dtype)
    require(item_bytes and len(shape) == 2 and all(type(x) is int and x > 0 for x in shape)
            and len(pixel_bytes) == shape[0] * shape[1] * item_bytes
            and len(image_grid_thw) == 1 and len(image_grid_thw[0]) == 3
            and all(type(x) is int and x > 0 for x in image_grid_thw[0]), "Invalid Qwen vision tensors")
    t, h, w = image_grid_thw[0]
    require(t * h * w == shape[0], "Vision patches do not match the image grid")
    return sha_bytes(canonical(dict(pixels_sha256=sha_bytes(pixel_bytes), dtype=dtype,
                                    shape=list(shape), grid=list(image_grid_thw[0]))))


def encode_binding(plan_sha, entry, raw_row, actual_image_sha, vision_sha, input_ids, labels, vocab_size):
    """Bind the unpadded full input and the next-token positions of supervised tokens."""
    require(is_sha(plan_sha) and type(entry["ordinal"]) is int and entry["ordinal"] >= 0,
            "Invalid training plan or row ordinal")
    require(entry["row_sha256"] == sha_bytes(raw_row) and is_sha(actual_image_sha) and is_sha(vision_sha)
            and entry["image_sha256"] == actual_image_sha, "Cached row or photo has changed")
    require(type(vocab_size) is int and vocab_size > 1 and 1 < len(input_ids) == len(labels) <= 4096,
            "Invalid unpadded token geometry")
    require(all(type(token) is int and 0 <= token < vocab_size for token in input_ids)
            and all(type(label) is int and (label == -100 or label == token)
                    for token, label in zip(input_ids, labels)), "Invalid Qwen target IDs or ignore mask")
    positions = [index - 1 for index, label in enumerate(labels) if label != -100]
    require(positions and positions[0] >= 0, "No valid causal supervision")
    return dict(plan_sha256=plan_sha, ordinal=entry["ordinal"], vocab_size=vocab_size, positions=positions,
                tokens_sha256=sha_bytes(canonical(list(input_ids))), labels_sha256=sha_bytes(canonical(list(labels))),
                vision_sha256=vision_sha)


def load_record(path, expected_sha, binding, top_k):
    """Validate cached teacher log-mass in sorted token-ID buckets plus their complement."""
    raw = path.read_bytes()
    require(is_sha(expected_sha) and sha_bytes(raw) == expected_sha, "Teacher cache bytes changed")
    row = json.loads(raw)
    require(row.get("schema") == 1 and row.get("binding") == binding,
            "Teacher cache does not match the exact encoded training example")
    units = row["buckets"]
    vocab = binding["vocab_size"]
    require(type(top_k) is int and 0 < top_k < vocab and len(units) == len(binding["positions"]),
            "Teacher cache bucket shape differs")
    for unit in units:
        ids = unit["token_ids"]
        logs = unit["log_mass"]
        require(len(ids) == top_k and all(type(token) is int and 0 <= token < vocab for token in ids)
                and ids == sorted(set(ids)), "Duplicated, unordered or invalid teacher token IDs")
        require(len(logs) == top_k + 1 and all(type(x) in (float, int) and isfinite(x) and x <= 0 for x in logs)
                and isclose(fsum(exp(x) for x in logs), 1.0, rel_tol=1e-6),
                "Teacher probabilities including the complement must normalize")
    return units


def combine_loss(base_loss, weight, compute_penalty):
    """Keep the original Swift loss object and skip all teacher work at zero weight."""
    require(type(weight) in (int, float) and isfinite(weight) and weight >= 0,
            "Invalid retention weight")
    if weight == 0:
        return base_loss
    return base_loss + weight * compute_penalty()


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ("project", "mixture", "spec", "identity", "output"):
        parser.add_argument(key, type=Path)
    for key in ("mixture", "spec", "identity"):
        parser.add_argument(f"--{key}-sha256", required=True)
    parser.add_argument("--expected-row-order-sha256", required=True)
    args = parser.parse_args()
    project = args.project.resolve(strict=True)
    output = (project / args.output).resolve()
    require(output.is_relative_to(project), "Cache plan must remain on the shared project")
    plan = freeze_plan(project, args.mixture, args.mixture_sha256, args.spec, args.spec_sha256,
                       args.identity, args.identity_sha256)
    require(plan["row_order_sha256"] == args.expected_row_order_sha256, "Recovered training row order differs")
    data = canonical(plan)
    with output.open("xb") as stream:
        stream.write(data)
    print(json.dumps(dict(plan_sha256=sha_bytes(data), rows=len(plan["rows"]), tasks=plan["task_counts"])))


if __name__ == "__main__":
    main()
