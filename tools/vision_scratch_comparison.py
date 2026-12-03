"""Train scratch Gemma 3 and Qwen3-VL architectures on one frozen RGB split."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import subprocess
from time import monotonic


def digest(path):
    value = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


def verified(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Frozen file differs: {path.name}")
    return path


def records(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def write(path, document):
    with path.open("x", encoding="utf-8") as file:
        json.dump(document, file, ensure_ascii=False, sort_keys=True, allow_nan=False)
        file.write("\n")


def read_split(project, plan, name):
    root = project / plan["release"]
    rows = records(verified(root / f"{name}.jsonl", plan["files"][name]))
    result = []
    ids, media = set(), set()
    for row in rows:
        [image] = row["images"]
        image = Path(image).resolve(strict=True)
        roles = [entry["role"] for entry in row["messages"]]
        expected = ["user"] if name == "test" else ["user", "assistant"]
        if roles != expected or not image.is_relative_to(project) or row["id"] in ids or image in media:
            raise ValueError(f"Unexpected rows, repeated media or an answer on the prediction side: {name}")
        ids.add(row["id"])
        media.add(image)
        label = None if name == "test" else plan["classes"].index(row["messages"][1]["content"].strip())
        result.append((row["id"], image, label))
    if len(result) != plan["counts"][name]:
        raise ValueError("Frozen data denominator changed")
    return result


def model_factory(family, torch):
    from torch import nn
    from transformers import Gemma3Config, Gemma3Model, Qwen3VLConfig, Qwen3VLModel

    text = dict(vocab_size=512, hidden_size=128, intermediate_size=384, num_hidden_layers=4,
                num_attention_heads=4, num_key_value_heads=2, head_dim=32, max_position_embeddings=256,
                pad_token_id=0, use_cache=False)
    if family == "gemma3":
        config = Gemma3Config(text_config=dict(text, query_pre_attn_scalar=32, sliding_window=128,
                                             layer_types=["sliding_attention"] * 3 + ["full_attention"]),
                              vision_config=dict(hidden_size=128, intermediate_size=384, num_hidden_layers=4,
                                                 num_attention_heads=4, image_size=64, patch_size=8),
                              mm_tokens_per_image=16, image_token_index=4, boi_token_index=5, eoi_token_index=6)
        model_type = Gemma3Model
    elif family == "qwen3-vl":
        config = Qwen3VLConfig(text_config=dict(text, rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                                                                      "mrope_section": [5, 5, 6]}),
                               vision_config=dict(depth=4, hidden_size=128, intermediate_size=384, num_heads=4,
                                                  patch_size=8, temporal_patch_size=2, spatial_merge_size=2,
                                                  out_hidden_size=128, num_position_embeddings=64,
                                                  deepstack_visual_indexes=[1, 3]),
                               image_token_id=4, vision_start_token_id=5, vision_end_token_id=6, video_token_id=7)
        model_type = Qwen3VLModel
    else:
        raise ValueError("Unknown experiment architecture")
    config._attn_implementation = "eager"

    class Classifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = model_type(config)
            self.classifier = nn.Linear(text["hidden_size"], 10)
            self.register_buffer("prompt", torch.tensor([2, 5, *([4] * 16), 6,
                                                        *(16 + b for b in b"land use class")]))

        def forward(self, rgb):
            count = rgb.shape[0]
            ids = self.prompt.expand(count, -1)
            types = (ids == 4).int()
            inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "use_cache": False}
            if family == "gemma3":
                inputs.update(pixel_values=rgb, token_type_ids=types)
            else:
                # Native patch order groups adjacent 2x2 patches before the spatial merger.
                tiles = rgb.reshape(count, 3, 4, 2, 8, 4, 2, 8).permute(0, 2, 5, 3, 6, 1, 4, 7)
                patches = tiles.unsqueeze(-3).expand(-1, -1, -1, -1, -1, -1, 2, -1, -1)
                grid = torch.tensor([[1, 8, 8]], dtype=torch.long, device=rgb.device).expand(count, -1).contiguous()
                inputs.update(pixel_values=patches.reshape(count * 64, 384), image_grid_thw=grid,
                              mm_token_type_ids=types)
            features = self.backbone(**inputs).last_hidden_state[:, -1, :]
            return self.classifier(features), features

    return Classifier(), config


def tensor_hash(model):
    state = sha256()
    for name, value in model.named_parameters():
        state.update(name.encode() + b"\0")
        state.update(value.detach().cpu().contiguous().float().numpy().tobytes())
    return state.hexdigest()


def images_batch(rows, cache, device):
    import numpy as np
    from PIL import Image
    import torch

    images = []
    for _, path, _ in rows:
        if path not in cache:
            with Image.open(path) as image:
                cache[path] = np.asarray(image.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)).copy()
        images.append(cache[path])
    data = torch.from_numpy(np.stack(images)).to(device=device, dtype=torch.float32)
    return data.permute(0, 3, 1, 2).contiguous().div_(127.5).sub_(1)


def contrastive(features, target, torch):
    z = torch.nn.functional.normalize(features.float(), dim=-1)
    similarities = z @ z.T / 0.2
    diagonal = torch.eye(len(target), dtype=torch.bool, device=target.device)
    positives = target[:, None].eq(target) & ~diagonal
    log_total = similarities.masked_fill(diagonal, -torch.inf).logsumexp(dim=1)
    return (log_total - similarities.masked_fill(~positives, 0).sum(dim=1) / positives.sum(dim=1)).mean()


def evaluate(model, rows, cache, device, torch, width, output):
    model.eval()
    correct = 0
    with torch.inference_mode(), output.open("x", encoding="utf-8") as stream:
        for start in range(0, len(rows), width):
            chunk = rows[start:start + width]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = model(images_batch(chunk, cache, device))
            if not torch.isfinite(logits).all():
                raise ValueError("Evaluation produced nonfinite predictions")
            for (key, _, target), predicted in zip(chunk, logits.argmax(dim=1).tolist(), strict=True):
                correct += target == predicted
                stream.write(json.dumps({"id": key, "prediction": predicted}) + "\n")
    return correct


def make_objective(method, settings, torch):
    cross_entropy = torch.nn.functional.cross_entropy
    if method in {"cross_entropy", "mixup", "cutmix"}:
        return lambda logits, features, target, ce: (ce, ce.new_zeros(()))
    if method == "cross_entropy_supcon":
        def combined(logits, features, target, ce):
            aux = contrastive(features, target, torch)
            return ce + 0.25 * aux, aux

        return combined
    if method == "cross_entropy_label_smoothing":
        epsilon = settings["epsilon"]
        if not 0 < epsilon < 1:
            raise ValueError("Expected label smoothing epsilon between zero and one")

        def smoothed(logits, features, target, ce):
            return cross_entropy(logits, target, label_smoothing=epsilon), ce.new_zeros(())

        return smoothed
    if method == "multiclass_focal":
        gamma = settings["gamma"]
        if not 0 < gamma <= 5:
            raise ValueError("Expected a focal exponent in (0, 5]")

        def focal(logits, features, target, ce):
            negative_log_p = cross_entropy(logits, target, reduction="none")
            return (negative_log_p * (-torch.expm1(-negative_log_p)).pow(gamma)).mean(), ce.new_zeros(())

        return focal
    raise ValueError("Unknown controlled training objective")


def cutmix_rectangle(height, width, original_fraction, center_y, center_x):
    replace_fraction = math.sqrt(1.0 - original_fraction)
    patch_h, patch_w = round(height * replace_fraction), round(width * replace_fraction)
    y0, x0 = max(0, center_y - patch_h // 2), max(0, center_x - patch_w // 2)
    y1 = min(height, center_y + (patch_h + 1) // 2)
    x1 = min(width, center_x + (patch_w + 1) // 2)
    retained = 1.0 - (y1 - y0) * (x1 - x0) / (height * width)
    return (y0, y1, x0, x1), retained


def augment(method, settings, randomizer, images, targets, torch):
    alpha = settings["alpha"]
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("Expected a positive finite beta shape")
    shuffled = list(range(len(targets)))
    randomizer.shuffle(shuffled)
    order = torch.tensor(shuffled, dtype=torch.long, device=targets.device)
    other = images.index_select(0, order)
    fraction = randomizer.betavariate(alpha, alpha)
    if method == "mixup":
        images = images.lerp(other, 1.0 - fraction)
    else:
        height, width = images.shape[-2:]
        (y0, y1, x0, x1), fraction = cutmix_rectangle(
            height, width, fraction, randomizer.randrange(height), randomizer.randrange(width))
        images[:, :, y0:y1, x0:x1] = other[:, :, y0:y1, x0:x1]
    return images, targets.index_select(0, order), fraction


def train(project, plan, family, method, output):
    import torch
    from safetensors.torch import save_file

    if (os.environ.get("SLURM_JOB_ID") != plan["parent"] or not os.environ.get("SLURM_STEP_ID", "").isdecimal()
            or torch.cuda.device_count() != 1 or torch.version.hip != plan["hip"]):
        raise ValueError("Expected one native owned DCU and the fixed DTK runtime")
    settings = plan.get("objective_settings", {}).get(method, {})
    objective = make_objective(method, settings, torch)
    uses_mixing = method in {"mixup", "cutmix"}
    verified(project / plan["release"] / "receipt.json", plan["receipt_sha256"])
    training, dev, test = [read_split(project, plan, name) for name in ("train", "dev", "test")]
    paths = [{row[1] for row in split} for split in (training, dev, test)]
    if paths[0] & paths[1] or paths[0] & paths[2] or paths[1] & paths[2]:
        raise ValueError("Input paths overlap the official holdout")
    classes = defaultdict(list)
    for row in training:
        classes[row[2]].append(row)
    if len(classes) != len(plan["classes"]) or min(map(len, classes.values())) < 2:
        raise ValueError("A class cannot supply a paired contrastive batch")
    device = torch.device("cuda", 0)
    torch.manual_seed(plan["seed"])
    model, config = model_factory(family, torch)
    initialization = tensor_hash(model)
    params = sum(value.numel() for value in model.parameters())
    model.to(device).train()
    optim = torch.optim.AdamW(model.parameters(), lr=plan["learning_rate"], weight_decay=0.05)
    randomizer = random.Random(plan["seed"])
    augmentation_randomizer = random.Random(settings.get("augmentation_seed", plan["seed"]))
    selected = sha256()
    cache = {}
    output.mkdir(mode=0o700)
    native = f'{plan["parent"]}.{os.environ["SLURM_STEP_ID"]}'
    write(output / "train-intent.json", dict(step=native, family=family, method=method,
                                             parameters=params, initialization_sha256=initialization,
                                             pretrained_weights_loaded=False, config=config.to_dict()))
    start = monotonic()
    with (output / "loss.jsonl").open("x", encoding="utf-8") as progress:
        for step in range(1, plan["updates"] + 1):
            batch = [row for key in sorted(classes) for row in randomizer.sample(classes[key], 2)]
            randomizer.shuffle(batch)
            selected.update(json.dumps([row[0] for row in batch], separators=(",", ":")).encode())
            target = torch.tensor([row[2] for row in batch], dtype=torch.long, device=device)
            fraction = min(step / 20, 1.0) * (0.1 + 0.9 * (1 + math.cos(math.pi * step / plan["updates"])) / 2)
            for group in optim.param_groups:
                group["lr"] = plan["learning_rate"] * fraction
            optim.zero_grad(set_to_none=True)
            images = images_batch(batch, cache, device)
            if uses_mixing:
                images, other_target, original_fraction = augment(
                    method, settings, augmentation_randomizer, images, target, torch)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, features = model(images)
            logits = logits.float()
            ce = torch.nn.functional.cross_entropy(logits, target)
            loss, aux = objective(logits, features, target, ce)
            mixing = {}
            if uses_mixing:
                other_ce = torch.nn.functional.cross_entropy(logits, other_target)
                loss = ce * original_fraction + other_ce * (1.0 - original_fraction)
                mixing = {"original_label_fraction": original_fraction}
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            if not torch.isfinite(loss) or not grad > 0:
                raise ValueError("Training did not produce a finite nonzero gradient")
            optim.step()
            progress.write(json.dumps({"global_step": step, "loss": float(loss.detach()), "ce": float(ce.detach()),
                                       "auxiliary": float(aux.detach()), "grad_norm": float(grad), "batch": len(batch),
                                       "learning_rate": optim.param_groups[0]["lr"], **mixing}, allow_nan=False) + "\n")
            progress.flush()
    final = tensor_hash(model)
    if final == initialization:
        raise ValueError("No model parameter actually changed")
    weights = output / "model.safetensors"
    save_file({name: value.detach().cpu().contiguous() for name, value in model.state_dict().items()}, str(weights))
    dev_correct = evaluate(model, dev, cache, device, torch, 40, output / "dev-predictions.jsonl")
    del training[:]
    evaluate(model, test, cache, device, torch, 40, output / "test-predictions.jsonl")
    write(output / "train-result.json", {"step": native, "family": family, "method": method, "parameters": params,
           "actual_updates": plan["updates"], "sample_draws": plan["updates"] * 20, "sample_order_sha256": selected.hexdigest(),
           "initialization_sha256": initialization, "final_parameter_sha256": final, "weights_sha256": digest(weights),
           "dev_correct": dev_correct, "dev_planned": len(dev), "test_planned": len(test), "gold_read": False,
           "test_predictions_sha256": digest(output / "test-predictions.jsonl"), "wall_seconds": monotonic() - start})


def score(project, plan, root):
    release = project / plan["release"]
    expected = {row[0] for row in read_split(project, plan, "test")}
    work = {}
    fresh = {key: (root / key, *descriptor, None) for key, descriptor in plan["arms"].items()}
    references = plan.get("score_references", {})
    if references.keys() & fresh.keys():
        raise ValueError("An immutable reference cannot replace a new arm")
    reused = {key: (project / reference["run"], *reference["arm"], reference)
              for key, reference in references.items()}
    for key, (run, family, method, reference) in (fresh | reused).items():
        result_file = run / "train-result.json"
        if reference:
            verified(result_file, reference["result_sha256"])
        result = json.loads(result_file.read_bytes())
        native = result["step"]
        if reference and native != reference["step"]:
            raise ValueError("The original reference Slurm step changed")
        command = ["sacct", "-nP", "-j", native, "-o", "JobIDRaw,State,ExitCode"]
        if f"{native}|COMPLETED|0:0" not in subprocess.check_output(command, text=True, timeout=15).splitlines():
            raise ValueError("Native training and prediction did not finish cleanly")
        observed = records(verified(run / "test-predictions.jsonl", result["test_predictions_sha256"]))
        guesses = {row["id"]: row["prediction"] for row in observed}
        if (result["gold_read"] is not False or (result["family"], result["method"]) != (family, method)
                or result["actual_updates"] != plan["updates"] or guesses.keys() != expected
                or len(guesses) != len(observed) or any(not 0 <= k < len(plan["classes"]) for k in guesses.values())):
            raise ValueError("Prediction coverage or experiment identity differs")
        work[key] = result, guesses
    common = {row[0]["sample_order_sha256"] for row in work.values()}
    if len(common) != 1:
        raise ValueError("Each method must consume the same per-step draw sequence")
    for family in {result["family"] for result, _ in work.values()}:
        if len({r["initialization_sha256"] for r, _ in work.values() if r["family"] == family}) != 1:
            raise ValueError("The two methods did not start from exactly identical random weights")
    raw = records(verified(release / "gold.private.jsonl", plan["files"]["gold"]))
    gold = {row["id"]: plan["classes"].index(row["label"]) for row in raw}
    if gold.keys() != expected or len(gold) != len(raw):
        raise ValueError("Frozen scorer labels do not match the prediction denominator")
    outcomes = {}
    for key, (result, guesses) in work.items():
        matrix = Counter((truth, guesses[qid]) for qid, truth in gold.items())
        correct = sum(matrix[i, i] for i in range(len(plan["classes"])))
        per_class, f1 = {}, []
        for i, name in enumerate(plan["classes"]):
            count = sum(v for (truth, _), v in matrix.items() if truth == i)
            predicted = sum(v for (_, guess), v in matrix.items() if guess == i)
            per_class[name] = {"correct": matrix[i, i], "planned": count, "predicted": predicted}
            f1.append(2 * matrix[i, i] / (count + predicted))
        outcomes[key] = {**result, "correct": correct, "test_accuracy": correct / len(gold),
                         "macro_f1": sum(f1) / len(f1), "per_class": per_class}
    write(root / "independent-score.json", {"images": len(gold), "scores": outcomes,
                                            "sample_order_sha256": next(iter(common)), "pretrained_weights_loaded": False})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "score"))
    parser.add_argument("project", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("plan_sha256")
    parser.add_argument("output", type=Path)
    parser.add_argument("--arm")
    args = parser.parse_args()
    plan = json.loads(verified(args.plan, args.plan_sha256).read_bytes())
    if args.action == "train":
        family, method = plan["arms"][args.arm]
        train(args.project.resolve(strict=True), plan, family, method, args.output)
    else:
        score(args.project.resolve(strict=True), plan, args.output)


if __name__ == "__main__":
    main()
