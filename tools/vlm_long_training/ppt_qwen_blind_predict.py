"""Predict the fixed PPT-01 test set with the original Qwen3-VL and its frozen adapter."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path

from ppt_editable import PROMPT, canonical, records, shared


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def freeze(public, test_sha, media_sha):
    public = public.resolve(strict=True)
    test, media = public/"test.jsonl",public/"images.jsonl"
    if digest(test)!=test_sha or digest(media)!=media_sha:
        raise ValueError("Test or original image manifest no longer matches the frozen claim")
    images = {row["id"]:row["image_sha256"] for row in records(media) if row["split"]=="test"}
    rows = records(test)
    if len(rows)!=64 or len(images)!=64 or len({row["id"] for row in rows})!=len(rows):
        raise ValueError("Expected sixty-four unique original held-out pages")
    for row in rows:
        ident = row["id"]
        image = public/"images"/f"{ident}.png"
        if (set(row)!={"id","messages","images"} or row["messages"]!=[dict(role="user",content=PROMPT)]
                or row["images"]!=[str(image)] or not image.resolve(strict=True).is_relative_to(public)
                or digest(image)!=images[ident]):
            raise ValueError("Answer-free test record or frozen media differs")
    return rows


def reuse_base(receipt_path, receipt_sha, model_sha, test_sha, media_sha, case_rows):
    if digest(receipt_path) != receipt_sha:
        raise ValueError("Original paired prediction receipt changed")
    receipt = json.loads(receipt_path.read_bytes())
    if (receipt["model_config_sha256"], receipt["test_sha256"], receipt["media_sha256"],
            receipt["arms"], receipt["sample_count"], receipt["cap"], receipt["gold_read"]) != (
            model_sha, test_sha, media_sha, ["base", "candidate"], 64, 1024, False):
        raise ValueError("Original base used a different model, blind suite or generation budget")
    base = receipt_path.with_name("base.jsonl")
    content = base.read_bytes()
    if sha256(content).hexdigest() != receipt["predictions_sha256"]["base"]:
        raise ValueError("Original base prediction bytes changed")
    rows = records(base)
    if [row["id"] for row in rows] != [row["id"] for row in case_rows] or any(
            row["finish_reason"] != "stop" or not isinstance(row["prediction"], str)
            or not row["prediction"].strip() for row in rows):
        raise ValueError("Original base does not cover all original prompts with natural stops")
    return content, {"slurm": receipt["slurm"], "prediction_receipt_sha256": receipt_sha}


def predict(model_dir, adapter, case_rows, output, base_content=None, checkpoint_step=2):
    import torch
    from swift.infer_engine import AdapterRequest, InferRequest, RequestConfig, TransformersEngine
    from swift.model import get_model_processor
    from swift.template import get_template

    if not torch.version.hip or torch.cuda.device_count()!=1:
        raise ValueError("Expected one qualified HIP device for both paired arms")
    model, processor = get_model_processor(str(model_dir),model_type="qwen3_vl",load_model=True,
        download_model=False,device_map={"":0},torch_dtype=torch.bfloat16,attn_impl="sdpa")
    if model.config.model_type!="qwen3_vl" or getattr(model,"peft_config",{}):
        raise ValueError("Expected the frozen original Qwen3-VL base with no adapter")
    model.eval().requires_grad_(False)
    template = get_template(processor,template_type="qwen3_vl",max_length=4096,max_pixels=262144,
                            padding_side="right",padding_free=False,truncation_strategy="raise")
    engine = TransformersEngine(model,template=template,max_batch_size=1)
    config = RequestConfig(max_tokens=1024,temperature=0,num_beams=1,n=1,stream=False)
    resolved = engine._prepare_generation_config(config)
    if resolved.do_sample or resolved.num_beams!=1 or resolved.max_new_tokens!=1024:
        raise ValueError("Actual decoding settings changed")
    chosen = AdapterRequest(name=f"ppt01_paired_cp{checkpoint_step}",path=str(adapter))
    outcomes = {}
    for arm, selected in (("base",None),("candidate",chosen)):
        target = output/f"{arm}.jsonl"
        with target.open("xb") as stream:
            if arm == "base" and base_content is not None:
                stream.write(base_content)
                outcomes[arm] = sha256(base_content).hexdigest()
                continue
            for row in case_rows:
                witness = dict(id=row["id"],prediction=None)
                try:
                    inp = InferRequest(messages=row["messages"],images=row["images"])
                    with torch.inference_mode():
                        response, = engine.infer([inp],config,use_tqdm=False,adapter_request=selected)
                    if isinstance(response,Exception):
                        raise response
                    reply, = response.choices
                    text = reply.message.content
                    witness.update(finish_reason=reply.finish_reason,
                                   raw_response=text if isinstance(text,str) else None)
                    if reply.finish_reason=="stop" and isinstance(text,str) and text.strip():
                        if selected and chosen.name not in getattr(engine.model,"peft_config",{}):
                            raise ValueError("The expected frozen adapter did not attach")
                        witness["prediction"] = text
                except (OSError,RuntimeError,ValueError,TypeError,AttributeError) as error:
                    witness.update(finish_reason="error",error=type(error).__name__)
                stream.write(canonical(witness))
                stream.flush()
        outcomes[arm] = digest(target)
    return outcomes


def main():
    ap = ArgumentParser(description=__doc__)
    for name in ("project","public","original_model","training_run","output"):
        ap.add_argument(name,type=Path)
    for name in ("parent","train-step","adapter-sha","adapter-config-sha","test-sha","media-sha","model-config-sha"):
        ap.add_argument("--"+name,required=True)
    ap.add_argument("--checkpoint-step", type=int, default=2)
    ap.add_argument("--reuse-base-receipt", type=Path)
    ap.add_argument("--reuse-base-receipt-sha")
    a = ap.parse_args()
    root = a.project.resolve(strict=True)
    base, public, run = (p.resolve(strict=True) for p in (a.original_model,a.public,a.training_run))
    out = a.output.resolve()
    step = os.environ.get("SLURM_STEP_ID","")
    if (os.environ.get("SLURM_JOB_ID")!=a.parent or not step.isdecimal()
            or not all(p.is_relative_to(root) for p in (base,public,run,out))
            or digest(base/"config.json")!=a.model_config_sha):
        raise ValueError("Expected an exact native evaluation step on the project filesystem")
    shared(out.parent)
    final = json.loads((run/"train-result.json").read_bytes())
    adapter = Path(final["checkpoint"]).resolve(strict=True)
    if (a.checkpoint_step < 1 or (final["slurm"],final["step"])!=(a.train_step,a.checkpoint_step)
            or not adapter.is_relative_to(run) or adapter.name!=f"checkpoint-{a.checkpoint_step}"
            or digest(adapter/"adapter_model.safetensors")!=a.adapter_sha
            or digest(adapter/"adapter_config.json")!=a.adapter_config_sha):
        raise ValueError("The adapter does not bind the named original training step and checkpoint")
    rows = freeze(public,a.test_sha,a.media_sha)
    if bool(a.reuse_base_receipt) != bool(a.reuse_base_receipt_sha):
        raise ValueError("Base reuse requires both the prior receipt and its frozen SHA-256")
    base_content, base_source = None, None
    if a.reuse_base_receipt:
        prior = a.reuse_base_receipt.resolve(strict=True)
        if not prior.is_relative_to(root):
            raise ValueError("Prior base predictions must remain on the project filesystem")
        base_content, base_source = reuse_base(
            prior, a.reuse_base_receipt_sha, a.model_config_sha, a.test_sha, a.media_sha, rows)
    out.mkdir(mode=0o700)
    digests = predict(base,adapter,rows,out,base_content,a.checkpoint_step)
    receipt = dict(schema=1,slurm=a.parent+"."+step,training_step=a.train_step,adapter_sha256=a.adapter_sha,
                   model_config_sha256=a.model_config_sha,
                   test_sha256=a.test_sha,media_sha256=a.media_sha,predictions_sha256=digests,
                   arms=["base","candidate"],sample_count=64,cap=1024,gold_read=False)
    if a.checkpoint_step != 2 or base_source:
        receipt.update(checkpoint_step=a.checkpoint_step, base_source=base_source)
    (out/"prediction-receipt.json").write_bytes(canonical(receipt))


if __name__=="__main__":
    main()
