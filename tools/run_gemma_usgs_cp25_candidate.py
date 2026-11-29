"""Run the verified Gemma USGS domain candidate on one allocated HIP device."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


ADAPTER_MEMBERS = {
    "adapter_config.json": (
        1177, "3453c728728e4eefb7704b62a4e727278f4ebdf9a94f98b67ba146c8be9a16bc"
    ),
    "adapter_model.safetensors": (
        119280712, "5c130885be6edaa0541d337d5e0e166d5cdb1b53d72eae1180009f2791e7ee05"
    ),
}


def verify_adapter(root):
    for name, (size, expected) in ADAPTER_MEMBERS.items():
        path = root / name
        if path.stat().st_size != size:
            raise ValueError(f"Unexpected {name} size")
        digest = sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"Unexpected {name} SHA-256")


def infer(base, adapter, image, question):
    import torch
    from swift.infer_engine import AdapterRequest, InferRequest, RequestConfig, TransformersEngine
    from swift.model import get_model_processor
    from swift.template import get_template

    if not torch.version.hip or torch.version.cuda or torch.cuda.device_count() != 1:
        raise RuntimeError("One allocated HIP device must be visible")
    torch.cuda.set_device(0)
    model, processor = get_model_processor(
        str(base), model_type="gemma3_vision", load_model=True, download_model=False,
        device_map={"": 0}, torch_dtype=torch.bfloat16, attn_impl="sdpa",
    )
    template = get_template(
        processor, template_type="gemma3_vision", max_length=512, max_pixels=262144,
        padding_side="right", padding_free=False, truncation_strategy="raise",
    )
    engine = TransformersEngine(model, template=template, max_batch_size=1)
    config = RequestConfig(
        max_tokens=256, temperature=0, num_beams=1, n=1, stream=False, return_details=True, stop=[],
    )
    request = InferRequest(
        messages=[{"role": "user", "content": f"<image>\n{question}\nRespond as FINAL: <answer>."}],
        images=[str(image)],
    )
    response, = engine.infer(
        [request], config, use_tqdm=False,
        adapter_request=AdapterRequest(name="gemma_usgs_domain_cp25", path=str(adapter)),
    )
    if isinstance(response, BaseException):
        raise response
    choice, = response.choices
    return {"text": choice.message.content, "finish_reason": choice.finish_reason}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true", help="Check both saved adapter files without loading a model")
    parser.add_argument("--base-dir", type=Path)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--question")
    args = parser.parse_args()
    if not args.verify_only and (
        args.base_dir is None or not args.base_dir.is_dir()
        or args.image is None or not args.image.is_file()
        or not args.question or not args.question.strip()
    ):
        parser.error("Inference requires an existing base directory, an existing image, and a question")
    verify_adapter(args.adapter_dir)
    result = ({"adapter_verified": True} if args.verify_only
              else infer(args.base_dir, args.adapter_dir, args.image, args.question))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
