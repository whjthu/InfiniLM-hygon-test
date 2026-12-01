"""Derive the two-clip encoder from the qualified one-clip native VAE worker."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = ROOT / "code/bw1000/training-hunyuanvideo-abo-vae-encode-v1"
MEDIA = ROOT / "local-only/polyhaven-hunyuan-turntables-train8-dev2-v1"
MEDIA_SHA = "335c32eae431370118473a5ad4c65241269a5cd0bbbd290cefd88aaf9e484030"
STAGE = "75ae5bec7654417eb13ec514daeed7dc"
LABEL = "training-hunyuanvideo-polyhaven-two-native-vae-v1"
RECIPE = "PH_RGB9_NCTHW_BF16_TWO_NATIVE_POSTERIOR_MODE_FP32_SCALED_V1"


MEDIA_DECODER = '''\
def decode_frames(root):
    import numpy as np
    from PIL import Image

    c.require(root.name == "hunyuan-polyhaven-train-two-media-" + MEDIA_STAGE,
              "EXACT_READONLY_TWO_CLIP_MEDIA_ROOT")
    data, summary = [], []
    for record in MEDIA_PINS:
        directory = root / record["asset"]
        clip_raw = c.read(directory / "clip.json", 32_768)
        c.require(c.pin(clip_raw) == record["clip"], "CLIP_PIN")
        clip = json.loads(clip_raw)
        c.require(clip["split"] == "train" and clip["license"] == "CC0-1.0"
                  and clip["asset"] == record["asset"] and clip["caption"] == record["caption"]
                  and (clip["width"], clip["height"], clip["fps"]) == (848, 480, 8)
                  and len(clip["frames"]) == 9, "EXACT_TRAIN_CLIP_SCHEMA")
        frames = []
        for index, item in enumerate(clip["frames"]):
            name = f"frame-{index:02d}.png"
            c.require(item["name"] == name and item["index"] == index and item["azimuth_degrees"] == index * 15,
                      "EXACT_CLIP_TIME_ORDER")
            raw = c.read(directory / name, 2_000_000)
            c.require(c.pin(raw) == item["pin"], "FRAME_PNG_PIN")
            with Image.open(io.BytesIO(raw), formats=("PNG",)) as image:
                c.require(image.mode == "RGB" and image.size == (848, 480)
                          and c.pin(image.tobytes())["SHA256"] == record["decoded_RGB_SHA256"][index],
                          "EXACT_DECODED_RGB_PIN")
                frames.append(np.asarray(image).copy())
        stacked = np.stack(frames)
        c.require(stacked.shape == (9, 480, 848, 3) and stacked.dtype == np.uint8
                  and stacked.flags.c_contiguous, "VAECALLER_THWC_UINT8_CONTRACT")
        data.append(stacked)
        summary.append({**record, "shape_THWC": list(stacked.shape), "dtype": str(stacked.dtype)})
    return data, summary


'''


def exact(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Original bytes changed: {path.name}")
    return raw


def once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected one original integration site: {old[:85]}")
    return source.replace(old, new, 1)


def render():
    records = json.loads(exact(MEDIA / "verified.json", MEDIA_SHA))["clips"]
    pins = [{k: row[k] for k in ("asset", "caption", "clip", "decoded_RGB_SHA256", "prompt_SHA256")}
            for row in records if row["asset"] in {"bolt_cutters_01", "crowbar_01"} and row["split"] == "train"]
    if [row["asset"] for row in pins] != ["bolt_cutters_01", "crowbar_01"]:
        raise ValueError("Unexpected pilot clip identity/order")
    contract = exact(BASE / "contract.py", "f8213f27675aadbd6a53c1acebe5f74e3dc5befbde0d65b57cfd98840577df3f").decode()
    contract = once(contract, 'LABEL="training-hunyuanvideo-abo-vae-encode-v1"', f"LABEL={LABEL!r}")
    contract = once(contract, 'RECIPE="ABO_RGB9_NCTHW_BF16_NATIVE_POSTERIOR_MODE_FP32_SCALED_V1"', f"RECIPE={RECIPE!r}")
    contract = once(contract, 'RENDER_RECEIPT_SHA="0c0749760fcabab3f01be289c1103e1fa47fc167dd736d295cd51f24e7a44b5f"',
                    f"RENDER_RECEIPT_SHA={MEDIA_SHA!r}")
    src = exact(BASE / "worker.py", "ab2c0fc162fb41c558aea87e61e53221b67686ab6126b8047c84758c68e1f1e2").decode()
    src = once(src, "import contract as c\n", f"import contract as c\n\nMEDIA_STAGE={STAGE!r}\nMEDIA_PINS={pins!r}\n")
    begin, end = src.index("def decode_frames("), src.index("def device_context(")
    src = src[:begin] + MEDIA_DECODER + src[end:]
    src = once(src, "def native_encode(frames,asset,source,report):", "def load_native_vae(asset,report):")
    src = once(src, "    with torch.inference_mode():\n        x=(torch.from_numpy(frames)",
               "    return vae,torch,arch\n\n\ndef native_encode(frames,vae,torch,arch,source,report):\n"
               "    with torch.inference_mode():\n        x=(torch.from_numpy(frames)")
    src = once(src, 'report["native_encode_attempts"]=1', 'report["native_encode_attempts"]+=1')
    src = once(src, 'report["actual_native_encode_calls"]=1', 'report["actual_native_encode_calls"]+=1')
    src = once(src, 'planned_frames=9,', 'planned_frames=18,')
    src = once(src, 'planned_candidate_latents=1 if', 'planned_candidate_latents=2 if')
    src = once(src, 'report["validated_frames"]=len(frames)', 'report["validated_frames"]=sum(len(clip) for clip in frames)')
    start = src.index('            payload,report["runtime"]=native_encode(')
    end = src.index('        report.update(passed=True,phase="sealed")', start)
    src = src[:start] + '''\
            vae,torch,arch=load_native_vae(report["asset"],report)
            report["vae_loads"]=1
            report["clips"]=[]
            for record,clip in zip(MEDIA_PINS,frames,strict=True):
                payload,runtime=native_encode(clip,vae,torch,arch,report["source"],report)
                latent=c.payload_summary(payload,c.SHAPE)
                filename=record["asset"]+"."+c.LATENT
                c.require(c.write(out/filename,payload)==latent["payload"],"LATENT_WRITTEN_BYTES")
                report["clips"].append(dict(asset=record["asset"],filename=filename,latent=latent,runtime=runtime))
                report["actual_candidate_latents"]+=1
            c.require(len({row["latent"]["payload"]["SHA256"] for row in report["clips"]})==2,
                      "TWO_UNIQUE_NATIVE_LATENT_PAYLOADS")
''' + src[end:]
    return {"worker.py": src.encode(), "contract.py": contract.encode()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.parent != ROOT / "local-only":
        raise ValueError("Use a fresh private output directory")
    sources = render()
    output.mkdir()
    for name, raw in sources.items():
        compile(raw, name, "exec")
        (output / name).write_bytes(raw)
    worker = runpy.run_path(str(output / "worker.py"))
    # Use the exact local staging structure for the production media decoder.
    media = output / ("hunyuan-polyhaven-train-two-media-" + STAGE)
    media.mkdir()
    from shutil import copyfile

    for record in worker["MEDIA_PINS"]:
        path = media / record["asset"]
        path.mkdir()
        for name in ("clip.json", *(f"frame-{i:02d}.png" for i in range(9))):
            copyfile(MEDIA / "train" / record["asset"] / name, path / name)
    clips, summaries = worker["decode_frames"](media)
    if len(clips) != 2 or sum(len(clip) for clip in clips) != 18:
        raise ValueError("Unexpected preflight frame count")
    receipt = {"sources": {k: sha256(raw).hexdigest() for k, raw in sources.items()},
               "decoded": summaries, "model_loads": 0, "native_calls": 0, "native_latents": 0}
    (output / "result.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n", encoding="utf8")
    print(json.dumps({"source_files": len(sources), "real_train_clips_read": 2, "frames": 18, "native_calls": 0}))


if __name__ == "__main__":
    main()
