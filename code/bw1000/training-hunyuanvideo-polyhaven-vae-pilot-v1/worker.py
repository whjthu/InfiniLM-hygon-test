"""Inspect or encode the exact rendered ABO clip through the deployed native VAE."""

import argparse
from hashlib import sha256
import inspect
import io
import json
import os
from pathlib import Path
import re
import signal
import socket
import struct
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
import contract as c

MEDIA_STAGE='75ae5bec7654417eb13ec514daeed7dc'
MEDIA_PINS=[{'asset': 'bolt_cutters_01', 'caption': 'A single bolt cutter in a neutral studio as the camera orbits around it.', 'clip': {'SHA256': '444a438b06e751c4d1f04d25a524ff4e5d6d96d20c45d21431d0230f7e60f3ee', 'bytes': 8148}, 'decoded_RGB_SHA256': ['141be4ec70e5450e4a9c9d8bf0d9617ec4300d606bf41be7cfee03f679cce699', '5d44af3682c5308f6dd9afe3e65e93f7980bbadb6d71c0b9b883125d039b61af', '1228330810a9e856159f841dc3a715a06e68266e53ef74e5193b143e49cda740', 'd79bf4a24e217869ee220165cd7207dbedc6b3892e4027cb8296c7b7feec9524', '5185902fc15d5b12b4b1b49ea3f20ca39413c383a263acfc2d2bf90fcd91fa1e', '7b614bc20f5b8d006f1b21d692d6235f50d160ecf75e72f5b39e7c5b8037b825', '4aabfd9093e41feba7a87e23e69242b31dc1568f8b2b93b776f1acd055d288b2', 'ca4e5ce390c35c117e75a26834a3a3889cffb13c9f016ad325661296534e4328', 'e97658c1fe6c7930d59e7f1f1970251de68945a468d0c31c6a650d57d1dd7d56'], 'prompt_SHA256': '0deca28ed41564fc4d23233498c08293b30f3f3f94aed775941665ae4d7aefd0'}, {'asset': 'crowbar_01', 'caption': 'A single crowbar in a neutral studio as the camera orbits around it.', 'clip': {'SHA256': 'b29955d6acff073f74888c080209f1adbbac5267ba304d480973100bf501d561', 'bytes': 8116}, 'decoded_RGB_SHA256': ['9f7276e2a7a9e576c819ebc35b8257bb900b6bb2f783854fda4ce35f8848e5dd', 'd78b362c90081042fbb24970860310ce6c3be4976e6d7d7bff4d80e13400ffe5', '4c89144c74456f3417f88d84457857e9a363eca95c156fe2dcbaeac7334ee6ee', '70ceed5906ffdeadd120d22c24f93def17680f43235b643a21c89b5bb97ae2d9', 'c44ffafb30a5199d9f4ca0c09452e63b51052f7a7eb550f2be6a24b945fa8909', '0ecf014a8e3ddc722a8d8f64589bc7fa7a99575275c26dbbd138ae638f8fedce', '2fb1ca527fd3e0c4d80bf38781dfc6cb03825f71c5a5717d5edf073f05d86e81', 'ff5d0aa433bbdae7dd08b81dc2dda09aedb22798bf47e295e409cfcc1d865f4d', '72e8b69585b2ca4da3eb85b0a94c7c467ba894f809748802ffc7a3e82e6f009f'], 'prompt_SHA256': '0fda802b094188be3aeb5dbb2c8075abf200f49a3dced950c55dbde07b308bff'}]


def placement(a):
    env=os.environ
    numeral=env.get("SLURM_STEP_ID","")
    c.require(re.fullmatch(r"[a-z][a-z0-9]{2,20}",a["node"]) is not None
              and re.fullmatch(r"[0-9]+",a["parent"]) is not None and re.fullmatch("[0-9]+",numeral)
              and env.get("SLURM_JOB_ID")==a["parent"] and socket.gethostname().split(".")[0]==a["node"]
              and all(env.get(k)=="1" for k in ("HF_HUB_OFFLINE","TRANSFORMERS_OFFLINE")),
              "EXACT_NUMERIC_OFFLINE_ALLOCATION")
    if a["mode"]=="inspect":
        c.require(env.get("SLURM_STEP_GPUS","") in ("","none","N/A","(null)")
            and all(env.get(k,"0") in ("","0","(null)") for k in ("SLURM_GPUS_PER_TASK","SLURM_GPUS_ON_NODE"))
            and not re.search("gpu|dcu",env.get("SLURM_TRES_PER_TASK",""),re.I)
            and all(env.get(k)=="-1" for k in ("CUDA_VISIBLE_DEVICES","HIP_VISIBLE_DEVICES","ROCR_VISIBLE_DEVICES")),
            "EXACT_ZERO_GRES_VISIBILITY")
    return a["parent"]+"."+numeral


def asset_metadata(authorization,outside,full):
    proof_raw=c.read(outside,8192)
    c.require(c.pin(proof_raw)["SHA256"]==c.VAE_READBACK_SHA,"ORIGINAL_VAE_METADATA_WITNESS")
    original=json.loads(proof_raw)
    c.require(original["original_verified_payload_SHA256"]==c.WEIGHTS_PIN["SHA256"]
              and original["original_terminal_SHA256"]==c.VAE_ORIGINAL_SHA
              and original["header_SHA256"]==c.HEADER_PIN["SHA256"],"ORIGINAL_VAE_CHAIN")
    config=json.loads(c.read(c.VAE/"config.json",c.CONFIG_PIN["bytes"],c.CONFIG_PIN))
    c.require(config["_class_name"]=="AutoencoderKLConv3D" and config["latent_channels"]==32
              and config["scaling_factor"]==1.03682 and config.get("shift_factor") is None,"ORIGINAL_VAE_CONFIG")
    path=c.VAE/c.MODEL
    stream,before=c.open_regular(path)
    with stream:
        prefix=stream.read(8)
        c.require(len(prefix)==8 and struct.unpack("<Q",prefix)[0]==c.HEADER_PIN["bytes"]
                  and before.st_size==c.WEIGHTS_PIN["bytes"],"ORIGINAL_VAE_HEADER_AND_EXTENT")
        header=stream.read(c.HEADER_PIN["bytes"])
        c.require(c.pin(header)==c.HEADER_PIN,"ORIGINAL_VAE_HEADER_SHA")
        parsed=json.loads(header)
        entries=[value for name,value in parsed.items() if name!="__metadata__"]
        c.require(len(entries)==218 and max(v["data_offsets"][1] for v in entries)==before.st_size-8-len(header),
                  "ORIGINAL_VAE_SAFETENSORS_TENSOR_EXTENT")
        actual=None
        if full:
            c.require(authorization["weight_payload_GO"] is True,"FULL_NATIVE_WEIGHT_ACCESS_UNAUTHORIZED")
            h=sha256(prefix+header)
            while chunk:=stream.read(8<<20):
                h.update(chunk)
            actual=h.hexdigest()
            c.require(actual==c.WEIGHTS_PIN["SHA256"],"ACTUAL_WHOLE_VAE_SHA")
        c.stable(path,before,stream.fileno())
    return dict(config=c.CONFIG_PIN,header=c.HEADER_PIN,tensors=len(entries),weight=c.WEIGHTS_PIN,
                actual_whole_weight_SHA256=actual,historical_whole_weight_SHA256=c.WEIGHTS_PIN["SHA256"],
                current_weight_stamp=list(c.stamp(before)),current_weight_bytes=before.st_size,
                weight_payload_bytes_read=before.st_size-8-len(header) if full else 0)


def verify_source(path):
    raw=c.read(path,32768)
    c.require(c.pin(raw)["SHA256"]==c.SOURCE_BINDING_SHA,"ORIGINAL_UPSTREAM_BINDING")
    binding=json.loads(raw)
    files=binding["files"]
    c.require(len(files)==38 and files[c.SOURCE]["SHA256"]==c.SOURCE_PIN["SHA256"]
              and files[c.SOURCE]["bytes"]==c.SOURCE_PIN["bytes"],
              "ORIGINAL_DEPLOYED_VAE_SOURCE_IDENTITY")
    for name,item in files.items():
        rel=Path(name)
        c.require(not rel.is_absolute() and ".." not in rel.parts and type(item["bytes"]) is int,"SAFE_SOURCE_MEMBER")
        c.read(c.NATIVE/rel,item["bytes"],{k:item[k] for k in ("bytes","SHA256")})
    return dict(upstream_commit=binding["upstream_commit"],member_count=len(files),active_class_source=c.SOURCE_PIN)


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


def device_context(out):
    c.require(os.environ.get("PYTHONDONTWRITEBYTECODE")=="1","NO_SHARED_BYTECODE")
    for name in ("HOME","XDG_CONFIG_HOME","XDG_CACHE_HOME"):
        loc=Path(os.environ[name]).resolve(strict=True)
        c.require(loc.is_dir() and loc.is_relative_to(out.parent) and loc.stat().st_uid==os.getuid()
                  and loc.stat().st_mode&0o077==0 and not os.statvfs(loc).f_flag&os.ST_RDONLY,
                  "REQUEST_PRIVATE_WRITABLE_HOME_CACHE")


def load_native_vae(asset,report):
    import torch
    c.require(torch.version.hip=="6.3.26113" and torch.cuda.device_count()==1,"EXACT_ONE_DCU_HIP")
    arch=str(torch.cuda.get_device_properties(0).gcnArchName).split(":",1)[0]
    c.require(arch=="gfx936","TARGET_GFX936_REQUIRED")
    report["actual_GPU"]=1
    torch.cuda.set_device(0)
    torch.set_num_threads(2)
    sys.path.insert(0,str(c.NATIVE))
    from hyvideo.models.autoencoders.hunyuanvideo_15_vae import AutoencoderKLConv3D

    module=Path(inspect.getfile(AutoencoderKLConv3D)).resolve(strict=True)
    c.require(module==c.NATIVE/c.SOURCE and c.pin(c.read(module,c.SOURCE_PIN["bytes"]))==c.SOURCE_PIN,
              "ACTUAL_IMPORTED_NATIVE_VAE_CLASS")
    c.require(set(x.name for x in c.VAE.iterdir())=={"config.json",c.MODEL},"EXACT_TWO_VAE_MODEL_MEMBERS")
    path=c.VAE/c.MODEL
    c.require(list(c.stamp(path.lstat()))==asset["current_weight_stamp"],"VAE_IDENTITY_BEFORE_NATIVE_LOAD")
    vae,info=AutoencoderKLConv3D.from_pretrained(str(c.VAE),torch_dtype=torch.bfloat16,
                        local_files_only=True,use_safetensors=True,output_loading_info=True)
    c.require(isinstance(info,dict) and all(not info.get(key) for key in
        ("missing_keys","unexpected_keys","mismatched_keys","error_msgs"))
        and list(c.stamp(path.lstat()))==asset["current_weight_stamp"],"STRICT_NATIVE_VAE_LOAD")
    vae=vae.requires_grad_(False).to("cuda:0").eval()
    c.require(float(vae.config.scaling_factor)==1.03682 and getattr(vae.config,"shift_factor",None) is None,
              "LOADED_VAE_SCALE_SHIFT")
    return vae,torch,arch


def native_encode(frames,vae,torch,arch,source,report):
    with torch.inference_mode():
        x=(torch.from_numpy(frames).permute(3,0,1,2).unsqueeze(0).float()*(2.0/255.0)-1.0).contiguous()
        c.require(list(x.shape)==c.INPUT_SHAPE and bool(torch.isfinite(x).all()) and float(x.min())>=-1.0
                  and float(x.max())<=1.0,"RGB_NEGATIVE_ONE_TO_ONE_NCTHW")
        x=x.to(device="cuda:0",dtype=torch.bfloat16)
        report["native_encode_attempts"]+=1
        encoded=vae.encode(x,return_dict=True)
        report["actual_native_encode_calls"]+=1
        distribution=encoded.latent_dist
        mode=distribution.mode()
        c.require(list(mode.shape)==c.SHAPE and mode.device.type=="cuda" and mode.dtype in (torch.bfloat16,torch.float32),
                  "NATIVE_POSTERIOR_MODE_SHAPE_AND_DTYPE")
        scale=float(vae.config.scaling_factor)
        shift=float(getattr(vae.config,"shift_factor",None) or 0.0)
        final=(mode.float()-shift)*scale
        torch.cuda.synchronize()
        payload=final.detach().cpu().contiguous().numpy().astype("<f4",copy=False).tobytes()
    return payload,dict(actual_native_encode_calls=1,device="cuda:0",architecture=arch,hip=torch.version.hip,
                        torch=str(torch.__version__),config_scale=scale,config_shift=shift,posterior="mode",
                        native_input_shape=c.INPUT_SHAPE,native_input_dtype="bfloat16",
                        posterior_mode_dtype=str(mode.dtype),
                        compute_tiling_requested=False,active_class_source=source["active_class_source"])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("inspect","encode"))
    for field in ("authority","vae-metadata","media","upstream-binding","out"):
        p.add_argument("--"+field,type=Path,required=True)
    p.add_argument("--authority-sha256",required=True)
    p.add_argument("--request",required=True)
    args=p.parse_args()
    raw=c.read(args.authority,16384)
    c.require(c.pin(raw)["SHA256"]==args.authority_sha256,"EXACT_ROOT_AUTHORITY_SHA256")
    auth=c.permit(raw,args.request,args.mode,time.time())
    step=placement(auth)
    c.require(args.out.is_absolute() and args.out.parent.name==args.request,"NEW_PRIVATE_OPERATION_DIRECTORY")
    out=args.out
    out.mkdir(mode=0o700)
    def stop(*_):
        raise TimeoutError("EXACT_WORKER_EPOCH")
    signal.signal(signal.SIGALRM,stop)
    signal.setitimer(signal.ITIMER_REAL,max(.001,auth["deadline"]-time.time()))
    def no_network(event,_):
        if event in {"socket.connect","socket.getaddrinfo","subprocess.Popen","os.system"}:
            raise RuntimeError("OFFLINE_ONLY")
    sys.addaudithook(no_network)
    report=dict(schema="HUNYUAN_ABO_VAE_CANDIDATE_WORKER_V1",request=args.request,mode=args.mode,actual_step=step,
        recipe=c.RECIPE,authority_SHA256=args.authority_sha256,passed=False,pid=os.getpid(),planned_frames=18,
        node=auth["node"],epoch=auth["epoch"],deadline=auth["deadline"],
        validated_frames=0,planned_candidate_latents=2 if args.mode=="encode" else 0,
        actual_candidate_latents=0,training_rows=0,actual_GPU=0,native_encode_attempts=0,actual_native_encode_calls=0,
        optimizer_updates=0,text_embeddings=0,old_cache_equivalence_verified=False)
    try:
        report["phase"]="deployed_source_and_media"
        c.require(all(os.statvfs(path).f_flag&os.ST_RDONLY for path in
                      (c.NATIVE,c.VAE,args.media,args.vae_metadata,args.upstream_binding)),
                  "EXACT_INPUTS_MOUNTED_READONLY")
        report["source"]=verify_source(args.upstream_binding)
        frames,report["media"]=decode_frames(args.media)
        report["validated_frames"]=sum(len(clip) for clip in frames)
        report["phase"]="vae_asset_identity"
        report["asset"]=asset_metadata(auth,args.vae_metadata,args.mode=="encode")
        if args.mode=="encode":
            report["phase"]="native_encode"
            device_context(out)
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
        report.update(passed=True,phase="sealed")
    except Exception as e:
        tag=str(e) if type(e) is ValueError else ""
        report["failure"]=dict(type=type(e).__name__,code=tag if re.fullmatch("[A-Z0-9_]{1,100}",tag) else None)
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
    result=c.write(out/"worker.json",c.encoded(report))
    print(json.dumps(dict(request=args.request,worker=result,actual_candidate_latents=report["actual_candidate_latents"],
                          validated_frames=report["validated_frames"],passed=report["passed"]),sort_keys=True))
    return int(not report["passed"])


if __name__=="__main__":
    raise SystemExit(main())
