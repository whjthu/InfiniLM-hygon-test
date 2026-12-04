"""Autograd reference for one original-dimension DeepSeek-V4-Pro HCA layer."""

from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from deepseek_v4_pro_official_shard_loader import open_header
from deepseek_v4_pro_quantized_weights import unpack_fp4_expert, unpack_fp8_block


SHARD02_SHA="a2eba858e27f76c45c72be841904fdab61430038d10a6eb1315382c463edd05b"
SHARD02_BYTES=13874726024
HEADER02_SHA="b90fedfcdc1b220e05eaa4e48427d99638c9da8f31195217056af72917205ca9"
WIDTH, EXPERT_WIDTH, HEADS, HEAD_WIDTH, GROUPS, OUTPUT_RANK = 7168, 3072, 128, 512, 16, 1024
EXPERTS, TOPK, SLIDING, COMPRESS, STREAMS = 384, 6, 128, 128, 4
EPS=1e-6


class OriginalLayerWeights:
    """Select original named weight extents and retain their typed device tensors."""

    def __init__(self, shard, receipt, device):
        report=json.loads(receipt.read_bytes())
        if (report["state"]!="complete" or report["verified"]!="publisher_sha256"
                or report["sha256"]!=SHARD02_SHA or report["bytes"]!=SHARD02_BYTES
                or shard.stat().st_size!=SHARD02_BYTES):
            raise ValueError("The complete original shard 02 must be sealed by publisher SHA-256")
        self.shard=shard
        self.device=device
        self.used={}
        self.weights={}
        with self.shard.open("rb") as stream:
            self.base,self.headers,head=open_header(stream,SHARD02_BYTES)
        if head!=HEADER02_SHA or len(self.headers)!=2337 or any(not key.startswith("layers.0.") for key in self.headers):
            raise ValueError("Original full layer-0 header or key denominator differs")

    def raw(self, suffix):
        key="layers.0."+suffix
        entry=self.headers[key]
        lo,hi=entry["data_offsets"]
        with self.shard.open("rb") as stream:
            stream.seek(self.base+lo)
            data=stream.read(hi-lo)
        if len(data)!=hi-lo:
            raise ValueError("A pinned original weight extent is truncated")
        self.used[key]=sha256(data).hexdigest()
        return data,entry

    def tensor(self, suffix):
        if suffix not in self.weights:
            raw,entry=self.raw(suffix)
            dtypes={"BF16":torch.bfloat16,"F32":torch.float32,"I64":torch.int64}
            if entry["dtype"] in dtypes:
                value=torch.frombuffer(bytearray(raw),dtype=dtypes[entry["dtype"]]).reshape(entry["shape"])
            else:
                if not suffix.endswith(".weight"):
                    raise ValueError("Unexpected quantized non-projection tensor")
                scale,scale_entry=self.raw(suffix.removesuffix(".weight")+".scale")
                if scale_entry["dtype"]!="F8_E8M0":
                    raise ValueError("The published exponent-only scales are required")
                physical=torch.frombuffer(bytearray(raw),dtype=torch.uint8).reshape(entry["shape"])
                scales=torch.frombuffer(bytearray(scale),dtype=torch.uint8).reshape(scale_entry["shape"])
                if entry["dtype"]=="I8" and suffix.startswith("ffn.experts."):
                    value=unpack_fp4_expert(physical,scales)
                elif entry["dtype"]=="F8_E4M3":
                    value=unpack_fp8_block(physical,scales)
                else:
                    raise ValueError("Unexpected original quantized projection")
            if value.is_floating_point() and not torch.isfinite(value).all():
                raise ValueError("An expanded original tensor is nonfinite")
            self.weights[suffix]=value.to(self.device)
        return self.weights[suffix]

    def linear(self, value, suffix):
        weight=self.tensor(suffix)
        return F.linear(value,weight.to(value.dtype))


def norm(value, weight=None):
    f32=value.float()
    f32=f32*torch.rsqrt(f32.square().mean(dim=-1,keepdim=True)+EPS)
    return (f32*weight.float() if weight is not None else f32).to(value.dtype)


def rotary(value, positions, sign=1):
    # Layer 0 is HCA. Its query, window and pooled KV use the original compressed YaRN setting.
    dims=64
    base=160000
    axis=torch.arange(0,dims,2,device=value.device,dtype=torch.float32)
    frequency=base**(-axis/dims)
    lower=max(math.floor(dims*math.log(65536/(32*2*math.pi))/(2*math.log(base))),0)
    upper=min(math.ceil(dims*math.log(65536/(2*math.pi))/(2*math.log(base))),dims-1)
    ramp=((axis/2-lower)/(upper-lower)).clamp(0,1)
    frequency=frequency*((1-ramp)+ramp/16)
    angles=positions.float().unsqueeze(-1)*frequency*sign
    while angles.ndim<value.ndim:
        angles=angles.unsqueeze(-2)
    lanes=value[...,-dims:].float().unflatten(-1,(dims//2,2))
    a,b=lanes.unbind(-1)
    rotated=torch.stack((a*angles.cos()-b*angles.sin(),a*angles.sin()+b*angles.cos()),dim=-1).flatten(-2)
    return torch.cat((value[...,:-dims],rotated.to(value.dtype)),dim=-1)


def hyperconnect(weights, source, mode, module):
    streams=source.flatten(-2).float()
    mix=weights.linear(streams,"hc_"+mode+"_fn")
    mix=mix*torch.rsqrt(streams.square().mean(-1,keepdim=True)+EPS)
    factor=weights.tensor("hc_"+mode+"_scale")
    center=weights.tensor("hc_"+mode+"_base")
    pre,post,matrix=mix.split((STREAMS,STREAMS,STREAMS*STREAMS),dim=-1)
    pre=(pre*factor[0]+center[:STREAMS]).sigmoid()+EPS
    post=2*(post*factor[1]+center[STREAMS:2*STREAMS]).sigmoid()
    matrix=(matrix*factor[2]+center[2*STREAMS:]).unflatten(-1,(STREAMS,STREAMS)).softmax(dim=-1)+EPS
    matrix=matrix/(matrix.sum(dim=-2,keepdim=True)+EPS)
    for _ in range(19):
        matrix=matrix/(matrix.sum(dim=-1,keepdim=True)+EPS)
        matrix=matrix/(matrix.sum(dim=-2,keepdim=True)+EPS)
    collapsed=(pre.unsqueeze(-1)*source.float()).sum(dim=-2).to(source.dtype)
    updated=module(collapsed)
    combinations=torch.einsum("...ij,...jd->...id",matrix,source.float())
    return (post.unsqueeze(-1)*updated.unsqueeze(-2)+combinations).to(source.dtype)


class Layer0Reference(nn.Module):
    """Original mixed-storage weights, BF16 base projections, rank-8 Q-A adapter."""

    def __init__(self, weights, generator):
        super().__init__()
        self.base=weights
        self.down=nn.Parameter(torch.randn(8,WIDTH,generator=generator,dtype=torch.float32).to(weights.device)*0.01)
        self.up=nn.Parameter(torch.zeros(1536,8,device=weights.device))
        self.last_routes=Counter()

    def attention(self, value):
        w=self.base
        count=value.size(0)
        steps=torch.arange(count,device=value.device)
        value=norm(value,w.tensor("attn_norm.weight"))
        query=w.linear(value,"attn.wq_a.weight")
        delta=F.linear(F.linear(value.float(),self.down),self.up)
        query=norm(query+delta.to(query.dtype),w.tensor("attn.q_norm.weight"))
        query=w.linear(query,"attn.wq_b.weight").unflatten(-1,(HEADS,HEAD_WIDTH))
        query=rotary(norm(query),steps)
        local=rotary(norm(w.linear(value,"attn.wkv.weight"),w.tensor("attn.kv_norm.weight")),steps)
        usable=count-count%COMPRESS
        if usable<COMPRESS:
            raise ValueError("The reference HCA diagnostic requires at least one full original compression group")
        inputs=value[:usable].float()
        score=w.linear(inputs,"attn.compressor.wgate.weight").unflatten(0,(-1,COMPRESS))
        score=(score+w.tensor("attn.compressor.ape")).softmax(dim=1)
        pooled=(score*w.linear(inputs,"attn.compressor.wkv.weight").unflatten(0,(-1,COMPRESS))).sum(dim=1)
        pooled=rotary(norm(pooled.to(value.dtype),w.tensor("attn.compressor.norm.weight")),steps[:usable:COMPRESS])
        values=torch.cat((local,pooled),dim=0)
        local_visible=(steps[None,:]<=steps[:,None]) & (steps[None,:]>=steps[:,None]-SLIDING+1)
        compressed_visible=torch.arange(pooled.size(0),device=value.device)[None,:]<(steps[:,None]+1)//COMPRESS
        mask=torch.cat((local_visible,compressed_visible),dim=-1)
        dot=torch.einsum("thd,kd->thk",query.float(),values.float())*HEAD_WIDTH**-0.5
        dot=dot.masked_fill(~mask[:,None,:],float("-inf"))
        sink=w.tensor("attn.attn_sink").view(1,HEADS,1).expand(count,-1,-1)
        probability=torch.cat((dot,sink),dim=-1).softmax(dim=-1)[...,:-1]
        combined=torch.einsum("thk,kd->thd",probability,values.float()).to(value.dtype)
        combined=rotary(combined,steps,sign=-1).reshape(count,GROUPS,HEADS*HEAD_WIDTH//GROUPS)
        low=w.tensor("attn.wo_a.weight").reshape(GROUPS,OUTPUT_RANK,-1)
        combined=torch.einsum("tgd,grd->tgr",combined,low.to(value.dtype)).flatten(-2)
        return w.linear(combined,"attn.wo_b.weight")

    def expert(self, value, prefix, routing=None):
        w=self.base
        down=w.linear(value,prefix+".w1.weight").float().clamp(max=10)
        up=w.linear(value,prefix+".w3.weight").float().clamp(-10,10)
        active=F.silu(down)*up
        if routing is not None:
            active=active*routing
        return w.linear(active.to(value.dtype),prefix+".w2.weight")

    def moe(self, value, tokens):
        w=self.base
        value=norm(value,w.tensor("ffn_norm.weight"))
        ids=w.tensor("ffn.gate.tid2eid")[tokens].long()
        if (tuple(ids.shape)!=(tokens.numel(),TOPK) or ids.min()<0 or ids.max()>=EXPERTS
                or not (ids.sort(dim=-1).values.diff(dim=-1)>0).all()):
            raise ValueError("The original token-to-expert table produced invalid routing")
        logits=w.linear(value.float(),"ffn.gate.weight")
        selected=F.softplus(logits).sqrt().gather(1,ids)
        selected=2.5*selected/selected.sum(dim=-1,keepdim=True)
        total=torch.zeros_like(value,dtype=torch.float32)
        routes=Counter()
        for expert in ids.unique(sorted=True).tolist():
            rows,choices=(ids==expert).nonzero(as_tuple=True)
            result=self.expert(value[rows],f"ffn.experts.{expert}",selected[rows,choices,None])
            total=total.index_add(0,rows,result.float())
            routes[expert]=len(rows)
        self.last_routes=routes
        if sum(routes.values())!=tokens.numel()*TOPK:
            raise ValueError("The native hash-router dispatch denominator differs")
        return (total+self.expert(value,"ffn.shared_experts").float()).to(value.dtype)

    def forward(self, inputs, tokens):
        if inputs.ndim!=2 or inputs.shape!=(tokens.numel(),WIDTH):
            raise ValueError("Expected true original-width input and the corresponding native token IDs")
        streams=inputs.unsqueeze(1).expand(-1,STREAMS,-1)
        streams=hyperconnect(self.base,streams,"attn",self.attention)
        return hyperconnect(self.base,streams,"ffn",lambda values:self.moe(values,tokens))
