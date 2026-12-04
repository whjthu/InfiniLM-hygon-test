"""Unfused GLM-5.3 PP2 stage using the original attention, router and weights."""

from collections.abc import Mapping
from hashlib import sha256
import inspect
import re

import torch
from torch import nn
from transformers.activations import ACT2FN
from transformers.models.glm_moe_dsa.configuration_glm_moe_dsa import GlmMoeDsaConfig
from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import (
    GlmMoeDsaAttention,
    GlmMoeDsaDecoderLayer,
    GlmMoeDsaRMSNorm,
    GlmMoeDsaRotaryEmbedding,
)

from glm53_native_expert_parallel import local_expert_parallel


PROVIDER = "0e0689a786aef2a846c30f77c4c021e1dfd5748dba6f3511b5f61acbde44f7fc"
EXPERT_NAME = re.compile(r"mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight")
MTP_EXTRA = ("enorm.weight", "hnorm.weight", "eh_proj.weight", "shared_head.norm.weight")


class LocalExperts(nn.Module):
    """Bind and run only the eight original experts assigned to this EP rank."""

    def __init__(self, cfg, weights, ep_rank, group):
        super().__init__()
        self.group = group
        self.total = cfg.num_local_experts
        self.activation = ACT2FN[cfg.hidden_act]
        self.local_ids = tuple(range(ep_rank*8,(ep_rank+1)*8))
        self.local_gate = nn.ParameterList()
        self.local_up = nn.ParameterList()
        self.local_down = nn.ParameterList()
        for expert in self.local_ids:
            prefix=f"mlp.experts.{expert}."
            self.local_gate.append(nn.Parameter(weights.pop(prefix+"gate_proj.weight"),requires_grad=False))
            self.local_up.append(nn.Parameter(weights.pop(prefix+"up_proj.weight"),requires_grad=False))
            self.local_down.append(nn.Parameter(weights.pop(prefix+"down_proj.weight"),requires_grad=False))

    def forward(self, hidden, indices, coefficients):
        def evaluate(received, owned):
            out = received.new_zeros(received.shape)
            for index in range(len(self.local_ids)):
                token_idx = torch.nonzero(owned == index).flatten()
                if token_idx.numel():
                    source=received.index_select(0,token_idx)
                    gate=nn.functional.linear(source,self.local_gate[index])
                    up=nn.functional.linear(source,self.local_up[index])
                    value=nn.functional.linear(self.activation(gate)*up,self.local_down[index])
                    out=out.index_copy(0,token_idx,value)
            return out

        return local_expert_parallel(hidden,indices,coefficients,self.total,self.group,evaluate)


class FrozenLinearLoRA(nn.Module):
    """Rank-eight FP32 trainables, alpha 16 and no dropout."""

    def __init__(self, base, seed):
        super().__init__()
        self.base=base
        dev=base.weight.device
        gen=torch.Generator(device="cpu").manual_seed(seed)
        self.lora_a=nn.Parameter(torch.randn((8,base.in_features),generator=gen).mul_(.01).to(dev))
        self.lora_b=nn.Parameter(torch.zeros((base.out_features,8),device=dev,dtype=torch.float32))

    def forward(self, value):
        residual=nn.functional.linear(nn.functional.linear(value.float(),self.lora_a),self.lora_b)
        return self.base(value)+(2*residual).to(value.dtype)


def load_layer(cfg, index, physical, ep_rank, group):
    prefix=f"model.layers.{index}."
    member={k.removeprefix(prefix):v for k,v in physical.items() if k.startswith(prefix)}
    original=frozenset(member)
    mtp={}
    if index==78:
        mtp={key:member.pop(key) for key in MTP_EXTRA}
    with torch.device("meta"):
        layer=GlmMoeDsaDecoderLayer(cfg,index)
    if index>=cfg.first_k_dense_replace:
        routed={key:member.pop(key) for key in tuple(member) if EXPERT_NAME.fullmatch(key)}
        # The provider allocates fused experts on the meta device. The staged
        # checkpoint keeps the original three independent matrices per expert.
        local=LocalExperts(cfg,routed,ep_rank,group)
        if routed:
            raise ValueError("An original local expert matrix would remain unused")
        layer.mlp.experts=nn.Identity()
        layer.load_state_dict(member,strict=True,assign=True)
        layer.mlp.experts=local
    else:
        layer.load_state_dict(member,strict=True,assign=True)
    layer.requires_grad_(False)
    if index<78:
        layer.self_attn.q_b_proj=FrozenLinearLoRA(layer.self_attn.q_b_proj,532024+index*2)
        layer.self_attn.o_proj=FrozenLinearLoRA(layer.self_attn.o_proj,532025+index*2)
    return layer,mtp,{prefix+k for k in original}


class Stage(nn.Module):
    """Construct the exact local 0–37 or 38–77 block slice and optional MTP layer."""

    def __init__(self, config, weights: Mapping, physical_rank: int, expert_group):
        super().__init__()
        location=inspect.getfile(GlmMoeDsaAttention)
        with open(location,"rb") as f:
            if sha256(f.read()).hexdigest()!=PROVIDER:
                raise ValueError("Pinned native GLM-5.3 attention provider changed")
        if not 0<=physical_rank<64 or torch.distributed.get_rank(expert_group)!=physical_rank%32:
            raise ValueError("Incorrect native PP2/EP32 compute coordinate")
        self.placement=physical_rank//32
        self.lo,self.hi=((0,38),(38,78))[self.placement]
        self.cfg=GlmMoeDsaConfig.from_dict(config)
        self.cfg._attn_implementation="eager"
        if (self.cfg.num_hidden_layers,self.cfg.hidden_size,self.cfg.first_k_dense_replace) != (78,6144,3):
            raise ValueError("Unexpected original model size or MoE schedule")
        if self.cfg.indexer_types[self.lo]!="full" or len(self.cfg.indexer_types)!=78:
            raise ValueError("Stage cannot inherit a selector from a previous pipeline partition")
        if list(self.cfg.mlp_layer_types)!=["dense"]*3+["sparse"]*75:
            raise ValueError("The original 78-layer dense/MoE schedule does not match")
        self.cfg.indexer_types=list(self.cfg.indexer_types)+["full"]
        # Layer 78 is the checkpoint's separate original sparse MTP block.
        # It is not included in the HF main-stage schedules.
        self.cfg.mlp_layer_types=list(self.cfg.mlp_layer_types)+["sparse"]
        self.rotary=GlmMoeDsaRotaryEmbedding(self.cfg).to(next(iter(weights.values())).device)
        self.layers=nn.ModuleList()
        consumed=set()
        for i in range(self.lo,self.hi):
            decoder,_,claimed=load_layer(self.cfg,i,weights,physical_rank%32,expert_group)
            self.layers.append(decoder)
            consumed.update(claimed)
        if self.placement==0:
            name="model.embed_tokens.weight"
            self.input_embeddings=nn.Embedding.from_pretrained(weights[name],freeze=True)
            consumed.add(name)
        else:
            self.mtp,extra,claimed=load_layer(self.cfg,78,weights,physical_rank%32,expert_group)
            consumed.update(claimed)
            norm_shape=self.cfg.hidden_size
            def bound_norm(weight):
                with torch.device("meta"):
                    norm=GlmMoeDsaRMSNorm(norm_shape,self.cfg.rms_norm_eps)
                norm.load_state_dict({"weight":weight},strict=True,assign=True)
                return norm.requires_grad_(False)
            self.final_norm=bound_norm(weights["model.norm.weight"])
            self.mtp_enorm=bound_norm(extra["enorm.weight"])
            self.mtp_hnorm=bound_norm(extra["hnorm.weight"])
            self.mtp_head_norm=bound_norm(extra["shared_head.norm.weight"])
            self.mtp_eh=nn.Parameter(extra["eh_proj.weight"],requires_grad=False)
            self.output_head=nn.Parameter(weights["lm_head.weight"],requires_grad=False)
            consumed.update(("model.norm.weight","lm_head.weight"))
        if consumed!=set(weights):
            raise ValueError("Unexpected or unused original local checkpoint parameters")

    def blocks(self, hidden, mask, positions):
        rope=self.rotary(hidden,positions)
        previous=None
        for layer in self.layers:
            hidden,previous=layer(hidden,attention_mask=mask,position_ids=positions,position_embeddings=rope,
                                  prev_topk_indices=previous)
        return hidden

    def mtp_logits(self, hidden, shifted_embeddings, mask, positions):
        """Frozen MTP auxiliary branch consumes the stage-zero shifted embeddings."""
        if self.placement!=1 or hidden.shape!=shifted_embeddings.shape:
            raise ValueError("MTP requires aligned last-stage main hidden and next-token embeddings")
        inputs=torch.cat((self.mtp_enorm(shifted_embeddings),self.mtp_hnorm(hidden)),dim=-1)
        joint=nn.functional.linear(inputs,self.mtp_eh)
        rope=self.rotary(joint,positions)
        result,_=self.mtp(joint,attention_mask=mask,position_ids=positions,position_embeddings=rope,
                          prev_topk_indices=None)
        return nn.functional.linear(self.mtp_head_norm(result),self.output_head)

    def main_logits(self, hidden):
        if self.placement!=1:
            raise ValueError("Only the original last stage owns the LM head")
        return nn.functional.linear(self.final_norm(hidden),self.output_head)
