
IMAGE_SHA = "e0e9e1c96951283e0ce9db9bf220499301a6d7b147dd1221793157b8b8f0912b"
IMAGE_BYTES = 193647


def frozen_row(rows):
    hits = [row for row in rows if row[1]["bytes"] == IMAGE_BYTES and row[1]["sha256"] == IMAGE_SHA]
    need(len(hits) == 1, "EXACT_ONE_5798_IMAGE_IN_5840_TRAINING_ROSTER")
    return hits[0]


def verify_inputs(args, probe):
    return bool(frozen_row(load_inputs(args, probe)))


class ForcedCaption:
    """Require native incremental coordinates and constrain only the reference caption."""
    def __init__(self, prefix, caption, torch):
        self.prefix, self.caption, self.torch = prefix, caption, torch
        self.calls = 0
        self.target_selected = None

    def __call__(self, ids, scores):
        position = self.calls
        need(position <= len(self.caption) and ids[0].detach().cpu().tolist() ==
             self.prefix + self.caption[:position] and tuple(ids.shape) == (1, len(self.prefix) + position)
             and tuple(scores.shape) == (1, 151936), "EXACT_REAL_INCREMENTAL_REFERENCE_PREFIX")
        self.calls += 1
        if position == len(self.caption):
            self.target_selected = int(scores[0].argmax().item())
            return scores
        value = self.caption[position]
        forced = self.torch.full_like(scores, -float("inf"))
        forced[0, value] = 0
        return forced


def row_metrics(first, second, eos_id, torch):
    need(tuple(first.shape) == tuple(second.shape) == (151936,) and 0 <= eos_id < 151936
         and bool(torch.isfinite(first).all()) and bool(torch.isfinite(second).all()),
         "EXACT_FINITE_NATIVE_VOCABULARY_SCORES")
    def values(scores):
        target = scores[eos_id]
        larger = int((scores > target).sum().item())
        tied = int((scores == target).sum().item())
        return dict(eos_rank_lower=larger+1, eos_rank_upper=larger+tied,
                    eos_log_probability=float((target - torch.logsumexp(scores, dim=0)).item()),
                    eos_is_argmax=bool(scores.argmax() == eos_id))
    equal = bool(torch.equal(first, second))
    argmax = bool(first.argmax() == second.argmax())
    return dict(teacher_forced=values(first), incremental_raw=values(second),
                max_absolute_logit_difference=float((first - second).abs().max().item()),
                full_vocab_values_equal=equal, argmax_equal=argmax,
                disposition="EXACT_EQUAL" if equal else "SAME_ARGMAX" if argmax else "ARGMAX_DIFFERS")


def same_prefix_native(args, facts, current, model, processor, saved, probe, torch, get_template,
                       TransformersEngine, AdapterRequest, get_peft_model_state_dict, tensor_identity):
    from contract import put, wire
    from swift.infer_engine import InferRequest, RequestConfig
    from transformers.generation.logits_process import LogitsProcessorList
    current["phase"] = "same_prefix_bound_training_row"
    row, pin, suffix = frozen_row(load_inputs(args, probe))
    policy = json.loads(read(args.model / "generation_config.json", POLICY, 225))
    model_eos = policy["eos_token_id"]
    eos = {model_eos} if type(model_eos) is int else set(model_eos)
    tokenizer_eos = processor.tokenizer.eos_token_id
    need(eos == ({tokenizer_eos} if type(tokenizer_eos) is int else set(tokenizer_eos)), "EXACT_ORIGINAL_EOS")
    read(Path("/swift-runtime/site/swift/template/base.py"), TEMPLATE, 256 << 10)
    opts = dict(template_type=None, max_length=4096, max_pixels=262144, padding_side="right",
                padding_free=False, truncation_strategy="raise")
    training, inference = get_template(processor, **opts), get_template(processor, **opts)
    engine = TransformersEngine(model, template=inference, max_batch_size=1)
    training.set_mode("train")
    inference.set_mode("transformers")
    need(all(t.template_meta.template_type == "llava_onevision1_5" and t.sequence_parallel_size == 1 and
             not t.padding_free for t in (training, inference)), "EXACT_NATIVE_TRAIN_AND_INFER_TEMPLATES")
    install, dynamic_cache, generation_mixin = _cache_patch()
    prompt = copy.deepcopy(row["messages"][0])
    original_collator, original_generate = inference.data_collator, inference.generate
    common = None
    with install(model, type(model), torch, dynamic_cache, generation_mixin) as decision:
        for arm in ARMS:
            current.update(phase="same_prefix_load_arm", arm=arm, ordinal=pin["ordinal"])
            adapter = None
            if arm == "base":
                need(engine.model is model and not hasattr(model, "peft_config"), "EXACT_ORIGINAL_BASE_ARM")
            else:
                name = "llava_original5000_cp25"
                adapter = AdapterRequest(name=name, path=str(args.checkpoint))
                need(engine._get_adapter_names(adapter) == [name] and engine.model.get_base_model() is model
                     and set(engine.model.peft_config) == {name}, "EXACT_LOADED_CP25_ARM")
                engine.model.set_adapter(name)
                live = get_peft_model_state_dict(engine.model, adapter_name=name)
                need(engine.model.active_adapter == name and set(live) == set(saved) and
                     all(live[key].shape == value.shape and live[key].dtype == value.dtype and
                         torch.equal(live[key].detach().cpu(), value) for key, value in saved.items()),
                     "EXACT_LIVE_CP25_NAMED_VALUES")
                facts["adapter_tensors_verified"] = len(live)
                del live
            model_eval = engine.model.eval().requires_grad_(False)
            batch, labels, caption, target, tensor_pins, prefix = make_batch(
                args, row, pin, suffix, training, inference, eos, probe, torch, tensor_identity)
            caption_ids = [labels[index] for index in caption]
            prefix_ids = prefix["input_ids"][0].tolist()
            need(1 <= len(caption_ids) < 128 and not any(token in eos for token in caption_ids)
                 and batch["input_ids"][0, :target].tolist() == prefix_ids + caption_ids, "EXACT_IDENTICAL_EOS_PREFIX")
            if common is None:
                common = tensor_pins
            else:
                need(common == tensor_pins, "EXACT_SAME_PAIRED_INPUT")
                facts["paired_native_inputs"] += 1
            sequence = prefix_ids + caption_ids
            capture = {}
            constraint = ForcedCaption(prefix_ids, caption_ids, torch)
            current.update(phase="same_prefix_teacher_forced")
            with torch.inference_mode():
                _, prepared = training.pre_forward_hook(model_eval, (), batch)
                prepared.update(use_cache=False, return_dict=True)
                output = model_eval(**prepared)
                need(tuple(output.logits.shape) == (1, len(labels), 151936), "EXACT_CAUSAL_EOS_COORDINATE")
                first = output.logits[0, target-1].detach().float().cpu().clone()
                del output
            facts["actual_forward_calls"] += 1
            current.update(phase="same_prefix_native_generate")
            cap = len(caption_ids) + 1
            cfg = RequestConfig(max_tokens=cap, temperature=0, num_beams=1, n=1, stream=False,
                                return_details=True, stop=[])
            keys = ("input_ids", "attention_mask", *VISION_KEYS)
            prefix_pins = {key: tensor_identity(prefix[key], torch) for key in keys if prefix.get(key) is not None}

            def check_collator(*argv, **kwargs):
                got = original_collator(*argv, **kwargs)
                need(got.get("labels") is None and {key: tensor_identity(got[key], torch) for key in keys
                     if got.get(key) is not None} == prefix_pins, "EXACT_GENERATE_COLLATOR_SAME_TENSORS")
                return got

            def observe_generate(*argv, **kwargs):
                need(not capture and kwargs.get("past_key_values") is None and not kwargs.get("logits_processor"),
                     "EXACT_FRESH_SINGLE_NATIVE_GENERATE")
                live_policy = copy.deepcopy(kwargs["generation_config"])
                need(live_policy.do_sample is False and live_policy.num_beams == 1
                     and live_policy.max_new_tokens == cap, "EXACT_BOUNDED_NATIVE_GREEDY_POLICY")
                live_policy.return_dict_in_generate = True
                live_policy.output_logits = True
                kwargs.update(generation_config=live_policy, logits_processor=LogitsProcessorList([constraint]))
                facts["actual_generate_calls"] += 1
                out = original_generate(*argv, **kwargs)
                need(len(out.logits) == cap == constraint.calls and tuple(out.sequences.shape) == (1, len(sequence)+1)
                     and out.sequences[0, :-1].tolist() == sequence and constraint.target_selected == int(out.sequences[0, -1]),
                     "EXACT_ACTUAL_DECODED_PREFIX_AND_NEXT_TOKEN")
                capture.update(final=out.logits[-1][0].detach().float().cpu().clone(),
                               emitted_eos=constraint.target_selected in eos)
                return out

            inference.data_collator, inference.generate = check_collator, observe_generate
            decision.events.clear()
            try:
                response, = engine.infer([InferRequest(messages=[prompt], images=[str(args.input / pin["path"])])],
                                         cfg, use_tqdm=False, adapter_request=adapter)
                if isinstance(response, BaseException):
                    raise response
            finally:
                inference.data_collator, inference.generate = original_collator, original_generate
            need(len(decision.events) == cap, "EXACT_ACTUAL_PREFILL_AND_DECODE_COUNT")
            _cache_counts(decision.events)
            metrics = row_metrics(first, capture["final"], labels[target], torch)
            put(args.output / f"{arm}-{pin['ordinal']:02d}.json", wire(dict(
                arm=arm, ordinal=pin["ordinal"], image_SHA256=IMAGE_SHA,
                reference_prefix_SHA256=sha256(json.dumps(sequence, separators=(",", ":")).encode()).hexdigest(),
                answer_prefix_tokens=len(prefix_ids), forced_caption_tokens=len(caption),
                native_generate_calls=1, target_unforced=True, native_cache_iterations=cap,
                actual_selected_eos=capture["emitted_eos"],
                raw_argmax_matches_actual_selected=int(capture["final"].argmax()) == constraint.target_selected,
                **metrics)))
