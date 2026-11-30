"""Bounded diagnostics for the unchanged live VizWiz observer gate."""


def class_name(cls):
    name = cls.__module__ + "." + cls.__qualname__
    return name if 0 < len(name) <= 160 and all(c.isascii() and (c.isalnum() or c in "._") for c in name) else None


def projection(trainer, loader, args, expected_type):
    order = getattr(loader, "in_order", None)
    workers = getattr(loader, "num_workers", None)
    sampler = getattr(loader, "batch_sampler", None)
    observer = {
        "class_prepare_only": "_prepare_inputs" not in trainer.__dict__,
        "exact_swift_loader_type": type(loader) is expected_type,
        "actual_four_workers": workers == 4,
        "actual_in_order_true": order is True,
        "args_four_workers": args.dataloader_num_workers == 4,
        "args_nominal25": args.max_steps == 25,
        "args_warmup_ratio": args.warmup_ratio == .03,
        "args_no_explicit_warmup_steps": not args.warmup_steps,
        "args_ga4": args.gradient_accumulation_steps == 4,
        "args_bs1": args.per_device_train_batch_size == 1,
        "args_bf16": args.bf16 is True,
        "args_padding_free_off": args.padding_free is False,
        "args_logits_policy": args.use_logits_to_keep in (True, None),
        "template_sp1": trainer.template.sequence_parallel_size == 1,
    }
    return {
        "predicates": observer, "would_accept_original_gate": all(observer.values()),
        "loader_class": class_name(type(loader)), "expected_loader": class_name(expected_type),
        "loader_mro": [class_name(cls) for cls in type(loader).__mro__[:10]],
        "sampler_class": class_name(type(sampler)), "actual_workers": workers if type(workers) is int else None,
        "actual_in_order": order if type(order) is bool else None,
        "in_order_attribute_present": hasattr(loader, "in_order"),
        "instance_prepare_override": "_prepare_inputs" in trainer.__dict__,
    }
