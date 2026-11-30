

RNG_SWIFT_PATH = Path("/swift-runtime/site/swift/trainers/mixin.py")
RNG_SWIFT_DIGEST = "6b6de2e7503ce414cb837961e1355be41a56787ecca502e8570bfcfa36c15ab9"
RNG_SEQ_PATH = RNG_SWIFT_PATH.with_name("seq2seq_trainer.py")
RNG_SEQ_DIGEST = "28fe9cb927390ad423add8b98411a90fb2d1c801ead124b354802bdd0779ecf6"
RNG_METHOD = "_load_rng_state"


def rng_chain_projection():
    return dict(
        root=dict(owner="swift.trainers.mixin.SwiftMixin", lines=[277, 280], SHA256=RNG_SWIFT_DIGEST),
        delegate=dict(owner="transformers.trainer.Trainer", lines=[3542, 3585], SHA256=TRAINER_SHA),
        trainer=dict(owner="swift.trainers.seq2seq_trainer.Seq2SeqTrainer", SHA256=RNG_SEQ_DIGEST))


def select_rng_chain(actual, seq, mixin, hf, instance=None, expected_hook=None):
    """Resolve the exact ordinary method and exact member selected by Swift super."""
    warmup_need(actual is seq and mixin in actual.__mro__ and hf in actual.__mro__,
                "EXACT_VIZWIZ_SEQ2SEQ_TRAINER_MRO")
    classes = actual.__mro__
    providers = [item for item in classes if RNG_METHOD in vars(item)]
    swift, fallback = (vars(mixin).get(RNG_METHOD), vars(hf).get(RNG_METHOD))
    method_type = type(select_rng_chain)
    warmup_need(providers[:2] == [mixin, hf] and type(swift) is type(fallback) is method_type
                and getattr(actual, RNG_METHOD) is swift
                and getattr(super(mixin, actual), RNG_METHOD) is fallback,
                "EXACT_SWIFT_RNG_SUPER_RESOLUTION")
    if instance is None:
        return swift, fallback, None
    warmup_need(type(instance) is actual, "EXACT_LIVE_SWIFT_INSTANCE")
    bound = getattr(instance, RNG_METHOD)
    parent = getattr(super(mixin, instance), RNG_METHOD)
    warmup_need(getattr(parent, "__func__", None) is fallback and getattr(parent, "__self__", None) is instance,
                "EXACT_BOUND_HF_RNG_DELEGATE")
    if expected_hook is None:
        warmup_need(RNG_METHOD not in vars(instance) and getattr(bound, "__func__", None) is swift
                    and getattr(bound, "__self__", None) is instance, "EXACT_NO_INITIAL_INSTANCE_RNG_OVERRIDE")
    else:
        warmup_need(vars(instance).get(RNG_METHOD) is bound is expected_hook, "EXACT_OWNED_RNG_OBSERVER_HOOK")
    return swift, fallback, bound


def qualify_rng_chain(instance=None, expected_hook=None):
    from swift.trainers import Seq2SeqTrainer
    from swift.trainers.mixin import SwiftMixin
    from transformers.trainer import Trainer

    actual = Seq2SeqTrainer if instance is None else type(instance)
    swift, hf, original = select_rng_chain(actual, Seq2SeqTrainer, SwiftMixin, Trainer, instance, expected_hook)
    warmup_need((actual.__module__, actual.__qualname__) == ("swift.trainers.seq2seq_trainer", "Seq2SeqTrainer")
                and (swift.__module__, swift.__qualname__) == ("swift.trainers.mixin", "SwiftMixin._load_rng_state")
                and (hf.__module__, hf.__qualname__) == ("transformers.trainer", "Trainer._load_rng_state")
                and inspect.getclosurevars(swift).nonlocals.get("__class__") is SwiftMixin,
                "EXACT_NATIVE_RNG_FUNCTION_AND_SWIFT_SUPER_CLOSURE")
    bound_source(actual, RNG_SEQ_PATH, RNG_SEQ_DIGEST, 512 << 10)
    bound_source(swift, RNG_SWIFT_PATH, RNG_SWIFT_DIGEST, 512 << 10, 64818)
    bound_source(hf, TRAINER_PATH, TRAINER_SHA, 512 << 10, 217203)
    warmup_need(swift.__code__.co_firstlineno == 277 and hf.__code__.co_firstlineno == 3542
                and 277 + len(inspect.getsourcelines(swift)[0]) - 1 == 280
                and 3542 + len(inspect.getsourcelines(hf)[0]) - 1 == 3585,
                "EXACT_NATIVE_RNG_METHOD_SOURCE_EXTENTS")
    return original, rng_chain_projection()
