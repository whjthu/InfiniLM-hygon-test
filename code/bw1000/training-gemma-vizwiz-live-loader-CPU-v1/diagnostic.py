"""Direct native Swift model-free loader diagnostic on the verified VizWiz input."""
import importlib
import inspect
from pathlib import Path
from types import SimpleNamespace

from scalar import projection
from lineage import need
import lineage
import native_route
import sampler_v6 as runtime


SEQ = "28fe9cb927390ad423add8b98411a90fb2d1c801ead124b354802bdd0779ecf6"
MIXIN = "6b6de2e7503ce414cb837961e1355be41a56787ecca502e8570bfcfa36c15ab9"


def provider_source(method, path, signature):
    location = Path(inspect.getsourcefile(method)).resolve(strict=True)
    need(location == native_route.SWIFT / path, "EXACT_ACTUAL_SWIFT_TRAINER_SOURCE_FILE")
    runtime.pin(location, 512 << 10, signature, exact=False)


class LoaderArguments:
    def __init__(self, parsed, dist, rank):
        self.production_values = parsed.training_args
        self.outer = parsed
        self.traversal = native_route.MetadataTraversalArguments(parsed, dist, rank)

    @property
    def process_index(self):
        return self.traversal.process_index

    def __getattr__(self, key):
        if hasattr(self.production_values, key):
            return getattr(self.production_values, key)
        return getattr(self.outer, key)


def diagnose(probe, torch, output, rank, scratch):
    import safetensors
    import safetensors.torch
    from datasets import Dataset
    from swift.trainers import Seq2SeqTrainer

    torch.cuda._lazy_init = probe.deny
    torch.load = torch.serialization.load = probe.deny
    safetensors.safe_open = safetensors.torch.safe_open = safetensors.torch.load_file = probe.deny
    expected, _ = probe.view_rows(probe.readonly(probe.VIEW, probe.VIEW_BYTES, probe.VIEW_SHA))
    probe.validate_processor()
    command = lineage.strict_json(runtime.pin(probe.HERE / "continuous-plan.json", 32768, probe.PLAN_PIN, exact=False))["command"]
    sft, get_dataset = native_route.actual_swift(runtime.pin)
    parsed, load = native_route.original_loader(command, probe.VIEW, probe.PROCESSOR, scratch / "unused", sft, get_dataset)
    unshuffled, shuffled = load(False), load(True)
    order, _, _ = lineage.arrow_projection(unshuffled, shuffled, Dataset, expected, str(probe.VIEW))
    impl = importlib.import_module("swift.dataloader.shard")
    mixin = importlib.import_module("swift.trainers.mixin").DataLoaderMixin
    actual = Seq2SeqTrainer.get_train_dataloader
    need(actual is mixin.get_train_dataloader and native_route.method_globals_are_actual(actual, impl),
         "EXACT_SEQ2SEQ_NATIVE_DATALOADER_METHOD_AND_GLOBALS")
    provider_source(actual, "trainers/mixin.py", MIXIN)
    for name, file, pin in (("_prepare_inputs", "seq2seq_trainer.py", SEQ),
                            ("get_use_logits_to_keep", "mixin.py", MIXIN),
                            ("prepare_logits_to_keep", "mixin.py", MIXIN)):
        provider_source(getattr(Seq2SeqTrainer, name), "trainers/" + file, pin)
    trainer = object.__new__(Seq2SeqTrainer)
    trainer.args = LoaderArguments(parsed, torch.distributed, rank)
    trainer.template = SimpleNamespace(sequence_parallel_size=parsed.sequence_parallel_size)
    trainer.train_dataset = shuffled
    trainer._train_batch_size = 1
    trainer.data_collator = probe.deny
    trainer.accelerator = SimpleNamespace(device=torch.device("cpu"))
    loader = trainer.get_train_dataloader()
    report = projection(trainer, loader, trainer.args, impl.DataLoaderShard)
    runtime.write(output / f"rank-{rank}-loader-geometry.json", dict(rank=rank, scalar=report, actual_loader_length=len(loader),
                  cpu_trainer_constructor_called=False, actual_loader_iterated=False, actual_collator_calls=0))
    sampler = loader.batch_sampler
    need(type(sampler) is impl.BatchSamplerShard and len(loader) == len(sampler) == probe.PER_RANK and
         sampler.rank == rank and all(getattr(sampler,key,None) == val for key,val in runtime.FIELDS.items()),
         "EXACT_NATIVE_RANK_SAMPLER_GEOMETRY")
    indexes = []
    for batch in sampler:
        need(type(batch) is list and len(batch) == 1 and type(batch[0]) is int and
             0 <= batch[0] < probe.N and len(indexes) < probe.PER_RANK, "EXACT_NATIVE_SAMPLER_INDEX")
        indexes.append(batch[0])
    need(len(indexes) == len(set(indexes)) == probe.PER_RANK and not torch.cuda.is_initialized(),
         "EXACT_SAMPLER_ONLY_CPU_COMPLETION")
    runtime.write(output / f"rank-{rank}-map-SHA.json", {"order_SHA256": lineage.digest(lineage.encode(order))})
    return indexes
