"""Explicit horizon-only bridge for the exact original seven-row native CP25."""
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import compare_cp20 as original


OLD_HORIZON, NEW_HORIZON, ROWS = 25, 100, 7
LR = 1e-4
TRAINER = "cc8bd4a3cdeb890c7ee2f13d8c7d2f1135fcc048c6b4a52dd4bc6beadd72b68f"
HELPER = "7105c88a0f9a292396c37acec217e66e8cc60f7142903251a8be219544e223f0"
PARENT_STATE = "cdb40bb5465b82b10a141b823f131633fa80317aceabe983a3b5e96e1bccae65"
CHECKPOINTS = (80, 90, 100)


def utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def horizon(old, current):
    source, target = old["plan"], current["plan"]
    need((source["max_train_steps"], source["num_train_epochs"], target["max_train_steps"],
          target["num_train_epochs"]) == (25, 4, 100, 15)
         and (source["lr_scheduler"], source["learning_rate"], source["lr_warmup_steps"]) == ("constant", LR, 0)
         and len(old["data"]["records"]) == ROWS, "EXACT_CONSTANT_POSITIVE_CP25_HORIZON")
    mapped = deepcopy(current)
    mapped["plan"].update(max_train_steps=25, num_train_epochs=4)
    need(mapped == old, "ONLY_MAX_STEPS_AND_DERIVED_EPOCH_COUNT_MAY_DIFFER")


def lr_state(state, step):
    groups = state["optimizer"]["param_groups"]
    scheduler = state["scheduler"]
    rates = [g["lr"] for g in groups]
    need(rates == [LR] and all(g["lr"] == g["initial_lr"] == LR for g in groups)
         and scheduler["base_lrs"] == scheduler["_last_lr"] == rates
         and scheduler["last_epoch"] == step and scheduler["_step_count"] == step + 1,
         "EXACT_ADAMW_AND_CONSTANT_LR_SCHEDULER_POSITION")
    return rates


def progress(work, request, status, completed, stage, error=None):
    path = work / "state.json"
    with NamedTemporaryFile(mode="w", prefix=".state.", dir=work, encoding="utf-8", delete=False) as stream:
        json.dump(dict(run_id=request, status=status, heartbeat_utc=utc(), stage=stage,
                       completed_optimizer_returns=completed, planned_updates=75, error_code=error,
                       terminal_result_path=os.environ.get("SDXL_CONTINUATION100_HOST_RESULT", str(work / "result.json"))),
                  stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(stream.name, path)


def append(path, item):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(item, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def restore_native(native, session, path, document, work, request):
    need(document["step"] == 25 and document["state_sha256"] == PARENT_STATE and session.restored is None,
         "EXACT_CP25_STATE_BEFORE_NEW_NATIVE_TRAINING")
    target = session.contract
    horizon(document["contract"], target)
    session.contract = document["contract"]
    try:
        step = native(session, path)
    finally:
        session.contract = target
    need(step == session.step == 25 and session.restored["state_sha256"] == PARENT_STATE
         and (session.sampler.epoch, session.sampler.consumed) == (3, 4),
         "EXACT_APPLIED_PARENT_STATE_AND_NATIVE_EPOCH_CURSOR")
    lr_state(dict(optimizer=session.optimizer.state_dict(), scheduler=session.scheduler.state_dict()), 25)
    restored = dict(restored_state_SHA256=PARENT_STATE, original_manifest_SHA256=session.restored["manifest_sha256"],
                    target_horizon=100, input_cursor_epoch=3, input_cursor_consumed=4, rates=[LR],
                    changed_fields=["plan.max_train_steps", "plan.num_train_epochs"])
    with (work / "horizon-bridge.json").open("x", encoding="utf-8") as stream:
        json.dump(restored, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    progress(work, request, "RUNNING", 0, "RESTORED_NATIVE_CP25")
    return step


def install(helper, checkpoint, document, work, request):
    import torch

    cls = helper.NativeCheckpointSession
    native, advance = cls.restore_checkpoint, cls.advance
    pending, returned = {}, {}

    def restore(self, folder):
        need(folder == checkpoint and self.args.max_train_steps == 100 and not pending and not returned,
             "ONLY_EXACT_ORIGINAL_CP25_TO100_RESTORE")
        step = restore_native(native, self, folder, document, work, request)
        optimizer = getattr(self.optimizer, "optimizer", self.optimizer)
        need(type(optimizer) is torch.optim.AdamW, "EXACT_RAW_ADAMW")
        ids = [id(parameter) for group in optimizer.param_groups for parameter in group["params"]]
        need(len(ids) == len(set(ids)) and sorted(ids) == sorted(id(t) for _, t in self.named),
             "EXACT_ALL_NATIVE_ADAPTER_OPTIMIZER_MEMBERS")

        def before(live, _args, _kwargs):
            ordinal = self.step + 1
            need(live is optimizer and not pending and not returned and 26 <= ordinal <= 100
                 and self.batch_witness is not None, "EXACT_NEXT_NATIVE_ADAMW_PRE_BOUNDARY")
            rates = lr_state(dict(optimizer=optimizer.state_dict(), scheduler=self.scheduler.state_dict()), ordinal - 1)
            prior = helper.state_sha(helper.cpu_tree(dict(self.named)))
            row = dict(step=ordinal, applied_LR=rates, parameters_before_SHA256=prior)
            pending.update(row)
            append(work / "optimizer-intent.ndjson", row)

        def after(live, _args, _kwargs):
            need(live is optimizer and pending["step"] == self.step + 1 and not returned, "EXACT_RAW_ADAMW_RETURN")
            final = helper.state_sha(helper.cpu_tree(dict(self.named)))
            returned.update(pending, parameters_after_SHA256=final,
                            parameters_changed=(final != pending["parameters_before_SHA256"]))
            pending.clear()
            append(work / "raw-optimizer-return.ndjson", returned)
            need(returned["parameters_changed"], "POSITIVE_LR_BUT_UNCHANGED_ADAPTER")

        self._prior_horizon_handles = (optimizer.register_step_pre_hook(before), optimizer.register_step_post_hook(after))
        return step

    def checked_advance(self, batch, step):
        need(step == returned["step"] and not pending, "EXACT_UNSKIPPED_NATIVE_ADAMW_BEFORE_ADVANCE")
        result = advance(self, batch, step)
        rates = lr_state(dict(optimizer=self.optimizer.state_dict(), scheduler=self.scheduler.state_dict()), step)
        append(work / "optimizer-return.ndjson", {**returned, "after_scheduler_LR": rates,
                                                  "sample_witness": self.batch_witness})
        returned.clear()
        progress(work, request, "RUNNING", step - 25, "NATIVE_UPDATES")
        return result

    cls.restore_checkpoint = restore
    cls.advance = checked_advance


def main():
    # Run the exact native trainer with its original file path and all original CLI options.
    path = Path(sys.argv[1])
    args = sys.argv[2:]

    def flag(name):
        need(args.count(name) == 1 and args.index(name) + 1 < len(args), "EXACT_ORIGINAL_CLI_OPTION")
        return args[args.index(name)+1]

    request = os.environ["SDXL_SINGLE_DCU_OWNER_REQUEST"]
    need(os.environ.get("SDXL_CONTINUATION100_REQUEST") == request and path.is_absolute()
         and flag("--max_train_steps") == "100" and flag("--lr_scheduler") == "constant"
         and float(flag("--learning_rate")) == LR and flag("--lr_warmup_steps") == "0",
         "EXCLUSIVE_SINGLE_DCU_CONSTANT_LR_HORIZON100")
    checkpoint = Path(flag("--gencuda_external_resume_from_checkpoint"))
    archive = original.original_archive(Path(__file__).resolve().with_name("archive.json"))
    need(checkpoint == original.original_path(checkpoint.parent, archive, 25)
         and os.statvfs(checkpoint).f_flag & os.ST_RDONLY, "EXACT_FROZEN_ORIGINAL_CP25")
    raw = original.open_pin(path, 256 << 10)
    need(sha256(raw).hexdigest() == TRAINER, "EXACT_STOCK_HIP_TRAINER_BYTES")
    sys.path.insert(0, str(path.parent))
    import sdxl_hip_checkpoint as helper

    source = Path(helper.__file__)
    need(source == path.with_name("sdxl_hip_checkpoint.py") and
         sha256(original.open_pin(source, 256 << 10)).hexdigest() == HELPER, "EXACT_CHECKPOINT_HELPER_IDENTITY")
    work = Path(flag("--output_dir")).parent
    install(helper, checkpoint, helper.preflight(checkpoint), work, request)
    sys.argv = [str(path), *args]
    exec(compile(raw, str(path), "exec"),
         {"__name__": "__main__", "__file__": str(path), "__package__": None, "__spec__": None})


if __name__ == "__main__":
    main()
