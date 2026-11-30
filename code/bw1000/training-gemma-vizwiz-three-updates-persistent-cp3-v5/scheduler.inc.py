
EXPECTED_STEP_RATES = (0.0, 0.0001, 9.957224306869053e-05)
EXPECTED_NEXT_RATE = 9.829629131445342e-05


class NativeSchedulerOwner:
    """Read the existing Trainer scheduler at its native boundaries."""
    def __init__(self, trainer, optimizer, torch):
        from accelerate.optimizer import AcceleratedOptimizer
        from swift.optimizers import OptimizerCallback, optimizers_map
        from swift.optimizers import base, mapping
        from swift.trainers.mixin import SwiftMixin
        from transformers import Trainer, optimization

        root = Path(SWIFT)
        expected = SwiftMixin.create_scheduler
        callback = trainer.optimizer_callback
        need(getattr(trainer.create_scheduler, "__func__", None) is expected
             and getattr(trainer.create_scheduler, "__self__", None) is trainer
             and OptimizerCallback is base.OptimizerCallback and optimizers_map is mapping.optimizers_map
             and optimizers_map["default"] is OptimizerCallback and type(callback) is OptimizerCallback
             and callback.trainer is trainer and trainer.args.optimizer is None and trainer.args.optim_args is None,
             "EXACT_ACTUAL_SWIFT_SCHEDULER_OWNER")
        bound_source(expected, root / "trainers/mixin.py", MIXIN, 64818, 64818)
        bound_source(Trainer.create_scheduler, TRAINER_PATH, TRAINER_SHA, 512 << 10)
        bound_source(OptimizerCallback.create_scheduler, root / "optimizers/base.py",
                     "ecaba5a3e1cf8c3bc18bcfbe5856d319e4d228fa77cead7570189bb71b51b25b", 2212, 2212)
        for method in (optimization.get_scheduler, optimization.get_cosine_schedule_with_warmup):
            bound_source(method, TRAINER_PATH.with_name("optimization.py"),
                         "985f8bef608fa57dd2c01e93869424ad193ffe82f03390f22cfd3d3ca99dad27", 55023, 55023)
        self.trainer, self.optimizer, self.wrapper = trainer, optimizer, trainer.optimizer
        self.scheduler = scheduler = trainer.lr_scheduler
        need(type(scheduler) is torch.optim.lr_scheduler.LambdaLR and
             (scheduler.optimizer is optimizer or scheduler.optimizer is self.wrapper) and
             (self.wrapper is optimizer or type(self.wrapper) is AcceleratedOptimizer and
              self.wrapper.optimizer is optimizer),
             "EXACT_TRAINER_OWNED_NATIVE_LAMBDA_LR_AND_ADAMW")
        self.initial_count = scheduler.state_dict()["_step_count"]
        need(self.initial_count == 1, "EXACT_FRESH_NATIVE_SCHEDULER_COUNT")
        self.observe(0)

    def observe(self, completed):
        scheduler = self.scheduler
        state = scheduler.state_dict()
        rate = (*EXPECTED_STEP_RATES, EXPECTED_NEXT_RATE)[completed]
        groups = self.optimizer.param_groups
        need(self.trainer.lr_scheduler is scheduler and self.trainer.optimizer is self.wrapper
             and self.trainer.state.global_step == completed and state["last_epoch"] == completed
             and state["_step_count"] == self.initial_count + completed
             and state["base_lrs"] == [1e-4] * len(groups) and len(groups) > 0
             and scheduler.get_last_lr() == state["_last_lr"] == [group["lr"] for group in groups]
             and all(group["initial_lr"] == 1e-4 and math.isclose(group["lr"], rate, rel_tol=1e-15, abs_tol=0)
                     for group in groups), "EXACT_TRAINER_SCHEDULER_POSITION_AND_RATE")
        return dict(global_step=completed, state=fingerprint(cpu(state)),
                    last_epoch=state["last_epoch"], step_count=state["_step_count"], rates=list(state["_last_lr"]))
