"""A one-use LR override scoped to the existing raw AdamW step."""
from copy import deepcopy
from functools import wraps
import math


CONTROL_LR = 4e-5
CANDIDATE_LR = 2e-5
NOMINAL_BASE_LR = 1e-4
BASELINE_BEFORE = "0eaf2a31a04bd9fed6a7ccdfddc00bf9eebf264bf6a279e7d0e5cf53b4b9439d"
BASELINE_DELTA = .10008236026016265
BASELINE_ARCHIVE_SHA = "265cde3dcc9334dcc9ad0000a0d55644920fb13dbcc53aeeaf0b8c0b72e6e11a"


def lr_need(ok, reason):
    if not ok:
        raise ValueError(reason)


class HalfLRStep:
    def __init__(self, optimizer, scheduler):
        self.opt, self.scheduler = optimizer, scheduler
        self.original = optimizer.step
        self.previous_instance_step = vars(optimizer).get("step", None)
        self.attempted = self.in_call = self.armed = self.completed = False
        self.receipt = None
        lr_need(callable(self.original), "EXACT_NATIVE_ADAMW_INSTANCE_STEP")

        @wraps(self.original)
        def bounded(*args, **kwargs):
            lr_need(not self.attempted, "EXACT_SINGLE_BOUNDED_NATIVE_ADAMW_STEP")
            self.attempted = True
            self.in_call = True
            try:
                value = self.original(*args, **kwargs)
                lr_need(self.completed and not self.armed, "EXACT_ACTUAL_RAW_STEP_POST_HOOK")
                return value
            finally:
                if self.armed:
                    self.group["lr"] = CONTROL_LR
                    self.armed = False
                self.in_call = False
        self.wrapper = bounded
        optimizer.step = bounded

    def arm(self, optimizer, index):
        schedule = self.scheduler
        lr_need(optimizer is self.opt and index == 2 and self.in_call and not self.armed and not self.completed
                and len(optimizer.param_groups) == 1, "EXACT_RAW_CURRENT_CP2_PRE_STEP")
        self.group = group = optimizer.param_groups[0]
        self.state = deepcopy(schedule.state_dict())
        self.names = tuple(id(p) for p in group["params"])
        self.other_fields = deepcopy({k:v for k,v in group.items() if k not in ("lr", "params")})
        lr_need(type(group["lr"]) is float and group["lr"] == CONTROL_LR and
                group["initial_lr"] == NOMINAL_BASE_LR and schedule.get_last_lr() == [CONTROL_LR]
                and self.state["base_lrs"] == [NOMINAL_BASE_LR] and self.state["last_epoch"] == 2
                and len(self.names) == len(set(self.names)) == 372, "EXACT_RESTORED_CONTROL_LR_AND_SCHEDULER")
        self.armed = True
        group["lr"] = CANDIDATE_LR

    def raw_return(self, optimizer, index):
        lr_need(self.in_call and self.armed and not self.completed and optimizer is self.opt and index == 3 and
                optimizer.param_groups[0] is self.group and len(optimizer.param_groups) == 1 and
                self.group["lr"] == CANDIDATE_LR and self.scheduler.state_dict() == self.state and
                tuple(id(p) for p in self.group["params"]) == self.names and
                {k:v for k,v in self.group.items() if k not in ("lr", "params")} == self.other_fields,
                "EXACT_NATIVE_ADAMW_APPLIED_HALF_LR_WITH_UNCHANGED_BASE")
        self.group["lr"] = CONTROL_LR
        self.armed = False
        self.completed = True

    def scheduler_return(self, index):
        state = self.scheduler.state_dict()
        lr_need(not self.in_call and not self.armed and self.completed and self.receipt is None and index == 3
                and state["last_epoch"] == 3 and state["_step_count"] == self.state["_step_count"] + 1
                and state["base_lrs"] == self.state["base_lrs"] == [NOMINAL_BASE_LR]
                and self.group["initial_lr"] == NOMINAL_BASE_LR
                and tuple(id(p) for p in self.group["params"]) == self.names
                and self.scheduler.get_last_lr() == [self.group["lr"]]
                and math.isclose(self.group["lr"], 6e-5, rel_tol=1e-15, abs_tol=0),
                "EXACT_NATIVE_SCHEDULER_ADVANCE_AFTER_LR_RESTORATION")
        self.receipt = dict(source_step=2, applied_update=3, original_restored_lr=CONTROL_LR,
                            actual_adamw_lr=CANDIDATE_LR, restored_before_scheduler=True,
                            scheduler_last_epoch_before=2, scheduler_last_epoch_after=3,
                            scheduler_next_lr=self.group["lr"], initial_lr=NOMINAL_BASE_LR,
                            scheduler_base_lrs=state["base_lrs"], optimizer_groups=1, named_slots=len(self.names))
        return self.receipt

    def close(self):
        lr_need(self.opt.step is self.wrapper and not self.armed and not self.in_call and self.receipt is not None,
                "EXACT_FINISHED_AND_OWNED_NATIVE_ADAMW_WRAPPER")
        if self.previous_instance_step is None:
            del self.opt.step
        else:
            self.opt.step = self.previous_instance_step
