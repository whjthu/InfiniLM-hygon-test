"""Keep the frozen Accelerate CPU restore window closed to device operations."""
import os
import sys
import threading


RNG_LINE = 313
SCHEMA = "sdxl-ratchet-cp4-cpu-device-boundary-v2"
PASSED_STATIC = {
    "schema": SCHEMA,
    "lazy_init_attempts": 0,
    "out_of_window_or_unexpected_rng_attempts": 0,
    "device_rng_applied": False,
    "device_initialized": False,
    "native_load_state_calls": 1,
    "rng_call_site_line": RNG_LINE,
}


def valid_receipt(value):
    return (type(value) is dict
            and set(value) == set(PASSED_STATIC) | {"native_device_rng_attempts_blocked"}
            and all(type(value[key]) is type(expected) and value[key] == expected
                    for key, expected in PASSED_STATIC.items())
            and type(value["native_device_rng_attempts_blocked"]) is int
            and value["native_device_rng_attempts_blocked"] in (0, 1))


class CPUDeviceBoundary:
    def __init__(self, torch, accelerator_class, native_restore, checkpoint):
        self.cuda = torch.cuda
        self.is_initialized = self.cuda.is_initialized
        self.load_state = accelerator_class.load_state
        if (self.load_state.__globals__.get("load_accelerator_state") is not native_restore
                or native_restore.__globals__.get("torch") is not torch or self.is_initialized()):
            raise ValueError("EXACT_FROZEN_CPU_DEVICE_BOUNDARY_PROVIDERS")
        self.native_restore = native_restore
        self.checkpoint = str(checkpoint)
        self.pid = os.getpid()
        self.thread = threading.get_ident()
        self.active = False
        self.load_calls = 0
        self.lazy_attempts = 0
        self.unexpected_attempts = 0
        self.blocked_attempts = 0
        self.lazy_hook = self._deny_lazy
        self.rng_hook = self._deny_rng
        self.cuda._lazy_init = self.lazy_hook
        self.cuda.set_rng_state_all = self.rng_hook

    def _deny_lazy(self, *args, **kwargs):
        self.lazy_attempts += 1
        raise PermissionError("CPU_PROBE_DEVICE_LAZY_INIT_BLOCKED")

    def _deny_rng(self, *args, **kwargs):
        caller = sys._getframe(1)
        ancestor = caller.f_back
        while ancestor is not None and ancestor.f_code is not self.load_state.__code__:
            ancestor = ancestor.f_back
        if (self.active and self.pid == os.getpid() and self.thread == threading.get_ident()
                and self.blocked_attempts == 0 and len(args) == 1 and not kwargs
                and caller.f_code is self.native_restore.__code__
                and caller.f_lineno == RNG_LINE and ancestor is not None
                and ancestor.f_globals is self.load_state.__globals__):
            self.blocked_attempts += 1
            raise PermissionError("CPU_PROBE_FROZEN_DEVICE_RNG_BLOCKED")
        self.unexpected_attempts += 1
        raise PermissionError("CPU_PROBE_UNEXPECTED_DEVICE_RNG_BLOCKED")

    def restore(self, accelerator):
        bound = accelerator.load_state
        if (self.load_calls or getattr(bound, "__func__", None) is not self.load_state
                or getattr(bound, "__self__", None) is not accelerator
                or self.pid != os.getpid() or self.thread != threading.get_ident()):
            raise ValueError("EXACT_ONE_FROZEN_ACCELERATOR_LOAD_STATE")
        self.load_calls += 1
        self.active = True
        try:
            bound(self.checkpoint)
        finally:
            self.active = False

    def verify(self):
        evidence = {
            "schema": SCHEMA,
            "lazy_init_attempts": self.lazy_attempts,
            "out_of_window_or_unexpected_rng_attempts": self.unexpected_attempts,
            "native_device_rng_attempts_blocked": self.blocked_attempts,
            "device_rng_applied": False,
            "device_initialized": bool(self.is_initialized()),
            "native_load_state_calls": self.load_calls,
            "rng_call_site_line": RNG_LINE,
        }
        if (self.active or self.cuda._lazy_init is not self.lazy_hook
                or self.cuda.set_rng_state_all is not self.rng_hook
                or self.cuda.is_initialized is not self.is_initialized or not valid_receipt(evidence)):
            raise ValueError("EXACT_NO_UNEXPECTED_GPU_ACTIVITY " + str(evidence))
        return evidence
