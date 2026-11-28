"""Render a fresh MiniCPM producer/independent reload from the exact native prefix."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "training-minicpm-off-native-two-updates-v1"
OLD_MANIFEST = "3db255d806b166507538abdb4f930157e2d4622395307292d27c03316312da6e"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def patch(raw, changes):
    text = raw.decode()
    for old, new in changes:
        if text.count(old) != 1:
            raise ValueError("Frozen source anchor differs: " + old[:85])
        text = text.replace(old, new)
    return text.encode()


def render():
    manifest = (OLD / "SOURCE_FILES.json").read_bytes()
    if sha(manifest) != OLD_MANIFEST:
        raise ValueError("Frozen native prefix manifest differs")
    files = {}
    for name, expected in json.loads(manifest)["files"].items():
        raw = (OLD / name).read_bytes()
        if {"bytes": len(raw), "SHA256": sha(raw)} != expected:
            raise ValueError("Frozen native prefix member differs: " + name)
        files[name] = raw

    files["off_callback.py"] = patch(files["off_callback.py"], (
        ("from scope_contract import audit_update, parameter_identity", "from scope_contract import audit_update, parameter_identity\nimport ordered_optimizer as order"),
        ("        self.step_hooks = ", '''        require(state.global_step == 0, "OFF_ORDER_FRESH_STEP_ZERO")
        packed = self.actual_optimizer.state_dict()
        require(not packed["state"] and not self.actual_optimizer.state, "OFF_ORDER_FRESH_EMPTY_ADAMW")
        self.optimizer_order = order.layout(self.actual_optimizer, self.model, packed)
        order.durable(self.root / order.BEGIN, dict(schema=order.SCHEMA, request=self.config["request"],
                      rank=self.rank, step=0, groups=self.optimizer_order))
        self.step_hooks = '''),
        ("        self.saved.append(2)", '''        moments = order.capture_final(self.actual_optimizer, self.model, self.optimizer_order, torch)
        order.durable(self.root / order.FINAL, dict(schema=order.SCHEMA, request=self.config["request"],
                      rank=self.rank, step=2, groups_SHA256=order.pin(self.optimizer_order), moments=moments))
        self.saved.append(2)'''),
    ))
    files["stage.py"] = patch(files["stage.py"], (
        ('"render_worker.py", "reload_cp2.py")', '"render_worker.py", "reload_cp2.py", "ordered_optimizer.py")'),
    ))
    files["render_worker.py"] = patch(files["render_worker.py"], (
        ('"training-minicpm-off-native2-" + request[:12]', '"training-minicpm-off-order2-" + request[:12]'),
        ('"1fde0c1744ce40898ed9d7a2724f0fac"}', '"1fde0c1744ce40898ed9d7a2724f0fac", "c6dab1cb20894c45a2bf140a15fb0f2f"}'),
        ("('scope_contract.py','off_callback.py','off_inputs.py','render_worker.py','reload_cp2.py')",
         "('scope_contract.py','off_callback.py','off_inputs.py','render_worker.py','reload_cp2.py','ordered_optimizer.py')"),
        ("{{'scope_contract.py','off_callback.py','off_inputs.py','render_worker.py','reload_cp2.py'}}",
         "{{'scope_contract.py','off_callback.py','off_inputs.py','render_worker.py','reload_cp2.py','ordered_optimizer.py'}}"),
        ("        evidence['independent_CPU_reload_required']=True", '''        import ordered_optimizer as order
        optimizer_order, _, _ = order.read_rank_proof(RUN,REQUEST,read(RUN/'continuous-checkpoint-2-files.json'))
        order.durable(RUN/order.SUMMARY,optimizer_order)
        evidence['optimizer_order_summary']=file_pin(RUN/order.SUMMARY)
        evidence['independent_CPU_reload_required']=True'''),
    ))
    files["reload_cp2.py"] = patch(files["reload_cp2.py"], (
        ("from render_worker import check_scope", "from render_worker import check_scope\nimport ordered_optimizer as order"),
        ("    adapter, optimizer, scheduler = loader(root)", '''    optimizer_order, groups, moments = order.read_rank_proof(run, scope["request"], record)
    summary, summary_pin = order.read_bound(run / order.SUMMARY, 2 << 20, json.load, result["optimizer_order_summary"])
    need(summary == optimizer_order, "OFF_ORDER_FRESH_EXACT_EIGHT_RANK_SUMMARY")
    adapter, optimizer, scheduler = loader(root, groups, moments, optimizer_order["optimizer_pt"])'''),
        ("                scheduler=scheduler, checkpoint_members=14, rng_members_hashed=8,", '''                scheduler=scheduler, checkpoint_members=14, rng_members_hashed=8,
                optimizer_order_summary_SHA256=summary_pin["SHA256"],
                optimizer_ordered_groups_SHA256=optimizer_order["ordered_groups_SHA256"],
                optimizer_ordered_step2_moments_SHA256=optimizer_order["ordered_step2_moments_SHA256"],
                same_eight_rank_and_serialized_optimizer_ownership=True, historical_CP2_order_inferred=False,'''),
        ("    def loader(root):", "    def loader(root, groups, moments, optimizer_pin):"),
        ('''        adapter = fingerprint(load_file(str(root / "adapter_model.safetensors"), device="cpu"))
        opt = torch.load(root / "optimizer.pt", map_location="cpu", weights_only=True)''',
         '''        adapter_state = load_file(str(root / "adapter_model.safetensors"), device="cpu")
        adapter = fingerprint(adapter_state)
        opt, _ = order.read_bound(root / "optimizer.pt", 256 << 20,
                    lambda stream: torch.load(stream, map_location="cpu", weights_only=True), optimizer_pin)
        order.verify_checkpoint(opt, groups, moments, adapter_state, torch)
        del adapter_state'''),
    ))
    files["ordered_optimizer.py"] = (HERE / "ordered_optimizer.py").read_bytes()
    files["HANDOFF.md"] = (HERE / "HANDOFF.md").read_bytes()
    files.pop("check_local.py")
    for name, raw in files.items():
        if name.endswith(".py"):
            compile(raw, name, "exec")
    mf = (json.dumps({"files": {name: {"bytes": len(raw), "SHA256": sha(raw)} for name, raw in files.items()}},
                     sort_keys=True, separators=(",", ":")) + "\n").encode()
    return {**files, "SOURCE_FILES.json": mf}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    files = render()
    args.output.mkdir(mode=0o700)
    for name, data in files.items():
        with (args.output / name).open("xb") as stream:
            stream.write(data)
    print(sha(files["SOURCE_FILES.json"]))


if __name__ == "__main__":
    main()
