    def after_resume(self, model, optimizer, scheduler, step):
        import torch

        binding = json.loads(Path(__file__).with_name("ORIGINAL-5777.json").read_bytes())
        native = optimizer.optimizer
        named = [(name, value) for name, value in model.named_parameters() if value.requires_grad]
        relation = {id(value) for _, value in named}
        group = native.param_groups
        state_steps = {int(slot["step"].item()) for slot in native.state.values()}
        adapter = digest({name: sha256(tensor_bytes(value)).hexdigest() for name, value in named})
        require(type(native) is torch.optim.AdamW and len(group) == 1 and len(named) == len(relation) == 1120
                and relation == {id(value) for value in group[0]["params"]}
                and {id(value) for value in native.state} <= relation
                and state_steps == {1} and step == self.step == 1
                and scheduler.state_dict()["last_epoch"] == 1 and group[0]["lr"] == 1e-4
                and scheduler.get_last_lr() == [1e-4] and adapter == binding["adapter_after_SHA256"],
                "EXACT_NATIVE_ADAMW_SCHEDULER_AND_ADAPTER_CP1_RESTORE")
        exclusive(self.out / "cp1-restore.json", dict(global_step=1, adamw_slot_count=len(native.state),
                  adapter_SHA256=adapter, scheduler_last_epoch=1, applied_lr=group[0]["lr"]))

    def after_schedule(self, scheduler):
        require(scheduler.state_dict()["last_epoch"] == self.step and scheduler.get_last_lr() == [1e-4],
                "EXACT_NATIVE_CONSTANT_SCHEDULE_ADVANCE")
