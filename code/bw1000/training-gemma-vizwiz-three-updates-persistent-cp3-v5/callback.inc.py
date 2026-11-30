    def on_save(self, args, state, control, **kwargs):
        self.check_time()
        need(state.global_step == UPDATES == len(self.steps) and not self.saved and
             len(self.inputs) == len(self.outputs) == 12 and args.save_only_model is False,
             "EXACT_ONE_NATIVE_FULL_CHECKPOINT_AT_STEP3")
        checkpoint = Path(args.output_dir) / "checkpoint-3"
        need(args.should_save is (self.rank == 0), "EXACT_SINGLE_NATIVE_CHECKPOINT_WRITER")
        required = [f"rng_state_{self.rank}.pth"]
        # Only rank 0 observes the shared writer's files at this callback.
        if args.should_save:
            required.extend(("trainer_state.json", "args.json", "optimizer.pt", "scheduler.pt",
                             "adapter_config.json", "adapter_model.safetensors"))
        need(checkpoint.resolve(strict=True) == checkpoint and
             all((checkpoint / name).is_file() and not (checkpoint / name).is_symlink() for name in required),
             "EXACT_NATIVE_CP3_REQUIRED_MEMBER_PATHS")
        scheduler = self.observer.scheduler_owner.observe(3)
        need(scheduler == self.steps[-1]["native_scheduler"], "EXACT_SAME_SCHEDULER_AT_NATIVE_SAVE")
        self.write("checkpoint-3-state.json", dict(
            request=self.request, rank=self.rank, global_step=3,
            adapter=self.adapter(),
            optimizer=optimizer_fingerprint(self.observer.optimizer.state_dict()),
            scheduler=scheduler["state"],
            RNG=rng_fingerprint(rng_values(torch.cuda.get_rng_state_all))))
        self.saved.append(3)
        self.progress()
        return control
