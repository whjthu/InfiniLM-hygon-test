# VizWiz native Arrow and rank-order witness

Render locally into a fresh directory using `python -B render.py --output <new-directory>`.
Stage the six exact rendered members and SOURCE_FILES.json as a read-only source bind.
Use the existing Gemma DTK image, Swift and Transformers mounts, and processor-only mount.
Keep the original 345722-byte training JSONL and processor at their canonical absolute paths in the guest. Both mounts must be read-only on the effective file descriptors. No image bind is needed by this metadata probe. Keep the project results output under a previously existing writable parent and allocate a fresh owner-0700 node-local path below /tmp, at most 42 bytes long. The process owns that path's rank caches and keeps their cleanup separate from its proven local FileStore retirement.

Run inside one independently accounted zero-GRES Slurm step on the admitted node, with 8 CPUs, 32 GiB and a 300-second external cap. The program has an internal bounded 210-second rank lifecycle. Bind only the established Gemma offline runtime `/swift-runtime` and `/minicpm-transformers`; use the original Python 3.10 / PYTHONPATH precedence with no CUDA or ROCm device injection. Example guest command, after producing real values for the scoped arguments:

```sh
env CUDA_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
  PYTHONPATH=/minicpm-transformers:/swift-runtime/site \
  /usr/bin/python3 -B /vizwiz-arrow-source/probe.py --request <new-32-hex> \
  --parent <actual-parent> --node <approved-node> --source-manifest-SHA256 <exact-hex> \
  --output <new-project-results-dir-containing-request> --scratch <new-empty-private-tmp-dir>
```

Only `result.json` and its bounded stdout summary are intended for outer review. Keep `vizwiz-native-arrow.private.json` and all eight rank Arrow reports in the private target namespace. Require the independent original numbered step UTC accounting to succeed with zero GRES before adopting the SHA of the proof. The callback consumes the proof as `vizwiz_native_arrow` with that file SHA.

The worker calls production Swift argument parsing and `SwiftSft._get_dataset` for the canonical train-only file, then calls the deployed `DataLoaderMixin.get_train_dataloader` and iterates the actual native shards with a metadata-only collation, using 0 workers. It verifies and retains all 800 physical occurrences and the first 12 draws per rank in the callback interface. The production count of 4 workers is checked in parsed arguments. Exact production runtime tensor/collator and real-forward order remain separate gates. No model, optimizer, training inputs outside the frozen train view, image bodies, or blind evaluation is accessed.
