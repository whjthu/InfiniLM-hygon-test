# SDXL ratchet CP4 zero-GRES prebind v2

Derived from the `86633533fcad0aab5c0c9e1adb6f027b57f6e14c` package. The original probe `1194900.3753` failed before writing prebind.json. Its shared device hook did not identify which operation it stopped. The authenticated source projection identified one call to set_rng_state_all at line 313 of the pinned checkpointing.py, after CPU RNG restoration, inside a try that catches Exception. Runtime attribution for the old attempt remains unknown.

Stage the new manifest and its files read-only at /cp4-prebind in a fresh target directory. Reuse the v1 DTK runtime, read-only bindings, private scratch and device masks. Use the same 1194900/f13r3n03 placement with fresh authorization and 2 CPU, 16 GiB, zero GRES. Use a fresh probe UUID, a distinct prospective business UUID, a new numbered step, and label sdxl-ratchet-cp4-prebind-<probe[:12]>.

```sh
python3 -B -u /cp4-prebind/prebind.py run \
  --request <new-probe-uuid> --scope <new-business-uuid> \
  --trainer /stock-trainer.py --checkpoint /original-state/checkpoint-3 \
  --original-result /prior-result.json --input /ratchet-input \
  --pipeline /official-sdxl --pipeline-manifest /pipeline-spec/pipeline.json \
  --pipeline-manifest-sha b0a2515ad9a6422d83991788f6af7749bc50812ad0b4e028e52b86350c519175 \
  --work /cp4-output/probe-once
```

The hooks remain installed for the whole process. A device RNG attempt is always blocked. The check admits zero attempts, or a single blocked call made from the verified checkpointing callable at its pinned line, inside the exact native Accelerator.load_state call for the fixed CP3 and on the original process/thread. Every lazy-init attempt and every other device RNG attempt rejects the probe even if native code catches the blocking exception. The check also rejects hook replacement or a real initialized device.

On completed target execution, read prebind.json independently and preserve the exact nine-column UTC C0 row. Both stdout and prebind.json carry device_boundary with the exact blocked count, zero lazy-init and unexpected calls, one native restore call, and false device initialization/application. Existing CPU RNG, private sampler generator, first-exposure and drift checks remain in force. The updated entry.py requires the v2 receipt in the original three-field proof wrapper. A valid CPU diagnostic can report input drift. Its GPU entry consumer still rejects drift. This prebind claims zero optimizer updates.

Local tests use a synthetic call boundary and the real frozen source bytes for loader extraction and source-pin projection. They qualify the branch logic, with runtime evidence reserved for the next target step.
