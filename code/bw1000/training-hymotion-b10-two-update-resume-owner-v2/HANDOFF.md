# HY Motion B10 n17 placement

Render on the local checkout using the exact v1 ten-member source directory.

```sh
python -I -S -B render.py --source "$V1_RUNTIME" --out "$N17_RUNTIME" --parent 1103606 --node f13r1n17
```

The v1 runtime manifest is `965d415fc741f9d1044ff9730e59d3f6570b481cbbae46b5100c097b354329c3`. The v2 runtime manifest is `09eff4af0250417ce228ed5e68e7e835995f984f0aa0064d90d9600dcf3eafd3` (1,277 bytes). Changes are confined to `owner.py`, `guest_guard.py` and `paired_worker.py`. The seven remaining members match v1 byte for byte. Historical zero-GRES `.6156` accounting stays on n14. The new release, grant, step commands, physical snapshot, guest verification, worker and result witness all bind n17. The renderer rejects other nodes and parent jobs.

Stage the ten files plus the v2 manifest in a fresh private target directory through the existing bound transport. Use the original owner CLI with the new manifest.

```sh
/usr/local/python3.12/bin/python3 -I -S -B "$STAGE/owner.py" verify-assets --manifest-sha "$MF"
/usr/local/python3.12/bin/python3 -I -S -B "$STAGE/owner.py" start --manifest-sha "$MF" --request "$REQUEST" --grant "$GRANT" --grant-sha "$GRANT_SHA" --release "$RELEASE" --release-sha "$RELEASE_SHA"
/usr/local/python3.12/bin/python3 -I -S -B "$STAGE/owner.py" readback --manifest-sha "$MF" --request "$REQUEST"
```

The new result prefix is `R/results/hymotion-b10-cp1to2-v2-n17-$REQUEST`. Root must verify current n17 membership and headroom, ordinary exclusion, the matching current n17 holder terminal and physically clean release, same boot and eight PCI, free port, and a fresh n17 grant. The inherited scheduler, cgroup, device, ownership and independent post gates remain in the normal path. The v1 target login check and existing n14 unknown are historical for this variant. The package contains no cancellation or reconciliation of them.

The original two-process B10 pair stays at three planned updates, with the continuous process saving CP1/CP2 and the resumed process consuming only the new CP1. B11 stays development-only.
