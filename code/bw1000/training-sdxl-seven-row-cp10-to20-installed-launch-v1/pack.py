"""Build the locally authorized one-use payload without sending it."""
import argparse
from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path
import re
import time

import launch_from_stage as bridge

HERE = Path(__file__).resolve().parent
CHECKOUT = HERE.parents[2]
OLD = CHECKOUT / "coordination/tasks/training-sdxl-seven-row-full25-cp20-ca9dab66b150.json"
ORDINARY = CHECKOUT / "coordination/tasks/training80-20261129-0022utc-53-frozen-natural-rollover-windows-v1.json"


def make(request, transport, revision, user, infiniops, *, authorized, now=time.time):
    bridge.need(authorized is True, "EXPLICIT_ROOT_AUTHORIZATION_REQUIRED")
    original = OLD.read_bytes()
    grant = {
        "schema": "bw1000.sdxl.seven_cp10to20.installed_owner_grant.v1",
        "request": request, "transport_request": transport, "parent": bridge.PARENT, "node": bridge.NODE,
        "stage_request": bridge.INSTALL_REQUEST, "stage_manifest_SHA256": bridge.FULL,
        "source_publication": bridge.SOURCE_PUBLICATION, "source_archive_SHA256": bridge.ARCHIVE_SHA,
        "GPU_GO": True, "ordinary_excluded": True, "no_signal": True, "one_attempt": True,
        "issued_epoch": now(), "holder_terminal": bridge.VACANT_HOLDER, "root_approved": True,
    }
    raw = bridge.wire(grant)
    values = {"old_claim": original, "user_hold": user, "infiniops_hold": infiniops,
              "ordinary_roster": ORDINARY.read_bytes(), "admission": raw}
    payload = {name: b64encode(body).decode("ascii") for name, body in values.items()}
    payload.update(admission_SHA256=sha256(raw).hexdigest(), publication=revision)
    bridge.claim_inputs(payload, now())
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True)
    parser.add_argument("--transport", required=True)
    parser.add_argument("--publication", required=True, help="reviewed new claim publication")
    parser.add_argument("--user-hold", required=True, type=Path)
    parser.add_argument("--infiniops-hold", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--authorize-one-attempt", action="store_true")
    args = parser.parse_args()
    payload = make(args.request, args.transport, args.publication,
                   args.user_hold.read_bytes(), args.infiniops_hold.read_bytes(), authorized=args.authorize_one_attempt)
    raw = bridge.wire(payload)
    with args.output.open("xb") as stream:
        stream.write(raw)
    print(json.dumps({"request": args.request, "transport_request": args.transport, "bytes": len(raw),
                      "payload_SHA256": sha256(raw).hexdigest(),
                      "program_SHA256": sha256((HERE / "launch_from_stage.py").read_bytes()).hexdigest(),
                      "sent": False}, sort_keys=True))


if __name__ == "__main__":
    main()
