"""Bind original .5856 from the existing authenticated observation for the vacancy role."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

REQUEST = "3ca69456e9eb49e5bff5db33b0a98a5d"
OBSERVED_SHA = "22fff3c16cf088ce8f391e6c78c063df5c7aee20b4a25420aba9ad8405c8223f"
SCOPE = "14e39eff7c604b4ca6fa80e5e6aea8aa"
WAVE = "d79f546d01e44ed48a55b2668a4e6aa2"
ROW = ["1103606.5856", "training80-dcu-standby-d79f546d01e4-f13r1n12", "COMPLETED", "0:0", "10811",
       "f13r1n12", "cpu=8,gres/dcu=8,mem=16G,node=1", "2026-11-30T02:41:35", "2026-11-30T05:41:46"]
PINS = {
    "submission": "1c53129cc598b4dd15c7c6d8aa4c66660c517a65143595ed2b25c727130de962",
    "expected": "e91592c58fe576eba0a33c98afea4253309ea2b5b0552799f7abfdd1c7d5f158",
    "worker": "6e816e20507243da103016e7224779db362d62330ee61d4be9ede69377a79138",
    "terminal": "29f8c945c684feffa35135d0885f95c86c68bc4043356ac5f1ce3960ed291f98",
}


def exact(value, error):
    if not value:
        raise ValueError(error)


def compile_evidence(raw, acknowledged):
    exact(sha256(raw).hexdigest() == OBSERVED_SHA, "EXACT_ORIGINAL_5856_AUTHENTICATED_OBSERVATION_BYTES")
    outer = json.loads(raw)
    proof = outer["response"]
    stand = proof["standby_scope"]
    exact(outer["request"] == proof["request"] == REQUEST and outer["rc"] == 0 and
          outer["authority_verified"] is outer["remote_received"] is True and
          proof["last_actual_gpu_rows"][0] == ROW and stand["scope"] == WAVE and
          {name: stand[name]["SHA256"] for name in PINS} == PINS, "EXACT_5856_LAST_GPU_AND_ORIGINAL_RECEIPT_PINS")
    expected, worker, terminal = (stand[name]["values"] for name in ("expected", "worker", "terminal"))
    exact(expected == dict(label=ROW[1], request=WAVE, seconds=10792) and worker["step"] == terminal["step"] == ROW[0]
          and worker["worker_pid"] == 2025036 and terminal["state"] == "WORKER_RETURNED" and
          worker["epoch"] + expected["seconds"] <= terminal["epoch"], "EXACT_ACTUAL_FULL_NATURAL_WORKER_BUDGET")
    exact(acknowledged is True, "EXPLICIT_OPERATOR_NO_INCUMBENT_SIGNAL_OBSERVED")
    return dict(request=SCOPE, custody_kind="EMPTY_AFTER_NATURAL_TERMINAL", holder_row=ROW, standby_request=WAVE,
                original_standby_SHA256=PINS, no_incumbent_signal=True,
                signal_attestation_basis="operator observed no signal; no retrospective signal audit",
                evidence_request=REQUEST, evidence_SHA256=OBSERVED_SHA)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-incumbent-signal-observed", action="store_true")
    args = parser.parse_args()
    value = compile_evidence(args.observation.read_bytes(), args.no_incumbent_signal_observed)
    data = (json.dumps(value, sort_keys=True, indent=2) + "\n").encode()
    with args.output.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    print(sha256(data).hexdigest())


if __name__ == "__main__":
    main()
