"""Render the VizWiz keeper with the actual neutral-cwd and clean follow-up gates."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import ModuleType


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SOURCE = HERE.parent / "training-gemma-vizwiz-three-updates-authority-alias-v2/render.py"
SOURCE_SHA = "085cf19d9381f41bda2cb247a1433809b3be26f6bfda994c1df0fcc9f1727d98"
V2_MF = "e63dfdb1ce18481526d0ae61c989545b78e41ff51841d656248c1ccdfecdd0c5"
COMPUTE_SHA = "ae92d5818b7bb8e5c2ea0323d58a93170ae5a9f2069c19e9a66065ec1e5e61a6"
FAILURE = "training-vizwiz-6133-native-readonly-bind-terminal-and-zero-card-reproduction.json"
FAILURE_SHA = "40046a254b72dee5d7b5a02a81904f1a8559c78fba420ea7f1905a1d6a6ba73f"
QUALIFIER = "training-vizwiz-6137-to-6139-neutral-host-cwd-zero-card.json"
QUALIFIER_SHA = "27d38d896e91950592e0a42884318234496ec8bd7f8ab4e8bf5ff44729de9b59"
ORIGINAL_TERMINAL_SHA = "576dc5c0173f3d82043104dda027cd760804b7ca443bfa5748e11d7e35f02ac6"
PROOF_WRAPPER_SHA = "3470ee046d5f83f55690eb7c9ca89592ce3fd0b928be2cac4fafb3bd0fe6bd60"


def exact(path, pin):
    data = path.read_bytes()
    if sha256(data).hexdigest() != pin:
        raise ValueError("EXACT_FROZEN_PREDECESSOR_OR_PUBLIC_EVIDENCE")
    return data


def facts():
    archive = REPO / "results/bw1000/2026-11-30"
    failed = json.loads(exact(archive / FAILURE, FAILURE_SHA))
    report = json.loads(exact(archive / QUALIFIER, QUALIFIER_SHA))
    neutral = report["neutral_host_working_directory"]
    if failed["observed"] != dict(native_witness_entry_present=False, forward_occurrences=0,
                                  actual_optimizer_updates=0, independent_post_clear=True, owned_tree_reaped=True) or (
            neutral["changed"] != "srun --chdir=/" or neutral["passed"] is not True or
            neutral["worker"]["source_manifest_SHA256"] != COMPUTE_SHA or report["DCU_allocated"] != 0):
        raise ValueError("EXACT_PUBLIC_CAUSAL_RECORDS")
    return failed, report, neutral


INCLUDE = '''def alias_proof(value, request):
    reply = value["response"]
    need(value["authority_verified"] is value["remote_received"] is True and value["rc"] == 0 and
         value["remote_outcome"] == "RESPONSE_OBSERVED" and value["request"] == reply["request"] == NEUTRAL_INDEPENDENT and
         reply["original"] == NEUTRAL_REQUEST and request not in (NEUTRAL_REQUEST, OLD_SCOPE) and
         reply["result_SHA256"] == NEUTRAL_RESULT_SHA and reply["original_stdout_SHA256"] == NEUTRAL_STDOUT_SHA and
         reply["exact_worker"] == NEUTRAL_WORKER and reply["accounting"] == NEUTRAL_ROWS,
         "EXACT_INDEPENDENT_6139_NEUTRAL_HOST_CWD_PROOF")
    row = NEUTRAL_ROWS[-1]
    end(row, lambda item: item[2:4] == ["COMPLETED", "0:0"], time.time())
    return row


def actual_alias_result():
    path = RESULTS / ("training-gemma-vizwiz-native-three-" + NEUTRAL_REQUEST) / "result.json"
    read(path, 65536, NEUTRAL_RESULT_SHA)


def qualified_followup(release, request, terminal, now, reader=document):
    need(release == dict(request=request, parent=PARENT, node=NODE, kind=FOLLOWUP,
                         independent_observer=True, original_request=OLD_SCOPE,
                         original_terminal_SHA256=ORIGINAL_TERMINAL_SHA),
         "EXACT_REQUEST_BOUND_ORIGINAL_6133_CLEAN_HANDOFF")
    root = RESULTS / ("training-gemma-vizwiz-native-three-" + OLD_SCOPE)
    joins = {name: reader(root / name, signature=stamp, private=True) for name, stamp in OLD_PINS.items()}
    dispatch, keeper, native = (joins[name] for name in ("dispatch-terminal.json", "keeper-outcome.json",
                                                        "compute-outcome.json"))
    before, after = (joins[name] for name in ("authority/pre.json", "authority/post.json"))
    gpu, post, pre = (OLD_ROWS[name] for name in ("gpu", "post", "pre"))
    for row in (gpu, post, pre):
        end(row, terminal, now)
    roles = dispatch["roles"]
    need(set(roles) == {"pre", "gpu", "post"} and all(roles[phase]["terminal"]["row"] == OLD_ROWS[phase] for phase in roles)
         and dispatch["request"] == keeper["request"] == native["request"] == OLD_SCOPE
         and dispatch["GPU_terminal"] == keeper["GPU_terminal"] == gpu and native["step"] == gpu[0]
         and dispatch["GPU_attempted"] is keeper["GPU_attempted"] is True
         and dispatch["independent_post_clear"] is keeper["independent_post_clear"] is True
         and keeper["passed"] is False and keeper["evidence"]["owned_tree_reaped"] is True
         and keeper["evidence"]["reduction"] == {"attempted": False, "GPU_witness_entry_absent": True}
         and keeper["ranks_planned"] == 8 and keeper["forwards_planned"] == 96 and keeper["updates_planned"] == 3
         and native["cleanup_complete"] is True and native["native_returncode"] == 1 and native["boot_id"] == after["boot_id"],
         "EXACT_ORIGINAL_FAILED_GPU_AND_OWNED_CLEAN_OUTPUTS")
    pci, port = before["pci"], before["master_port"]
    need(len(pci) == len(set(pci)) == 8 and pci == sorted(pci) and all(PCI.fullmatch(item) for item in pci),
         "EXACT_EIGHT_ORIGINAL_PHYSICAL_PCIS")
    physical_ok(before, OLD_SCOPE, "pre", pre, port, pci)
    physical_ok(after, OLD_SCOPE, "post", post, port, pci, before["boot_id"])
    need(after["prior_terminal_step"] == gpu[0] and after["prior_terminal_live_PIDs"] == []
         and after["owned_registry_live_PIDs"] == [] and after["owned_tree_reaped"] is True
         and after["monotonic_ns"] > before["monotonic_ns"] and utc(gpu[8]) <= utc(post[7]),
         "EXACT_ORIGINAL_INDEPENDENT_POST_AFTER_FAILED_GPU")
    return gpu, pci, after["boot_id"]


def release_chain(release, request, terminal, now):
    if release.get("kind") == FOLLOWUP:
        gpu, pci, boot = qualified_followup(release, request, terminal, now)
        return gpu, pci, (gpu, OLD_ROWS["post"]), boot
    holder, pci = handoff(release, request, terminal, now)
    return holder, pci, (), None


def check_followup_accounting(clock, rows):
    if rows:
        current = accounting(clock, [row[0] for row in rows])
        need(sorted(current) == sorted(rows), "EXACT_CURRENT_ORIGINAL_6133_AND_6134_ACCOUNTING")
'''


def render():
    module = ModuleType("frozen_vizwiz_v2_renderer")
    module.__file__ = str(SOURCE)
    exec(compile(exact(SOURCE, SOURCE_SHA), str(SOURCE), "exec"), module.__dict__)
    files, active, predecessor = module.render()
    module.need((active, predecessor) == (COMPUTE_SHA, V2_MF), "EXACT_QUALIFIED_V2_RENDER")
    fail, report, neutral = facts()
    pins = {name: fail["hashes"][name] for name in ("dispatch-terminal.json", "keeper-outcome.json",
             "compute-outcome.json", "authority/pre.json", "authority/post.json")}
    symbols = {
        "NEUTRAL_INDEPENDENT": report["independent_all_terminal_request"], "NEUTRAL_REQUEST": neutral["request"],
        "NEUTRAL_RESULT_SHA": neutral["result_SHA256"], "NEUTRAL_STDOUT_SHA": neutral["stdout_SHA256"],
        "NEUTRAL_WORKER": neutral["worker"], "NEUTRAL_ROWS": report["accounting_UTC"],
        "PROOF_WRAPPER_SHA": PROOF_WRAPPER_SHA, "FAILURE_SHA": FAILURE_SHA, "QUALIFIER_SHA": QUALIFIER_SHA,
        "FOLLOWUP": "AFTER_6133_INDEPENDENT_CLEAN_POST", "ORIGINAL_TERMINAL_SHA": ORIGINAL_TERMINAL_SHA,
        "OLD_ROWS": fail["steps_UTC"], "OLD_PINS": pins,
    }
    text = files["keeper.py"].decode()
    swap = module.swap
    text = swap(text, 'def need(ok, reason):',
                "\n".join(f"{key} = {value!r}" for key, value in symbols.items()) + "\n\n\ndef need(ok, reason):")
    before = text.index("def alias_proof(")
    after = text.index("def grant_gate(", before)
    text = text[:before] + INCLUDE + "\n\n" + text[after:]
    text = swap(text, 'request != OLD_SCOPE, "EXACT_FRESH_V2_VIZWIZ_REQUEST_UUID"',
                'request not in (OLD_SCOPE, NEUTRAL_REQUEST), "EXACT_FRESH_V3_VIZWIZ_REQUEST_UUID"')
    text = swap(text, 'return "gemma-vizwiz-native-three-auth-v2-" + request[:12]',
                'return "gemma-vizwiz-native-three-cwd-v3-" + request[:12]')
    text = swap(text, '        return [argv[0], "--threads=1", "--kill-on-bad-exit=1", *argv[1:]]',
                '''        common = [argv[0], "--threads=1", "--kill-on-bad-exit=1"]
        if phase == "gpu":
            common.append("--chdir=/")
        return [*common, *argv[1:]]''')
    text = swap(text, 'def compute(args, base):\n    step = step_of(True)',
                'def compute(args, base):\n    need(Path.cwd() == Path("/"), "EXACT_ACTUAL_NEUTRAL_HOST_STEP_CWD")\n    step = step_of(True)')
    text = swap(text, '    qualified = alias_proof(document(args.alias_proof, signature=alias_pin, private=True), request)',
                '''    need(alias_pin == PROOF_WRAPPER_SHA, "EXACT_6139_INDEPENDENT_AUTHENTICATED_WRAPPER_PIN")
    qualified = alias_proof(document(args.alias_proof, signature=alias_pin, private=True), request)
    actual_alias_result()''')
    text = swap(text, '        holder, pci = handoff(release, request, terminal, time.time())',
                '''        holder, pci, followup, former_boot = release_chain(release, request, terminal, time.time())
        check_followup_accounting(clock, followup)''')
    text = swap(text, 'authority_alias_proof_SHA256=alias_pin, authority_alias_probe_row=qualified,',
                '''authority_alias_proof_SHA256=alias_pin, authority_alias_probe_row=qualified,
                        followup_accounting=list(followup), former_boot=former_boot,''')
    text = swap(text, '            physical_ok(before, request, "pre", row, grant["port"], pci)',
                '            physical_ok(before, request, "pre", row, grant["port"], pci, former_boot)')
    text = swap(text, '            census(clock, base, request, holder, [row])',
                '            census(clock, base, request, holder, [row])\n            check_followup_accounting(clock, followup)')
    text = swap(text, '    matched_holder, pci = handoff(recorded, args.request, base.slurm_accounting.is_terminal, time.time())',
                '''    matched_holder, pci, followup, former_boot = release_chain(
        recorded, args.request, base.slurm_accounting.is_terminal, time.time())
    need(list(followup) == dispatch["followup_accounting"] and former_boot == dispatch["former_boot"],
         "INDEPENDENT_EXACT_FOLLOWUP_CUSTODY_BRANCH")''')
    text = swap(text, '    wanted = [PREFLIGHT_ROW, dispatch["authority_alias_probe_row"], holder, *phases.values()]',
                '''    need(dispatch["authority_alias_probe_row"] == NEUTRAL_ROWS[-1] and
         dispatch["authority_alias_proof_SHA256"] == PROOF_WRAPPER_SHA, "INDEPENDENT_EXACT_6139_PIN")
    actual_alias_result()
    wanted = [PREFLIGHT_ROW, NEUTRAL_ROWS[-1], *(followup or (holder,)), *phases.values()]''')
    content = text.encode()
    compile(content, "keeper.py", "exec")
    files["keeper.py"] = content
    del files["SOURCE_FILES.json"]
    files["SOURCE_FILES.json"] = module.wire({name: module.tag(data) for name, data in files.items()})
    return files, active, module.tag(files["SOURCE_FILES.json"])["SHA256"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    files, compute, digest = render()
    args.out.mkdir(mode=0o700)
    for name, content in files.items():
        target = args.out / name
        target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(content)
    print(json.dumps(dict(keeper_manifest_SHA256=digest, compute_manifest_SHA256=compute,
                          members=len(files)-1, GPU_GO=False, qualification="6139_source_only"),
                     sort_keys=True))


if __name__ == "__main__":
    main()
