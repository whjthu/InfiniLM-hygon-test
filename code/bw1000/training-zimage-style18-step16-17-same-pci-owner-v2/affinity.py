"""Require the first arm's independently observed PCI before the second can train."""
import json
import re

from terminal_guard import identity, need, terminal, utc


HEX = re.compile("[a-f0-9]{64}")
PCI = re.compile(r"[0-9a-f]{4,8}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]")
HEADERS = ("request","pair_id","pair_arm","peer_request","source_manifest_SHA256")
COLUMNS = "JobIDRaw,JobName%100,State,ExitCode,ElapsedRaw,NodeList,AllocTRES,Start,End"
CERT_FIELDS = {"first_request","first_source_manifest_SHA256","first_independent_terminal_SHA256",
               "first_gpu_step","first_post_step","physical_PCI","boot_id_SHA256","PCIs"}


def peer_certificate(stage_root, root_start, now, live_query, exact, live_fields, states):
    need(root_start["pair_arm"] == "resume10", "EXACT_SECOND_ARM_REQUIRES_FIRST_TERMINAL")
    first = root_start["peer_request"]
    source = root_start["first_source_manifest_SHA256"]
    signature = root_start["first_independent_terminal_SHA256"]
    need(HEX.fullmatch(source) and HEX.fullmatch(signature) and source != root_start["source_manifest_SHA256"],
         "EXACT_FIRST_ARM_SEPARATE_SOURCE_AND_TERMINAL_PINS")
    label = "t07-style18-step16-17-continuous-" + first[:12]
    stage = stage_root / label
    work = stage / "work-once"
    peer = dict(request=first, pair_id=root_start["pair_id"], pair_arm="continuous",
                peer_request=root_start["request"], source_manifest_SHA256=source)
    manifest = json.loads(exact(stage/"SOURCE_FILES.json",16384,source))
    need(all(manifest[key] == peer[key] for key in HEADERS[:-1]) and manifest["label"] == label
         and manifest["same_pci_protection"] == "v2" and manifest["planned_optimizer_updates"] == 25,
         "EXACT_RENDERED_FIRST_ARM_SCOPE")
    receipt = json.loads(exact(work/"independent-terminal.json",16384,signature))
    identity(receipt,peer)
    need(receipt["passed"] is receipt["post_clean"] is True and receipt["worker_result_SHA256"] is not None,
         "EXACT_FIRST_ARM_COMPLETE_INDEPENDENT_TERMINAL")
    admission = json.loads(exact(work/"admission.json",16384,receipt["admission_SHA256"]))
    post = json.loads(exact(stage/"post.json",16384,receipt["post_SHA256"]))
    worker = json.loads(exact(work/"continuous/worker-result.json",65536,receipt["worker_result_SHA256"]))
    need(root_start["parent"] == admission["parent"] and root_start["node"] == admission["node"],
         "EXACT_FIRST_AND_SECOND_NODE_AND_PARENT")
    rows = [line.split("|") for line in live_query("sacct","-nP","-j",admission["parent"],"-o",COLUMNS) if line]
    rebuilt = terminal(admission,post,rows,peer,label,worker,live_fields,states)
    need(rebuilt["passed"] is True and all(receipt[key] == val for key,val in rebuilt.items())
         and rebuilt["planned_updates"] == rebuilt["completed_updates"] == 25
         and utc(rebuilt["actual_post_step"][8]) <= now + 1
         and PCI.fullmatch(rebuilt["physical_PCI"]) is not None, "EXACT_CURRENT_FIRST_ARM_AND_ACTUAL_PCI")
    return dict(first_request=first,first_source_manifest_SHA256=source,first_independent_terminal_SHA256=signature,
                first_gpu_step=rebuilt["actual_GPU_step"][0],first_post_step=rebuilt["actual_post_step"][0],
                physical_PCI=rebuilt["physical_PCI"],boot_id_SHA256=rebuilt["boot_id_SHA256"],PCIs=rebuilt["PCIs"])


def validate(grant, boot, inventory):
    certificate = grant["first_arm_PCI_certificate"]
    if grant["pair_arm"] == "continuous":
        need(certificate is None,"NO_PREVIOUS_ARM_FOR_FRESH_CONTINUOUS_START")
        return None
    need(grant["pair_arm"] == "resume10" and type(certificate) is dict and set(certificate) == CERT_FIELDS
         and certificate["first_request"] == grant["peer_request"]
         and certificate["first_source_manifest_SHA256"] != grant["source_manifest_SHA256"]
         and HEX.fullmatch(certificate["first_source_manifest_SHA256"]) is not None
         and HEX.fullmatch(certificate["first_independent_terminal_SHA256"]) is not None
         and HEX.fullmatch(certificate["boot_id_SHA256"]) is not None
         and certificate["first_gpu_step"] != certificate["first_post_step"]
         and all(re.fullmatch(grant["parent"]+r"\.\d+",certificate[key]) is not None
                 for key in ("first_gpu_step","first_post_step"))
         and certificate["boot_id_SHA256"] == boot and certificate["PCIs"] == inventory
         and len(set(inventory)) == len(inventory) == 8
         and PCI.fullmatch(certificate["physical_PCI"]) is not None and certificate["physical_PCI"] in inventory,
         "EXACT_FIRST_ARM_BOOT_PCI_AND_CURRENT_TARGET_INVENTORY")
    return certificate


def observe(grant, boot, inventory, probe):
    cert = validate(grant,boot,inventory)
    need(cert is not None and grant["actual_step"] not in (cert["first_gpu_step"],cert["first_post_step"]),
         "EXACT_NEW_SECOND_NUMBERED_STEP")
    result = dict({key:grant[key] for key in HEADERS},actual_step=grant["actual_step"],boot_id_SHA256=boot,
                  expected_PCI=cert["physical_PCI"],actual_PCI=None,
                  first_independent_terminal_SHA256=cert["first_independent_terminal_SHA256"],
                  pretraining=True,status="provider_unverified")
    try:
        pci = probe()
    except (OSError, ValueError, RuntimeError) as exc:
        return dict(result,provider_error_type=type(exc).__name__)
    need(PCI.fullmatch(pci) is not None and pci in inventory,"EXACT_ACTUAL_GUEST_HIP_PCI")
    return dict(result,actual_PCI=pci,status="matched" if pci == cert["physical_PCI"] else "wrong_pci")
