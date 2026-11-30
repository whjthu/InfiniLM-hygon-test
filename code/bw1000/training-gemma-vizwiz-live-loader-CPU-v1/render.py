"""Derive a no-model .6141 native-loader diagnostic and an optional failure witness."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import ModuleType


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PARENT = HERE.parent
BASE = PARENT / "training-gemma-vizwiz-native-arrow-800-CPU-v4/render.py"
BASE_SHA = "fac3558eaa31e8ce9ad96100b4d5d37185b4e4e256d2753e5fff6a33fbe0f96a"
BASE_MANIFEST = "547d528573d449ba78688fe9eb4630eeb7b144b8f26d6e13c3ddc11b8de6e5de"
ORIGINAL = PARENT / "training-gemma-vizwiz-three-updates-native-v2/runtime_observer.py"
ORIGINAL_SHA = "1c1751d9fa8b2c1e39b435e4d3bf40fb2e54e6c2d58ccd85acfb35a4a8104749"
ARCHIVE = REPO / "results/bw1000/2026-11-30/training-vizwiz-6141-native-rank-contract-failure-and-clean-post.json"
ARCHIVE_SHA = "999a950c17abd32e7baf8eec8c51f7123aed15968c57c714e5f33d2a50aa5f18"
SCHEMA = "gemma-vizwiz-live-loader-CPU-source-v1"


def tag(raw):
    return dict(bytes=len(raw), SHA256=sha256(raw).hexdigest())


def exact(path, pin):
    raw = path.read_bytes()
    if tag(raw)["SHA256"] != pin:
        raise ValueError("EXACT_ORIGINAL_DIAGNOSTIC_SOURCE")
    return raw


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError("EXACT_ORIGINAL_DIAGNOSTIC_ANCHOR")
    return text.replace(old, new, 1)


def summary_failure():
    record = json.loads(exact(ARCHIVE, ARCHIVE_SHA))
    if (record["primary_error"] != "EXACT_LIVE_VIZWIZ_SWIFT_8X1_GA4_NOMINAL25" or
        record["primary_error_rank_count"] != 8 or record["native_forward_occurrences"] != 0
        or record["actual_optimizer_updates"] != 0 or record["cleanup"]["independent_post_clear"] is not True):
        raise ValueError("EXACT_6141_GPU_GUARD_TERMINAL")
    return record


def cpu():
    record = summary_failure()
    module = ModuleType("exact_original_arrow_v4_renderer")
    module.__file__ = str(BASE)
    exec(compile(exact(BASE, BASE_SHA), str(BASE), "exec"), module.__dict__)
    files = module.members()
    original_manifest = files.pop("SOURCE_FILES.json")
    if tag(original_manifest)["SHA256"] == "7eb2a39652c9f4e61ee1a4fa474d52d1db924c5e640e280f3e667757ac864ba8":
        # The published source removed one empty line present in the executed .6072 render.
        route = files["native_route.py"].decode()
        anchor = '"EXACT_6070_PARSED_TRAINING_ARGS_MRO_OBJECT_IDENTITY")\n\nROUTING_METHOD_SHA='
        files["native_route.py"] = replace(route, anchor, anchor.replace("\n\n", "\n\n\n")).encode()
        document = json.loads(original_manifest)
        document["files"]["native_route.py"] = tag(files["native_route.py"])
        original_manifest = (json.dumps(document, sort_keys=True, indent=2) + "\n").encode()
    if tag(original_manifest)["SHA256"] != BASE_MANIFEST:
        raise ValueError("EXACT_6072_QUALIFIED_CPU_RENDER")
    raw = files["probe.py"].decode()
    raw = replace(raw, "import lineage\n", "import diagnostic\nimport lineage\n")
    start, stop = raw.index("def draw("), raw.index("def worker(")
    raw = raw[:start] + """def draw(torch, output, rank, scratch):
    return diagnostic.diagnose(sys.modules[__name__], torch, output, rank, scratch)


""" + raw[stop:]
    start, stop = raw.index("def assemble("), raw.index("def source_manifest(")
    raw = raw[:start] + raw[stop:]
    raw = replace(raw, '"MODEL_PROCESSOR_FILES.json"}','"MODEL_PROCESSOR_FILES.json", "diagnostic.py", "scalar.py"}')
    raw = replace(raw, "gemma-vizwiz-native-arrow-800-CPU-source-v4", SCHEMA)
    raw = replace(raw, 'and args.request in args.output.name and args.output.is_relative_to(PROJECT / "results")',
                  'and args.request != ' + repr(record["original_request"]) + ' and args.parent == "1103606"\n'
                  '         and args.node == "f13r1n12" and args.request in args.output.name\n'
                  '         and args.output.is_relative_to(PROJECT / "results")')
    start = raw.index("        expected, hashes = view_rows(", raw.index("def main():"))
    stop = raw.index("    except (ValueError", start)
    raw = raw[:start] + '''        view_rows(readonly(VIEW, VIEW_BYTES, VIEW_SHA))
        native = runtime.run(args.output, 210, target=worker)
        summary["native"] = {k: v for k, v in native.items() if k != "rank_logical_indices"}
        reports, errors = [], []
        for rank in range(WORLD):
            path = args.output / f"rank-{rank}-loader-geometry.json"
            if path.is_file():
                with path.open("rb") as stream:
                    value = stream.read(8193)
                need(len(value) <= 8192, "EXACT_BOUNDED_RANK_LOADER_PROJECTION")
                data = lineage.strict_json(value)
                need(data["rank"] == rank, "EXACT_RANK_OWNS_RECORDED_LOADER")
                reports.append(data)
            else:
                errors.append(rank)
        summary.update(reports=reports, missing_geometry_ranks=errors, cpu_trainer_constructor_called=False,
                       actual_loader_iterated=False, actual_collator_calls=0, actual_forward_occurrences=0,
                       observed_live_GPU_trainer_instance=False)
        need(native["native_logical_permutation_verified"] and native["normal_ranks"] == native["reaped_ranks"] == WORLD
             and len(reports) == WORLD, "EXACT_EIGHT_RANK_NATIVE_DIAGNOSTIC_COMPLETION")
        maps = [lineage.strict_json((args.output / f"rank-{rank}-map-SHA.json").read_bytes()) for rank in range(WORLD)]
        need(all(mapping == maps[0] for mapping in maps), "EXACT_EIGHT_RANK_ARROW_ORDER_CONSENSUS")
        summary.update(passed=True, observed_original_gate_all_ranks=all(
            row["scalar"]["would_accept_original_gate"] for row in reports), Arrow_order_SHA256=maps[0]["order_SHA256"],
            full_sampler_permutation=800)
''' + raw[stop:]
    files.update({"probe.py": raw.encode(), "diagnostic.py": (HERE / "diagnostic.py").read_bytes(),
                  "scalar.py": (HERE / "scalar.py").read_bytes()})
    for name, data in files.items():
        if name.endswith(".py"):
            compile(data, name, "exec")
    manifest = dict(schema=SCHEMA, files={name: tag(raw) for name, raw in files.items()},
                    derived_from_manifest_SHA256=BASE_MANIFEST, previous_GPU_failed_step="1103606.6141",
                    previous_GPU_failed_archive_SHA256=ARCHIVE_SHA, training_ready=False)
    files["SOURCE_FILES.json"] = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode()
    return files


def prospective_overlay():
    summary_failure()
    raw = exact(ORIGINAL, ORIGINAL_SHA).decode()
    scalar = (HERE / "scalar.py").read_text(encoding="utf-8")
    raw = replace(raw, "class Observer:", scalar + "\n\nclass Observer:")
    start, stop = raw.index('        need("_prepare_inputs"'), raw.index("        source(DataLoader, LOADER)")
    guard = raw[start:stop]
    raw = raw[:start] + "        try:\n" + "".join("    " + line for line in guard.splitlines(keepends=True)) + '''
        except ValueError as original:
            if str(original) == "EXACT_LIVE_VIZWIZ_SWIFT_8X1_GA4_NOMINAL25":
                try:
                    witness = projection(self.trainer, loader, args, DataLoaderShard)
                    witness.update(reason=str(original), rank=callback.rank, global_step=0, observed_forwards=0)
                    callback.write("loader-gate-failure.json", witness)
                except Exception:
                    # Diagnostic failure must not replace the original native rejection.
                    pass
            raise
''' + raw[stop:]
    compile(raw, "vizwiz3_runtime_observer.py", "exec")
    return raw.encode()


def write(output, files):
    output.mkdir(mode=0o700)
    for name, raw in files.items():
        with (output / name).open("xb") as stream:
            stream.write(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-out", type=Path, required=True)
    parser.add_argument("--observer-out", type=Path, required=True)
    args = parser.parse_args()
    rendered, observer = cpu(), prospective_overlay()
    write(args.cpu_out, rendered)
    write(args.observer_out, {"vizwiz3_runtime_observer.py": observer})
    print(json.dumps(dict(CPU_manifest=tag(rendered["SOURCE_FILES.json"]), CPU_members=len(rendered)-1,
                          prospective_observer=tag(observer), GPU_GO=False), sort_keys=True))


if __name__ == "__main__":
    main()
