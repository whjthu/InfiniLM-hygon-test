"""Render a scoped Gemma keeper with observation-only RSS failure journaling."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
V3 = HERE.parent / "training-gemma-usgs72-resume21-keeper-v3"
KEEPER_SHA = "40a2c81d7eaee4b0598c1fd228a70cf715e05f2ba7befad33eae4bfa68dee020"
PREPARE_SHA = "1f189b527d331541d36f529a9000c5739566e795dc9c4e16f0d448ed8a0fcc0d"
OLD_PREFIX = "9f6ada8e3b25"


def patch(raw, changes):
    text = raw.decode()
    for before, after in changes:
        if text.count(before) != 1:
            raise ValueError(f"Frozen keeper anchor changed: {before[:80]}")
        text = text.replace(before, after)
    return text.encode()


def keeper_bytes():
    raw = (V3 / "keeper.py").read_bytes()
    if sha256(raw).hexdigest() != KEEPER_SHA:
        raise ValueError("Frozen v3 keeper differs")
    helpers = (HERE / "observer.inc.py").read_text(encoding="utf-8")
    result = patch(raw, (
        ('"247fa3682a11", "66e39b4b1aeb"))', f'"247fa3682a11", "66e39b4b1aeb", "{OLD_PREFIX}"))'),
        ('"EXACT_FRESH_V3_NAMESPACE_PORT_AND_ZERO_GRES_STAGE"', '"EXACT_FRESH_V4_NAMESPACE_PORT_AND_ZERO_GRES_STAGE"'),
        ("BOOTSTRAP = ", helpers + "\n\n\n\nBOOTSTRAP = "),
        ("    owned = base.owned_processes\n    original_detector", """    observation = dict(schema="gemma.resume21.rss_original_classifier.v1", request=REQUEST, step=step,
                       boot_id=live_boot, keeper_manifest_SHA256=args.manifest_sha, scope_SHA256=SCOPE_SHA,
                       first_live_missing=None, rss_guard_rejection=None, last_original_poll=None,
                       rank_owner_read_after_cleanup_monotonic_ns=None)
    held_identity = None
    owned = base.owned_processes
    original_detector"""),
        ('            owner.put(ROOT / "compute-held-child.json", registry[child.pid])',
         '''            held_identity = registry[child.pid].copy()
            owner.put(ROOT / "compute-held-child.json", registry[child.pid])'''),
        ('''            while child.poll() is None:
                clock.left(INSIDE)
                owned.refresh(registry, ROOT / "resumed")
                need(base.rss_monitor.sample_group_rss(registry, metrics), "OWNED_SAMPLED_RSS_LIMIT")''',
         '''            while True:
                polled = child.poll()
                observation["last_original_poll"] = dict(PID=child.pid, returncode=polled,
                                                        monotonic_ns=time.monotonic_ns())
                if polled is not None:
                    break
                clock.left(INSIDE)
                owned.refresh(registry, ROOT / "resumed")
                sample_ok = base.rss_monitor.sample_group_rss(registry, metrics)
                try:
                    observe_first_rss_missing(metrics, observation)
                except (KeyError, TypeError, ValueError) as exc:
                    observation.setdefault("observer_error", safe_error("rss_sample_observer", exc))
                need(sample_ok, "OWNED_SAMPLED_RSS_LIMIT")'''),
        ('''        failure = safe_error("compute", exc)
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            held = base.held_child''',
         '''        failure = safe_error("compute", exc)
        observation["failure_observed_monotonic_ns"] = time.monotonic_ns()
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            observe_first_rss_missing(metrics, observation)
            rejection = metrics.get("RSS_last_failure")
            if (failure and failure["reason_code"] == "OWNED_RSS_SCHEMA_OR_PERSISTENT_MISSING"
                and rejection and rejection["sample"] == metrics["samples"]):
                observation["rss_guard_rejection"] = rss_event(rejection, time.monotonic_ns())
            if failure and failure["reason_code"] in ("OWNED_RSS_SCHEMA_OR_PERSISTENT_MISSING",
                                                       "OWNED_SAMPLED_RSS_LIMIT"):
                observation["rejecting_sample"] = dict(sample=metrics["samples"],
                    snapshot=metrics.get("last_sample"), captured_monotonic_ns=time.monotonic_ns())
            observation["failure"] = failure
            observation["held_child_before_cleanup"] = dict(
                identity=held_identity, cached_returncode=child.returncode if child is not None else None,
                observed_monotonic_ns=time.monotonic_ns())
        except Exception as exc:
            observation["observer_error"] = safe_error("rss_pre_cleanup_observer", exc)
        observation["cleanup_started_monotonic_ns"] = time.monotonic_ns()
        try:
            held = base.held_child'''),
        ('''        outcome = dict(request=REQUEST, step=step, boot_id=live_boot, owners=registry, resources=metrics,''',
         '''        journal = write_rss_observation(owner, ROOT, observation)
        outcome = dict(request=REQUEST, step=step, boot_id=live_boot, owners=registry, resources=metrics,
                       rss_original_classifier=observation, rss_original_classifier_sidecar=journal,'''),
    ))
    compile(result, "keeper.py", "exec")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare = (V3 / "prepare.py").read_bytes()
    if sha256(prepare).hexdigest() != PREPARE_SHA:
        raise ValueError("Frozen v3 prepare differs")
    files = {"keeper.py": keeper_bytes(), "test_local.py": (HERE / "test_local.py").read_bytes(),
             "HANDOFF.md": (HERE / "HANDOFF.md").read_bytes(),
             "prepare.py": patch(prepare, (
                 ('"247fa3682a11", "66e39b4b1aeb"))', f'"247fa3682a11", "66e39b4b1aeb", "{OLD_PREFIX}"))'),
             ))}
    manifest = (json.dumps({name: {"bytes": len(body), "SHA256": sha256(body).hexdigest()}
                            for name, body in files.items()}, sort_keys=True, indent=2) + "\n").encode()
    args.output.mkdir(mode=0o700)
    for name, body in {**files, "SOURCE_FILES.json": manifest}.items():
        with (args.output / name).open("xb") as stream:
            stream.write(body)
    print(sha256(manifest).hexdigest())


if __name__ == "__main__":
    main()
