def rss_event(row, observed_ns):
    if row is None:
        return None
    fields = ("sample", "PID", "startticks", "classification", "before", "status", "after", "RSS_bytes")
    return {**{key: row[key] for key in fields}, "captured_monotonic_ns": observed_ns}


def observe_first_rss_missing(metrics, observation):
    if observation["first_live_missing"] is not None:
        return
    sample = metrics["samples"]
    row = next((row for row in metrics.get("RSS_diagnostics", ())
                if row["sample"] == sample and row["classification"] == "LIVE_MISSING_RSS"), None)
    if row is not None:
        observation["first_live_missing"] = rss_event(row, time.monotonic_ns())


def rss_rank_bindings(owner, root, observation):
    events = [event for event in (observation["first_live_missing"], observation["rss_guard_rejection"]) if event]
    if not events:
        return
    candidates = {}
    for rank in range(8):
        path = root / f"resumed/train/resume-witness/rank-{rank:02d}/owner.json"
        try:
            raw, stamp = owner.nofollow(path, 8 << 10)
            row = json.loads(raw)
            if (row["rank"] != rank or row["local_rank"] != rank
                or type(row["PID"]) is not int or type(row["startticks"]) is not int):
                continue
            candidates.setdefault((row["PID"], row["startticks"]), []).append((rank, stamp["SHA256"]))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    for event in events:
        matches = candidates.get((event["PID"], event["startticks"]), [])
        event["rank_binding"] = (dict(rank=matches[0][0], owner_SHA256=matches[0][1])
                                 if len(matches) == 1 else None)
    observation["rank_owner_read_after_cleanup_monotonic_ns"] = time.monotonic_ns()


def write_rss_observation(owner, root, observation):
    try:
        rss_rank_bindings(owner, root, observation)
    except Exception as exc:
        observation["rank_lookup_error"] = safe_error("rss_rank_lookup", exc)
    try:
        return dict(SHA256=owner.put(root / "rss-original-classifier.json", observation), error=None)
    except Exception as exc:
        return dict(SHA256=None, error=safe_error("rss_sidecar", exc))
