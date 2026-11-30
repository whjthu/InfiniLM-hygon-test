def independent_terminal(args):
    stage,work=paths()
    source_sha=args.source_sha
    manifest(stage,source_sha)
    a_path=work/'admission.json'
    a_raw=exact(a_path,16384)
    established=json.loads(a_raw)
    expected=scope_fields(source_sha)
    identity(established,expected)
    need(established['source_SHA256']==source_sha,'EXACT_ADMITTED_SOURCE_MANIFEST')
    observed=json.loads(exact(stage/'post.json',16384,args.post_sha))
    worker_path=work/PAIR_ARM/'worker-result.json'
    raw=exact(worker_path,65536) if worker_path.exists() or worker_path.is_symlink() else None
    worker=json.loads(raw) if raw is not None else None
    actual=query(['sacct','-nP','-j',established['parent'],'-o',
        'JobIDRaw,JobName%100,State,ExitCode,ElapsedRaw,NodeList,AllocTRES,Start,End'])
    rows=[row.split('|') for row in actual if row]
    verdict=terminal(established,observed,rows,expected,LABEL,worker,live_fields,TERMINAL)
    verdict.update(admission_SHA256=pin(a_raw)['SHA256'],post_SHA256=args.post_sha,
                   worker_result_SHA256=None if raw is None else pin(raw)['SHA256'])
    write(work/'independent-terminal.json',verdict)
    return verdict
