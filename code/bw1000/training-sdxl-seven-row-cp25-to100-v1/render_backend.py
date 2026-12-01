def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def once(source, marker, replacement):
    need(source.count(marker) == 1, "EXACT_SOURCE_ANCHOR: " + marker[:100])
    return source.replace(marker, replacement, 1)


def backend_patch(raw):
    source = raw.decode()
    source = once(source, "    environment = dict(os.environ)\n", '''
    if (resume_step, max_steps, expected) != (25, 100, 75):
        raise ValueError("EXCLUSIVE_CP25_TO100_NATIVE_BACKEND")
    command.insert(1, config["continuation100_bootstrap"])
    environment = dict(os.environ, SDXL_CONTINUATION100_REQUEST=config["continuation100_request"])
''')
    compile(source, "sdxl-horizon100-executed-backend", "exec")
    return source.encode()
