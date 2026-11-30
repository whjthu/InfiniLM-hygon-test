def mount_geometry(original):
    """Convert only the verified original Apptainer argument prefix."""
    result = dict(original)
    argv = list(result["exec_argv"])
    prefix = ["/public/software/apps/apptainer/1.3.4/bin/apptainer", "exec", "--rocm", "--no-home", "--pwd", "/"]
    if argv[:len(prefix)] != prefix or argv.count("--no-home") != 1 or "--no-mount" in argv:
        raise ValueError("EXACT_ORIGINAL_APPTAINER_MOUNT_PREFIX")
    result["exec_argv"] = prefix[:3] + ["--no-mount", "home,cwd", "--pwd", "/"] + argv[len(prefix):]
    return result
