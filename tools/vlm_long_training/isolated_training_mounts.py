"""Construct named-input mounts for training that must not see independent evaluation."""

from pathlib import Path


def training_view(project, runtime):
    scope = runtime["isolated_training_view"]
    if not isinstance(scope, dict) or set(scope) != {"media", "evaluation"}:
        raise ValueError("An isolated training view requires two named directories")
    project = project.resolve(strict=True)
    roots = {}
    for name in ("media", "evaluation"):
        path = Path(scope[name])
        if not path.is_absolute():
            raise ValueError("An isolated training view requires absolute roots")
        resolved = path.resolve(strict=True)
        if not resolved.is_dir() or not resolved.is_relative_to(project) or resolved == project:
            raise ValueError("The isolated roots must be proper directories inside the shared project")
        roots[name] = resolved
    if overlaps(roots["media"], roots["evaluation"]):
        raise ValueError("Training media and evaluation assets must use separate mount roots")
    return roots["media"], roots["evaluation"]


def overlaps(left, right):
    return left.is_relative_to(right) or right.is_relative_to(left)


def bindings(project, run, runtime, code, extra=()):
    media, evaluation = training_view(project, runtime)
    run = run.resolve(strict=True)
    inputs = (run / "data").resolve(strict=True)
    volumes = {}

    def add(source, target, mode):
        source = Path(source).resolve(strict=True)
        target = Path(target)
        if not target.is_absolute() or ".." in target.parts or overlaps(source, evaluation) or overlaps(target, evaluation):
            raise ValueError("A requested training mount would expose evaluation assets")
        current = (source, mode)
        if target in volumes and volumes[target] != current:
            raise ValueError("A duplicate target has a different training mount")
        volumes[target] = current

    add(run, run, "rw")
    add(inputs, run / "data", "ro")
    for source in (media, code, runtime["model"], runtime["swift_entry"], *extra):
        add(source, source, "ro")
    for source, target in runtime["bind_ro"].items():
        add(source, target, "ro")
    return [f"{source}:{target}:{mode}" for target, (source, mode) in volumes.items()], evaluation
