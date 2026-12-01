"""Render the frozen Poly Haven train/dev cohort for the HunyuanVideo 480p cache contract."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / "local-only"
COLLECTION = PRIVATE / "polyhaven-cc0-hard-surface-collection-v2"
SOURCE = COLLECTION / "run-a8b33f9e115845ce8ce433d53a387f06" / "verified"
TERMINAL = COLLECTION / "logs-a8b33f9e115845ce8ce433d53a387f06" / "terminal-d7e39a1a44b9414ba45606a093285903.json"
TERMINAL_SHA = "a3227bd0ea8ab6fdb94dc726ff756ef6286856f30dfd753744d33c3e04e50a4e"
SPLITS = PRIVATE / "polyhaven-hard-surface-material-split-v1" / "freeze.json"
SPLITS_SHA = "91615eba686d8d922e39c058e8e6a22e990760471ec243a797e81b4b9c93ec38"
LAYOUT = ROOT / "results/bw1000/2026-11-27/specialized-hunyuanvideo-original-native-cache-9-frame-media-and-tensor-layout.json"
LAYOUT_SHA = "d77e2e1feaf37ce495f915a51922f2cebc977f425468b615af75d2787dc74c9b"
WIDTH, HEIGHT, FRAMES, FPS = 848, 480, 9, 8
AZIMUTHS = tuple(range(0, 121, 15))
SAMPLES = 24


def pin(raw):
    return {"bytes": len(raw), "SHA256": hashlib.sha256(raw).hexdigest()}


def read(path, maximum, expected=None):
    with path.open("rb") as stream:
        raw = stream.read(maximum + 1)
    if not 0 < len(raw) <= maximum or any(pin(raw)[k] != v for k, v in (expected or {}).items()):
        raise ValueError(f"Source or frame identity differs: {path.name}")
    return raw


def save(path, data):
    tmp = path.with_suffix(path.suffix + ".partial")
    with tmp.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, sort_keys=True, allow_nan=False, indent=2)
        stream.write("\n")
    tmp.replace(path)


def plan():
    layout = json.loads(read(LAYOUT, 16_384, {"SHA256": LAYOUT_SHA}))
    if layout["original_media_dimensions"] != {"frames": FRAMES, "height": HEIGHT, "width": WIDTH}:
        raise ValueError("Native cache media layout differs")
    src = json.loads(read(TERMINAL, 32_768, {"SHA256": TERMINAL_SHA}))
    split = json.loads(read(SPLITS, 16_384, {"SHA256": SPLITS_SHA}))["splits"]
    if src["status"] != "COMPLETED" or src["license"] != "CC0-1.0":
        raise ValueError("Unaccepted collection")
    all_ids = [asset for assets in split.values() for asset in assets.values()]
    if len(set(all_ids)) != len(all_ids) or len(split["train"]) != 8 or len(split["dev"]) != 2:
        raise ValueError("Family split differs")
    accepted = src["acceptance"]["assets"]
    return [dict(split=part, family=family, asset=asset, source=accepted[asset]["source"],
                 admission_sha=accepted[asset]["manifest_SHA256"], license=src["license"],
                 caption=f"A single {family.replace('_', ' ')} in a neutral studio as the camera orbits around it.")
            for part in ("train", "dev") for family, asset in split[part].items()]


def asset_identity(record):
    asset = record["asset"]
    path = SOURCE / asset
    manifest = json.loads(read(path / "admission.json", 16_384, {"SHA256": record["admission_sha"]}))
    if (manifest["asset"], manifest["license"], manifest["publisher"], manifest["material_count"]) != (
        asset, "CC0-1.0", "Poly Haven", 1
    ):
        raise ValueError("Expected one publisher-admitted material")
    files = {}
    for name, spec in manifest["files"].items():
        if not re.fullmatch(r"(?:textures/)?[A-Za-z0-9_.-]+", name) or name.rsplit("/", 1)[-1] in {".", ".."}:
            raise ValueError("Invalid admitted member name")
        expected = {key: spec[key] for key in ("bytes", "SHA256")}
        raw = read(path / name, 2_000_000, expected)
        files[name] = pin(raw)
        if name == asset + ".gltf":
            gltf = json.loads(raw)
    buffers = [entry["uri"] for entry in gltf["buffers"]]
    images = [entry["uri"] for entry in gltf["images"]]
    if buffers != [asset + ".bin"] or set(files) != set(buffers + images + [asset + ".gltf"]):
        raise ValueError("Dependency closure differs from the exact admission")
    return path / (asset + ".gltf"), files


def render_one(record, out):
    import bpy
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Matrix, Vector

    gltf, files = asset_identity(record)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    if bpy.ops.import_scene.gltf(filepath=str(gltf), import_pack_images=True) != {"FINISHED"}:
        raise ValueError("Blender glTF import failed")
    if asset_identity(record)[1] != files:
        raise ValueError("Publisher bytes changed during import")
    (mesh,) = [item for item in scene.objects if item.type == "MESH"]
    if not mesh.data.polygons or any(len(face.vertices) != 3 for face in mesh.data.polygons):
        raise ValueError("Triangulated static mesh required")
    points = tuple(mesh.matrix_world @ Vector(point) for point in mesh.bound_box)
    lo = Vector(tuple(min(point[i] for point in points) for i in range(3)))
    hi = Vector(tuple(max(point[i] for point in points) for i in range(3)))
    center, extent = (lo + hi) / 2, max(hi - lo)
    if not math.isfinite(extent) or extent <= 0:
        raise ValueError("Empty or invalid mesh extent")
    camera = bpy.data.objects.new("Turntable camera", bpy.data.cameras.new("Turntable lens"))
    scene.collection.objects.link(camera)
    scene.camera = camera
    camera.data.type, camera.data.ortho_scale = "ORTHO", 2.8 * extent
    camera.data.clip_start = extent * 0.01
    camera.data.clip_end = extent * 10
    world = bpy.data.worlds.new("Studio")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs[0].default_value = (0.18, 0.18, 0.18, 1)
    bg.inputs[1].default_value = 0.50
    scene.world = world
    for name, offset, watts in (("Key", (1, -2, 2), 25), ("Fill", (-1.75, 0.4, 0.9), 12)):
        lamp = bpy.data.lights.new(name, "AREA")
        light = bpy.data.objects.new(name, lamp)
        scene.collection.objects.link(light)
        light.location = center + extent * Vector(offset)
        light.rotation_euler = (center - light.location).to_track_quat("-Z", "Y").to_euler()
        lamp.energy, lamp.shape, lamp.size = watts * extent**2, "DISK", 2 * extent
    settings = scene.render
    settings.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples, scene.cycles.seed = SAMPLES, 0
    scene.cycles.use_adaptive_sampling = scene.cycles.use_denoising = False
    settings.threads_mode, settings.threads = "FIXED", 4
    settings.resolution_x, settings.resolution_y = WIDTH, HEIGHT
    settings.resolution_percentage = 100
    settings.fps = FPS
    settings.film_transparent = False
    settings.image_settings.file_format = "PNG"
    settings.image_settings.color_mode = "RGB"
    settings.image_settings.color_depth = "8"
    scene.view_settings.view_transform = "AgX"
    out.mkdir()
    frames = []
    for index, angle in enumerate(AZIMUTHS):
        offset = Matrix.Rotation(math.radians(angle), 3, "Z") @ Vector((2.2, -1.4, 0.95))
        camera.location = center + extent * offset
        camera.rotation_euler = (center - camera.location).to_track_quat("-Z", "Y").to_euler()
        bpy.context.view_layer.update()
        for point in points:
            ndc = world_to_camera_view(scene, camera, point)
            if min(ndc.x, ndc.y) <= 0.03 or max(ndc.x, ndc.y) >= 0.97 or ndc.z <= 0:
                raise ValueError("Reference bounds clipped in fixed orbit camera")
        name = f"frame-{index:02d}.png"
        settings.filepath = str(out / name)
        if bpy.ops.render.render(write_still=True) != {"FINISHED"}:
            raise RuntimeError("Frame render failed")
        frames.append({"name": name, "index": index, "azimuth_degrees": angle,
                       "camera_to_world": [list(row) for row in camera.matrix_world],
                       "pin": pin(read(out / name, 2_000_000))})
    save(out / "clip.json", {**record, "source_members": files, "frames": frames,
                            "width": WIDTH, "height": HEIGHT, "fps": FPS, "samples": SAMPLES,
                            "device": "CPU", "renderer": bpy.app.version_string})


def render(output):
    import bpy

    if not bpy.app.background or tuple(bpy.app.version) != (4, 5, 17):
        raise ValueError("Expected pinned Blender 4.5.17 in background")
    records = plan()
    output.mkdir()
    for part in ("train", "dev"):
        (output / part).mkdir()
    save(output / "intent.json", {"records": records, "source": pin(Path(__file__).read_bytes()),
                                 "layout_sha": LAYOUT_SHA, "split_sha": SPLITS_SHA, "collection_sha": TERMINAL_SHA})
    start = time.monotonic()
    done, failures = [], []
    for row in records:
        try:
            render_one(row, output / row["split"] / row["asset"])
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, IndexError) as error:
            failures.append({"asset": row["asset"], "reason": str(error)})
        else:
            done.append(row["asset"])
        print(json.dumps({"rendered": len(done), "failures": len(failures), "last_asset": row["asset"]}), flush=True)
    save(output / "render-terminal.json", {"completed": done, "failures": failures,
                                          "elapsed_seconds": time.monotonic() - start})
    return bool(failures)


def verify(output):
    from PIL import Image
    import io

    records = plan()
    terminal = json.loads(read(output / "render-terminal.json", 32_768))
    intent = json.loads(read(output / "intent.json", 32_768))
    if intent["records"] != records or intent["source"] != pin(Path(__file__).read_bytes()):
        raise ValueError("Render intent differs")
    clips, all_rgb = [], set()
    for row in records:
        if row["asset"] not in terminal["completed"]:
            continue
        path = output / row["split"] / row["asset"]
        clip_raw = read(path / "clip.json", 32_768)
        clip = json.loads(clip_raw)
        if any(row[k] != clip[k] for k in row) or (clip["width"], clip["height"], clip["fps"]) != (WIDTH, HEIGHT, FPS):
            raise ValueError("Clip identity or shape differs")
        if clip["device"] != "CPU" or clip["samples"] != SAMPLES or len(clip["frames"]) != FRAMES:
            raise ValueError("Clip renderer contract differs")
        rgb, cameras = [], set()
        for index, (angle, frame) in enumerate(zip(AZIMUTHS, clip["frames"])):
            name = f"frame-{index:02d}.png"
            if (frame["name"], frame["index"], frame["azimuth_degrees"]) != (name, index, angle):
                raise ValueError("Unexpected frame order")
            raw = read(path / name, 2_000_000, frame["pin"])
            with Image.open(io.BytesIO(raw), formats=("PNG",)) as image:
                if image.size != (WIDTH, HEIGHT) or image.mode != "RGB" or not any(a != b for a, b in image.getextrema()):
                    raise ValueError("Invalid decoded RGB frame")
                digest = pin(image.tobytes())["SHA256"]
            if digest in all_rgb:
                raise ValueError("Repeated decoded frame in the prepared cohort")
            all_rgb.add(digest)
            rgb.append(digest)
            cameras.add(tuple(component[3] for component in frame["camera_to_world"][:3]))
        if len(cameras) != FRAMES:
            raise ValueError("Repeated camera position")
        clips.append({**row, "clip": pin(clip_raw), "decoded_RGB_SHA256": rgb,
                      "mesh_glTF_SHA256": clip["source_members"][row["asset"] + ".gltf"]["SHA256"],
                      "mesh_bin_SHA256": clip["source_members"][row["asset"] + ".bin"]["SHA256"],
                      "prompt_SHA256": pin(row["caption"].encode())["SHA256"]})
    summary = {"requested_clips": len(records), "clips": clips, "render_failures": terminal["failures"],
               "train": sum(row["split"] == "train" for row in clips), "dev": sum(row["split"] == "dev" for row in clips),
               "blind": 0, "frames": len(all_rgb), "native_cache_rows": 0, "optimizer_updates": 0,
               "media_geometry": [FRAMES, HEIGHT, WIDTH], "fps": FPS, "renderer_seconds": terminal["elapsed_seconds"],
               "full_media_gate": len(clips) == len(records) and not terminal["failures"]}
    save(output / "verified.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "clips"}))
    return not summary["full_media_gate"]


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("render", "verify"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output.parent != PRIVATE:
        raise ValueError("Use one private local output directory")
    return (render if args.mode == "render" else verify)(output)


if __name__ == "__main__":
    sys.exit(main())
