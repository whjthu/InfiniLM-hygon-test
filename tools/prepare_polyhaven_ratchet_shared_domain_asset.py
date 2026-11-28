"""Prepare three pinned static ratchet views and shared geometry for domain training."""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
from runpy import run_path

import numpy as np
from PIL import Image


REPO = Path(__file__).resolve().parents[1]
ASSET = "ratchet_wrench"
PRIVATE = REPO / "local-only/specialized-polyhaven-tools-20261129-first"
ADMISSION = "7cf10ca7a03d90d162a6696c4a9a29bdf855c20c8f13c3b1b44624968a45d48c"
SUPPORT = "658a9127286ff023fba570e41bca9f75966b0500f6495c2ac433392d41101536"
CAPTION = "A single worn metal ratchet wrench on a plain light gray background."
SIZE = 256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output.resolve()
    path = REPO / "tools/sf3d-polyhaven-metal-tool-chest-fixed-view-v1/view.py"
    if sha256(path.read_bytes()).hexdigest() != SUPPORT:
        raise ValueError("Frozen shared asset helper differs")
    common = run_path(str(path))
    need, read, pin, module = (common[key] for key in ("need", "read", "pin", "module"))
    need(output.is_relative_to(PRIVATE) and output != PRIVATE and not output.exists(), "New private output required")
    refs = module("tools/render_sf3d_boombox_material_views.py", common["FIXED"])
    pbr = module("code/bw1000/training-sf3d-public-pbr-atlas2-v1/pbr.py", common["PBR"])
    geo = module("code/bw1000/training-trellis-public-mesh-quality-input-v1/mesh_quality.py", common["MESH"])

    source = PRIVATE / ASSET
    adm = json.loads(read(source / "admission.json", 16384, ADMISSION))
    gltf_name, binary_name = f"{ASSET}.gltf", f"{ASSET}.bin"
    textures = [f"textures/{ASSET}_{kind}_1k.jpg" for kind in ("diff", "arm", "nor_gl")]
    need(adm["asset"] == ASSET and adm["license"] == "CC0-1.0"
         and set(adm["files"]) == {gltf_name, binary_name, *textures}, "Publisher closure differs")
    raw = {n: read(source / n, m["bytes"], m["SHA256"]) for n, m in adm["files"].items()}
    scene, blob = json.loads(raw[gltf_name]), raw[binary_name]
    need(scene["asset"]["version"] == "2.0" and scene["buffers"] == [{"uri": binary_name, "byteLength": len(blob)}]
         and scene["nodes"] == [{"mesh": 0, "name": ASSET}] and scene["scenes"][scene["scene"]]["nodes"] == [0]
         and not any(scene.get(k) for k in ("skins", "animations", "extensionsRequired")), "Expected static scene")
    mesh, = scene["meshes"]
    primitive, = mesh["primitives"]
    material, = scene["materials"]
    need(primitive["material"] == 0 and primitive.get("mode", 4) == 4 and not primitive.get("extensions")
         and material.get("alphaMode", "OPAQUE") == "OPAQUE" and material["doubleSided"] is True,
         "Expected one opaque triangle primitive")
    accessor = geo["accessor"]
    xyz = accessor(scene, blob, primitive["attributes"]["POSITION"])
    uv = accessor(scene, blob, primitive["attributes"]["TEXCOORD_0"])
    indices = accessor(scene, blob, primitive["indices"]).reshape(-1, 3)
    need(xyz.shape == (5220, 3) and uv.shape == (5220, 2) and indices.shape == (8796, 3)
         and indices.dtype.kind == "u" and indices.max() < len(xyz) and np.isfinite(xyz).all()
         and np.isfinite(uv).all(), "Complete source mesh and UVs required")
    surface = material["pbrMetallicRoughness"]
    names = []
    for key in ("baseColorTexture", "metallicRoughnessTexture"):
        binding = surface[key]
        need(binding.get("texCoord", 0) == 0 and not binding.get("extensions"), "Texture binding differs")
        names.append(scene["images"][scene["textures"][binding["index"]]["source"]]["uri"])
    need(names == textures[:2], "Base color and packed ORM bindings differ")
    base, orm = (common["decode"](raw[name]) for name in names)
    vertices = xyz.astype(np.float64)
    center = (vertices.min(0) + vertices.max(0)) / 2
    extent = np.ptp(vertices, axis=0).max()
    need(extent > 0, "Degenerate mesh")
    face = indices.astype(np.int64)

    output.mkdir(mode=0o700)
    with (output / "geometry.private.npz").open("xb") as stream:
        np.savez_compressed(stream, position=xyz, uv=uv, triangles=indices)
    with (output / "geometry.private.npz").open("rb") as stream, np.load(stream, allow_pickle=False) as values:
        need(np.array_equal(values["position"], xyz) and np.array_equal(values["triangles"], indices)
             and np.array_equal(values["uv"], uv), "Source geometry readback differs")
    views = []
    for i, camera in enumerate(refs["CAMERAS"]):
        screen = refs["project"]((vertices-center)/extent, np.array(camera), SIZE, refs["SPAN"])
        mask, coordinates = refs["visible_uv"](screen, face, uv, SIZE)
        need(0 < int(mask.sum()) < SIZE ** 2 and not np.any(mask[[0, -1], :])
             and not np.any(mask[:, [0, -1]]), "Expected unclipped foreground")
        selected = coordinates[mask]
        albedo = refs["sample_texture"](base, selected)
        rgba = np.zeros((SIZE, SIZE, 4), dtype=np.uint8)
        rgba[mask, :3] = albedo
        rgba[mask, 3] = 255
        rgb = np.full((SIZE, SIZE, 3), 232, dtype=np.uint8)
        rgb[mask] = albedo
        targets = pbr["decode_pixels"](rgba[mask], refs["sample_texture"](orm, selected), material)
        members = {}
        for label, pixels in (("rgb", rgb), ("rgba", rgba)):
            name = f"view-{i:02d}-{label}.png"
            with (output / name).open("xb") as stream:
                Image.fromarray(pixels).save(stream, format="PNG")
            data = (output / name).read_bytes()
            with Image.open(io.BytesIO(data), formats=("PNG",)) as image:
                need(np.array_equal(np.asarray(image), pixels), "Image readback differs")
            members[name] = pin(data)
        name = f"view-{i:02d}-surface.private.npz"
        with (output / name).open("xb") as stream:
            np.savez_compressed(stream, mask=mask, visible_uv=selected, **targets)
        data = (output / name).read_bytes()
        with np.load(io.BytesIO(data), allow_pickle=False) as values:
            need(np.array_equal(values["mask"], mask) and np.array_equal(values["visible_uv"], selected)
                 and all(np.isfinite(a).all() and np.array_equal(values[k], a) for k, a in targets.items()),
                 "Visible material readback differs")
        members[name] = pin(data)
        views.append(dict(camera_direction=camera, foreground_pixels=int(mask.sum()), files=members))
    report = dict(asset=ASSET, publisher_admission_SHA256=ADMISSION, source_family="wrenches", split_candidate="train",
                  geometry=pin((output / "geometry.private.npz").read_bytes()), vertices=len(xyz), triangles=len(indices),
                  view_method="fixed unlit texture reprojection", caption=CAPTION, views=views,
                  production_training_rows=0, optimizer_updates=0)
    with (output / "receipt.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
