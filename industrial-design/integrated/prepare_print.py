"""Compare six real FDM slices per native part, and export a rigidly reoriented set in millimetres."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
PARTS = ("base", "middle_link", "top_link", "sole", "hip_lid", "knee_lid",
         "hip_blue_cap", "knee_blue_cap", "tip_tread")
FLEX = {"sole", "tip_tread"}
# Each key identifies the *outward normal of the native face* placed against the bed.
ROTATIONS = {
    "-Z": [[1,0,0],[0,1,0],[0,0,1]], "+Z": [[1,0,0],[0,-1,0],[0,0,-1]],
    "+X": [[0,0,1],[0,1,0],[-1,0,0]], "-X": [[0,0,-1],[0,1,0],[1,0,0]],
    "+Y": [[1,0,0],[0,0,1],[0,-1,0]], "-Y": [[1,0,0],[0,0,-1],[0,1,0]],
}


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


slicing = module(HERE.parent / "print/verify_slicing.py", "sg90_print_analysis")
transform = module(HERE.parent / "print/build.py", "sg90_stl_transform").printable_stl


def bed_contact(mesh):
    # An oriented segment integral gives the signed area of the cut, including interior loops.
    lines, faces = trimesh.intersections.mesh_plane(mesh, (0,0,1), (0,0,.1), return_faces=True)
    if len(lines) == 0:
        return 0.
    p, q = lines[:,0,:2], lines[:,1,:2]
    n = mesh.face_normals[faces, :2]
    side = np.sign(-n[:,1]*(q[:,0]-p[:,0]) + n[:,0]*(q[:,1]-p[:,1]))
    return round(float(abs(np.sum(side * (p[:,0]*q[:,1]-p[:,1]*q[:,0]))) / 2), 2)


def inspect_direction(slicer, scratch, source, face, profile):
    folder = scratch / (source.stem + "_" + face.replace("+", "plus").replace("-", "minus"))
    folder.mkdir()
    path = folder / source.name
    frame = transform(source, path, ROTATIONS[face])
    mesh = trimesh.load_mesh(path, process=False)
    base_area = bed_contact(mesh)
    bounds_area = np.prod(mesh.extents[:2])
    # Distinguish non-bridging curved overhangs from single-layer bridges identified by the slicer.
    overhang = (mesh.face_normals[:,2] < -.7071) & (mesh.triangles_center[:,2] > .35)
    unsupported_area = float(np.sum(-mesh.face_normals[overhang,2] * mesh.area_faces[overhang]))
    plain = slicing.slice_part(slicer, path, folder, False, profile)
    low_adhesion = any("low bed adhesion" in s.lower() for s in plain["slicer_warnings"])
    weak = base_area < max(9., min(80., .075 * bounds_area))
    chosen_profile = profile.copy()
    if low_adhesion or weak:
        chosen_profile["brim-width"] = "3"
    if plain["slicer_warnings"] or weak:
        support = any("low bed adhesion" not in s.lower() or any(term in s.lower() for term in
                      ("loose extrusion", "floating", "overhang", "collaps", "cantilever"))
                      for s in plain["slicer_warnings"])
        final = slicing.slice_part(slicer, path, folder, support, chosen_profile)
    else:
        support, final = False, plain
    return {"native_face_down": face, "support_enabled": support, "brim_mm": float(chosen_profile["brim-width"]),
            "bed_section_at_0.1mm_mm2": base_area, "bed_contact_fraction": round(base_area / max(1.,bounds_area),3),
            "downward_overhang_projection_mm2": round(unsupported_area,2),
            "mesh_transform": frame, "without_support": plain, "selected_settings_slice": final,
            "_file": path}


def process(slicer, source, destination, scratch):
    material = "TPU 95A" if source.stem in FLEX else "PETG"
    profile = {**slicing.PROFILE, "threads":"2"}
    if source.stem in FLEX:
        profile.update({"filament-density":"1.21","temperature":"225","first-layer-temperature":"225",
                        "bed-temperature":"50","first-layer-bed-temperature":"50","perimeter-speed":"20",
                        "external-perimeter-speed":"16","infill-speed":"22"})
    source_hash = sha256(source.read_bytes()).hexdigest()
    native = trimesh.load_mesh(source, process=False)
    source_extent = native.extents
    with ThreadPoolExecutor(max_workers=3) as workers:
        choices = list(workers.map(lambda face: inspect_direction(slicer, scratch, source, face, profile),
                                   ROTATIONS))
    def score(row):
        sl = row["selected_settings_slice"]
        return (bool(sl["slicer_warnings"]), bool(row["support_enabled"]),
                row["bed_section_at_0.1mm_mm2"] < 9.,
                row["mesh_transform"]["size_mm"][2] > 4*np.sqrt(max(1.,row["bed_section_at_0.1mm_mm2"])),
                sl["support_xy_extrusions"],
                row["downward_overhang_projection_mm2"] / max(1., row["bed_section_at_0.1mm_mm2"]),
                sl["layers"], -row["bed_section_at_0.1mm_mm2"])
    best = min(choices, key=score)
    path = destination / source.name
    shutil.copyfile(best["_file"], path)
    face = best["native_face_down"]
    expected = (np.abs(np.asarray(ROTATIONS[face])) @ source_extent).tolist()
    mesh = slicing.mesh_properties(path, expected)
    native_volume = float(native.volume)
    sl = best["selected_settings_slice"]
    checks = {
        "source_unchanged_through_slice": source_hash == sha256(source.read_bytes()).hexdigest(),
        "closed_single_shell": mesh["watertight"] and mesh["consistent_winding"] and mesh["components"] == 1,
        "valid_edges_and_triangles": mesh["nonmanifold_or_boundary_edges"] == mesh["degenerate_triangles"] == 0,
        "rigid_transform_keeps_mm_scale": (mesh["matches_design_within_0.15_mm"]
                                            and abs(mesh["solid_volume_mm3"]-native_volume) < max(.025, native_volume*1e-4)
                                            and abs(mesh["lowest_z_mm"]) < .005 and native_volume > 0),
        # Auto supports may insert intermediate Z planes containing only support.
        "part_extrudes_every_model_layer": (best["without_support"]["layers"] >= 2
            and best["without_support"]["layers"] == best["without_support"]["layers_with_part_extrusion"]
            and sl["layers_with_part_extrusion"] == best["without_support"]["layers_with_part_extrusion"]),
        "positive_part_toolpaths": sl["part_xy_extrusions"] > 0 and sl["filament_cm3_including_support"] > 0,
        "selected_slice_warning_free": not sl["slicer_warnings"],
    }
    for row in choices:
        del row["_file"]
    return {"pass": all(checks.values()), "file": "stl/"+path.name, "source": "stl-native/"+source.name,
            "source_sha256": source_hash, "material": material,
            "native_volume_mm3": round(native_volume,3), "native_extents_mm": source_extent.round(3).tolist(),
            "profile": profile, "mesh": mesh, "checks": checks, "preferred_orientation": face,
            "selected": best, "other_directions": [v for v in choices if v is not best]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--slicer", default=os.environ.get("PRUSASLICER", "prusa-slicer"))
    p.add_argument("--native", type=Path, default=HERE/"stl-native")
    p.add_argument("--out", type=Path, default=HERE/"stl")
    p.add_argument("--report", type=Path, default=HERE/"slicing-verification.json")
    p.add_argument("--parts", nargs="+", default=PARTS)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    version = subprocess.check_output([args.slicer, "--help"], text=True).splitlines()[0]
    manifest_file = args.native / "manifest.json"
    manifest = {part["name"]: part for part in json.loads(manifest_file.read_text())} if manifest_file.exists() else {}
    if tuple(args.parts) == PARTS and set(manifest) != set(PARTS):
        raise ValueError(f"Native print manifest mismatch: {sorted(set(manifest) ^ set(PARTS))}")
    results = {}
    with tempfile.TemporaryDirectory(prefix="sg90-print-orient-") as tmp:
        for name in args.parts:
            part = process(args.slicer, args.native / (name+".stl"), args.out, Path(tmp))
            part["native_manifest"] = manifest.get(name)
            results[name] = part
            sl = part["selected"]["selected_settings_slice"]
            print(name, part["preferred_orientation"], sl["layers"], sl["filament_g_including_support"],
                  "g, pass=", part["pass"], sl["slicer_warnings"], flush=True)
    report = {"stl_coordinate_units": "millimetres", "slicer": version, "pass": all(p["pass"] for p in results.values()),
              "face_convention": "Native outward face against bed; p_print = R p_native + translation_mm.",
              "scope": "Generic 0.4 mm nozzle / 0.20 mm layers. Tested toolpaths, not a physical print.",
              "parts": results}
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")
    raise SystemExit(0 if report["pass"] else 1)
