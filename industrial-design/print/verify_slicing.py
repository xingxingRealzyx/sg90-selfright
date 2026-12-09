"""Verify the print-oriented STL files and slice them locally without sending anything to a printer."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
PARTS = ("base_shell", "middle_shell", "upper_shell", "axis_bezel", "tip/top-core", "tip/tip-cap", "servo/servo-cover")
ORIENTATIONS = {
    "base_shell": "open skirt on its lower rim", "middle_shell": "exterior +Y flat on bed",
    "upper_shell": "exterior +X flat on bed", "axis_bezel": "rear face flat on bed",
    "tip/tip-cap": "closed flat end down", "tip/top-core": "outer +X rail face on bed",
    "servo/servo-cover": "closed back face on bed, open cavity facing up",
}
# Source CAD extents, measured in millimetres in the delivered print orientation.
ADDITIONAL_EXTENTS_MM = {"tip/tip-cap": [12., 12., 9.2], "tip/top-core": [67.2, 26.6, 24.8],
                         "servo/servo-cover": [17.3146, 30.6392, 17.78]}
PROFILE = {
    "layer-height": ".20", "first-layer-height": ".20", "nozzle-diameter": ".40",
    "filament-diameter": "1.75", "filament-density": "1.27", "temperature": "235",
    "first-layer-temperature": "240", "bed-temperature": "75", "first-layer-bed-temperature": "80",
    "perimeters": "3", "top-solid-layers": "4", "bottom-solid-layers": "4",
    "fill-density": "15%", "skirts": "0", "brim-width": "0",
    "perimeter-speed": "40", "external-perimeter-speed": "30",
}
PARAMS = re.compile(r"\b([XYE])(-?(?:\d+(?:\.\d*)?|\.\d+))")


def mesh_properties(path, expected):
    # STL stores separate coordinates for each facet. Weld equal vertices, without filling holes.
    mesh = trimesh.load_mesh(path, process=False)
    mesh.merge_vertices(digits_vertex=6)
    edge_counts = np.bincount(mesh.edges_unique_inverse)
    parts = mesh.split(only_watertight=False)
    sizes = mesh.extents
    return {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "triangles": len(mesh.faces), "components": len(parts),
        "watertight": bool(mesh.is_watertight), "consistent_winding": bool(mesh.is_winding_consistent),
        "nonmanifold_or_boundary_edges": int(np.sum(edge_counts != 2)),
        "degenerate_triangles": int(np.count_nonzero(~mesh.nondegenerate_faces(height=1e-8))),
        "solid_volume_mm3": round(float(mesh.volume), 3),
        "extents_mm": sizes.round(3).tolist(), "lowest_z_mm": round(float(mesh.bounds[0, 2]), 4),
        "source_extents_mm": expected,
        "matches_design_within_0.15_mm": bool(np.allclose(sizes, expected, rtol=0., atol=.15)) if expected else None,
    }


def toolpath_properties(path):
    current_layer = 0
    extrusion = 0.
    relative = False
    role = None
    total_moves = support_moves = 0
    part_layers = set()
    volume = mass = None
    zs = []
    for line in path.read_text().splitlines():
        if line.startswith(";LAYER_CHANGE"):
            current_layer += 1
        elif line.startswith(";Z:"):
            zs.append(float(line[3:]))
        elif line.startswith(";TYPE:"):
            role = line.removeprefix(";TYPE:").strip()
        elif line.startswith("; filament used [cm3] ="):
            volume = float(line.split("=")[1])
        elif line.startswith("; filament used [g] ="):
            mass = float(line.split("=")[1])
        else:
            command = line.split(";", 1)[0].strip()
            if not command:
                continue
            op = command.split(" ", 1)[0]
            if op in ("M82", "M83"):
                relative = op == "M83"
            if op not in ("G0", "G1", "G92"):
                continue
            params = dict(PARAMS.findall(command))
            if "E" not in params:
                continue
            e = float(params["E"])
            delta = e if relative else e - extrusion
            extrusion = (extrusion + e) if relative and op != "G92" else e
            if op != "G1" or delta <= 0 or not ("X" in params or "Y" in params) or current_layer == 0:
                continue
            if role and "Support material" in role:
                support_moves += 1
            elif role and role not in ("Custom", "Skirt/Brim", "Wipe tower"):
                total_moves += 1
                part_layers.add(current_layer)
    return {"layers": current_layer, "layers_with_part_extrusion": len(part_layers),
            "part_xy_extrusions": total_moves, "support_xy_extrusions": support_moves,
            "first_layer_z_mm": zs[0] if zs else None, "last_layer_z_mm": zs[-1] if zs else None,
            "filament_cm3_including_support": volume, "filament_g_including_support": mass}


def slice_part(slicer, path, folder, use_support, profile):
    output = folder / (path.stem + ("-support" if use_support else "-plain") + ".gcode")
    opts = [token for k, v in profile.items() for token in ("--" + k, v)]
    # Request normal UTF-8 text G-code to verify positive-E paths; keep it in the temporary folder.
    cmd = [slicer, "--export-gcode", "--no-binary-gcode", *opts,
           "--support-material" if use_support else "--no-support-material",
           "--output", str(output), str(path)]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=240)
    logs = res.stdout + "\n" + res.stderr
    warnings = [re.sub(r"\s+", " ", s.strip()) for s in
                re.findall(r"(?im)^print warning:(.*?)(?=^\d+ =>|^Slicing result|^print warning:|\Z)", logs, re.S)]
    return {**toolpath_properties(output), "slicer_warnings": warnings}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slicer", default=os.getenv("PRUSASLICER", "prusa-slicer"))
    parser.add_argument("--directory", type=Path, default=HERE)
    parser.add_argument("--output", type=Path, default=HERE / "slicing-verification.json")
    args = parser.parse_args()
    print_frame = json.loads((args.directory / "print-frame.json").read_text())
    expected_sizes = {**ADDITIONAL_EXTENTS_MM, **{name: row["size_mm"] for name, row in print_frame.items()}}
    version = subprocess.check_output([args.slicer, "--help"], text=True).splitlines()[0]
    results = {}
    with tempfile.TemporaryDirectory(prefix="sg90-fdm-") as scratch:
        for name in PARTS:
            path = args.directory / (name + ".stl")
            mesh = mesh_properties(path, expected_sizes[name])
            material = "TPU" if name == "tip/tip-cap" else "PETG"
            profile = PROFILE.copy()
            if material == "TPU":
                profile.update({"filament-density": "1.21", "temperature": "225",
                                "first-layer-temperature": "225", "bed-temperature": "50",
                                "first-layer-bed-temperature": "50", "perimeter-speed": "20",
                                "external-perimeter-speed": "16", "infill-speed": "22"})
            slices = {"unsupported": slice_part(args.slicer, path, Path(scratch), False, profile)}
            if slices["unsupported"]["slicer_warnings"]:
                supported_profile = profile.copy()
                if any("Low bed adhesion" in warning for warning in slices["unsupported"]["slicer_warnings"]):
                    supported_profile["brim-width"] = "3"
                slices["auto_support"] = slice_part(args.slicer, path, Path(scratch), True, supported_profile)
                slices["auto_support"]["brim_width_mm"] = float(supported_profile["brim-width"])
            preferred = slices.get("auto_support", slices["unsupported"])
            checks = (mesh["watertight"], mesh["consistent_winding"], mesh["components"] == 1,
                      mesh["nonmanifold_or_boundary_edges"] == 0, mesh["degenerate_triangles"] == 0,
                      mesh["solid_volume_mm3"] > 0, abs(mesh["lowest_z_mm"]) < .05,
                      mesh["matches_design_within_0.15_mm"] is True, preferred["layers"] > 1,
                      slices["unsupported"]["layers"] == slices["unsupported"]["layers_with_part_extrusion"],
                      preferred["layers_with_part_extrusion"] == slices["unsupported"]["layers_with_part_extrusion"],
                      preferred["filament_cm3_including_support"] > 0)
            quantity = 2 if name in {"axis_bezel", "tip/tip-cap", "servo/servo-cover"} else 1
            results[name] = {"pass": all(checks), "path": name + ".stl", "quantity_per_robot": quantity,
                             "material_for_test": material,
                             "orientation": ORIENTATIONS[name], "profile": profile, "mesh": mesh, "slicing": slices}
    report = {"slicer": version, "stl_units": "mm", "parts": results,
              "pass": all(r["pass"] for r in results.values())}
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({name: r["pass"] for name, r in results.items()}))
    if not report["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
