"""Generate a replaceable R6 ground pad and its upper link in SolidCraft (mm)."""
from pathlib import Path
import importlib.util
import tempfile

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("frame", HERE.parents[2] / "cad" / "build.py")
frame = importlib.util.module_from_spec(spec)
spec.loader.exec_module(frame)


def upper_link():
    features = frame.make_top()
    assert features[-1]["params"]["name"] == "Crosswise ground pad"
    return features[:-1] + [
        frame.cyl("top", "Fixed central contact and pad shoulders", [0, -6.6, 142], 6, 11.4, op="join"),
        frame.cyl("top", "Left 8.8 mm locating pin", [0, -14.2, 142], 4.4, 7.9, op="join"),
        frame.cyl("top", "Right 8.8 mm locating pin", [0, 4.5, 142], 4.4, 7.9, op="join"),
    ]


def sleeve():
    return [
        frame.cyl("cap", "R6 protective sleeve", [0, 0, 0], 6, 9.2, [0, 0, 1], "new"),
        frame.cyl("cap", "8.7 mm socket and 1.6 mm end wall", [0, 0, 1.6], 4.35, 8, [0, 0, 1]),
        frame.primitive("cone", "Lead in for the printed TPU sleeve", "cap", "cut",
                        base=[0, 0, 8.6], axis=[0, 0, 1], radius=4.35, top_radius=4.65, height=0.72),
    ]


def main():
    with tempfile.TemporaryDirectory(prefix="solidcraft-pads-") as temp:
        for name, body, features, material, density, color in (
            ("top-core", "top", upper_link(), "PETG", 1.27, "#E5E2D8"),
            ("tip-cap", "cap", sleeve(), "TPU_95A", 1.21, "#353A3D"),
        ):
            features.extend([
                frame.command("material.create", name=material, density_g_cm3=density, color=color),
                frame.command("material.assign", bodies=[body], material=material),
            ])
            if name == "top-core":
                # Keep the assembly datums in the native file. Put the wide, outside face
                # of the upper drive cheek on the bed for the individual STL.
                frame.run(features, Path(temp), name, ["--save", str(HERE / (name + ".sc"))])
                on_bed = frame.command("solid.move", bodies=[body], name="Seat outer drive cheek on bed",
                                       matrix=[[0, 0, 1, -80.8], [0, 1, 0, 14.2], [-1, 0, 0, 18.8]])
                frame.run(features + [on_bed], Path(temp), name + "-bed", ["--out", str(HERE / (name + ".stl"))])
            else:
                frame.run(features, Path(temp), name, ["--save", str(HERE / (name + ".sc")),
                                                      "--out", str(HERE / (name + ".stl"))])


if __name__ == "__main__":
    main()
