"""Render the two aligned tRNA sites. Execute with Python in a PyMOL environment."""

import json
from pathlib import Path
import pymol
from pymol import cmd


def render(scene, name, output, view):
    cmd.reinitialize()
    cmd.bg_color("white")
    cmd.set("orthoscopic", 1)
    cmd.set("ray_shadows", 0)
    cmd.set("depth_cue", 0)
    cmd.set("ray_trace_fog", 0)
    cmd.set("specular", 0.23)
    cmd.set("antialias", 2)
    cmd.set("ray_opaque_background", 1)
    cmd.set("ray_trace_mode", 1)
    cmd.set("ray_trace_gain", 0.05)
    cmd.set("stick_radius", 0.125)
    cmd.set("valence", 0)
    cmd.read_pdbstr(scene["objects"][name]["pdb"], "junction")
    cmd.remove("not name N1+C2+N3+C4+C5+C6+N6+O4+N7+C8+N9+O2")
    cmd.hide()
    cmd.show("sticks", "junction")
    for residue, color in (
        (31, [0.26, 0.40, 0.58]),
        (38, [0.54, 0.47, 0.38]),
        (39, [0.49, 0.54, 0.57]),
    ):
        cmd.set_color("base" + str(residue), color)
        cmd.color("base" + str(residue), f"resi {residue}")
    polar = "(resi 31 and name N1+N6) or (resi 38 and name N1+N6+N7) or (resi 39 and name O4+O2+N3)"
    cmd.show("spheres", polar)
    cmd.set("sphere_scale", 0.16, polar)
    for i, j in (("N1", "N3"), ("N6", "O4")):
        cmd.distance("pairing", f"resi 31 and name {i}", f"resi 39 and name {j}")
    cmd.set("dash_color", "gray30")
    cmd.set("dash_radius", 0.033)
    cmd.set("dash_gap", 0.15)
    cmd.hide("labels")
    for site, color in (("N1", [0.10, 0.29, 0.47]), ("N7", [0.68, 0.19, 0.10])):
        cmd.set_color("location" + site, color)
        cmd.pseudoatom(
            "w" + site,
            pos=scene["witnesses"][name + "_witness_" + site],
            vdw=0.29,
            color="location" + site,
        )
        cmd.hide("everything", "w" + site)
        cmd.show("spheres", "w" + site)
    cmd.viewport(1800, 1000)
    cmd.set_view(scene["view"])
    cmd.turn("y", -18)
    cmd.turn("x", 13)
    cmd.zoom("junction or wN1 or wN7", buffer=0.25, complete=0)
    if view is not None:
        cmd.set_view(view)
    cmd.png(str(output / (name + ".png")), width=1800, height=1000, dpi=600, ray=1)
    return cmd.get_view()


if __name__ == "__main__":
    directory = Path(__file__).resolve().parent
    scene = json.loads((directory.parent / "data/trna_3l0u/rna_aligned_scene.json").read_text())
    shared = render(scene, "crystal", directory, None)
    render(scene, "prediction", directory, shared)
