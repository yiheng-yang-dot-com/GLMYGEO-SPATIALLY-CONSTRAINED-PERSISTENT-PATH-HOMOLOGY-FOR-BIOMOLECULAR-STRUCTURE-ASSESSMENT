"""Render the two Cys2His2 sites using the archived predictions."""

from pathlib import Path
import json
import numpy as np
import pymol
from pymol import cmd

HERE = Path(__file__).resolve().parent
pred = json.loads((HERE.parent / "results/zinc/zinc_predictions.json").read_text())
sites = np.array(pred["holdout_32_1A"]["12um"]["xyz"])


def render(ion, ligands, angles):
    cmd.reinitialize()
    cmd.load(str(HERE / "12um.cif.gz"), "domain")
    center = cmd.get_atom_coords(f"chain A and resi {ion} and elem Zn")
    distance = np.linalg.norm(sites - center, axis=1)
    pos = sites[distance.argmin()]
    print(ion, center, pos, min(distance))
    cmd.remove("not (chain A and resi " + ligands + " and not name N+C+O+OXT and not hydro)")
    donors = cmd.get_coords("name SG+NE2")
    assert len(donors) == 4
    cmd.bg_color("white")
    cmd.set("orthoscopic", 1)
    cmd.set("ray_shadows", 0)
    cmd.set("depth_cue", 0)
    cmd.set("ray_trace_fog", 0)
    cmd.set("specular", 0.23)
    cmd.set("antialias", 2)
    cmd.set("max_threads", 2)
    cmd.set("ray_opaque_background", 1)
    cmd.set("ray_trace_mode", 1)
    cmd.set("ray_trace_gain", 0.06)
    cmd.set("stick_radius", 0.125)
    cmd.hide()
    cmd.show("sticks", "domain")
    cmd.color("gray65", "domain")
    cmd.set_color("nitrogen", [0.18, 0.34, 0.52])
    cmd.color("nitrogen", "elem N")
    cmd.set_color("sulfur", [0.72, 0.52, 0.22])
    cmd.color("sulfur", "elem S")
    cmd.show("spheres", "name SG+NE2")
    cmd.set("sphere_scale", 0.19, "name SG+NE2")
    cmd.pseudoatom("crystal", pos=center, vdw=0.14, color="black")
    cmd.pseudoatom("predicted", pos=pos.tolist(), vdw=0.14, color="firebrick")
    cmd.hide("everything", "crystal or predicted")
    cmd.show("spheres", "crystal or predicted")
    cmd.distance("contacts", "crystal", "name SG+NE2", 3.0)
    cmd.set("dash_color", "gray40")
    cmd.set("dash_radius", 0.03)
    cmd.set("dash_gap", 0.12)
    cmd.hide("labels")
    cmd.viewport(1800, 1100)
    cmd.reset()
    for axis, angle in zip("xyz", angles):
        cmd.turn(axis, angle)
    cmd.zoom("crystal", buffer=5.85)
    cmd.png(str(HERE / f"zinc{ion}.png"), width=1800, height=1100, dpi=600, ray=1)


if __name__ == "__main__":
    render(502, "457+460+473+477", (20, 70, 57))
    render(503, "429+432+445+449", (10, 55, -7))
