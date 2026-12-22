"""Show two coordination environments after fitting the fixed candidate clusters."""

from pathlib import Path
import json
import numpy as np
from pymol import cmd

HERE = Path(__file__).resolve().parent


def draw(pdb, site, view):
    cmd.reinitialize()
    cmd.set("max_threads", 2)
    cmd.load(str(HERE / (pdb + ".cif.gz")), "domain")
    names = "+".join(str(d["resi"]) for d in site["donors"])
    cmd.remove(
        f"not (chain {site['chain']} and (resi {names} or resn BCN) and not name N+C+O+OXT and not hydro)"
    )
    sel = " or ".join(
        f"(resi {d['resi']} and name {d['atom']})"
        for d in site["donors"] + site["ligand_donors"]
    )
    cmd.select("contacts", sel)
    cmd.hide()
    cmd.bg_color("white")
    for key, value in dict(
        orthoscopic=1,
        ray_opaque_background=1,
        depth_cue=0,
        ray_trace_fog=0,
        ray_shadows=0,
        ray_trace_mode=1,
        ray_trace_gain=0.045,
        specular=0.17,
        ambient=0.46,
        antialias=2,
        stick_radius=0.107,
        dash_radius=0.022,
        dash_gap=0.105,
    ).items():
        cmd.set(key, value)
    cmd.show("sticks", "domain")
    cmd.color("gray65", "domain")
    for atom, rgb in [
        ("N", [0.23, 0.38, 0.53]),
        ("O", [0.69, 0.28, 0.21]),
        ("S", [0.73, 0.56, 0.23]),
    ]:
        cmd.set_color("atom" + atom, rgb)
        cmd.color("atom" + atom, "elem " + atom)
    cmd.color("gray83", "resn BCN")
    cmd.set("stick_radius", 0.073, "resn BCN")
    cmd.show("spheres", "contacts")
    cmd.set("sphere_scale", 0.14, "contacts")
    for key, rgb, r in [
        ("reference", [0.08, 0.08, 0.08], 0.120),
        ("refined", [0.06, 0.31, 0.54], 0.138),
        ("centroid", [0.79, 0.27, 0.095], 0.127),
    ]:
        cmd.set_color(key + "_ink", rgb)
        cmd.pseudoatom("pos_" + key, pos=site[key], vdw=r, color=key + "_ink")
        cmd.hide("everything", "pos_" + key)
        cmd.show("spheres", "pos_" + key)
    cmd.distance("links", "pos_reference", "contacts", 3.2)
    cmd.set("dash_color", "gray48")
    cmd.hide("labels")
    cmd.viewport(1800, 1150)
    cmd.reset()
    if pdb == "9g0j":
        # The crystal donor plane is viewed edge-on. It is used for display only.
        n = np.array(site["donor_plane"]["normal"])
        a, b, c = np.array([d["xyz"] for d in site["donors"]])
        u = (b - a) / np.linalg.norm(b - a)
        angle = np.deg2rad(view)
        x = u * np.cos(angle) + np.cross(n, u) * np.sin(angle)
        v = list(cmd.get_view())
        v[:9] = np.stack([x, n, np.cross(x, n)], axis=1).ravel().tolist()
        cmd.set_view(v)
    else:
        a, b, c = [np.array(site[k]) for k in ("reference", "centroid", "refined")]
        x = (b - c) / np.linalg.norm(b - c)
        z = np.cross(x, b - a)
        z = z / np.linalg.norm(z)
        v = list(cmd.get_view())
        v[:9] = np.stack([x, np.cross(z, x), z], axis=1).ravel().tolist()
        cmd.set_view(v)
        cmd.turn("x", 8)
        cmd.turn("y", -13)
        cmd.turn("z", view)
    cmd.zoom("pos_reference", buffer=5.25 if pdb == "9g0j" else 5.7)
    v = cmd.get_view()

    def projection(x):
        plane = (np.asarray(x) - v[12:15]) @ np.array(v[:9]).reshape(3, 3)
        factor = -575 / (
            v[11] * np.tan(np.deg2rad(float(cmd.get("field_of_view")) / 2))
        )
        return np.round(plane[:2] * [1, -1] * factor + [900, 575]).astype(int)

    for d in site["donors"]:
        print(d["resn"], d["resi"], projection(d["xyz"]))
    print(
        "refined", projection(site["refined"]), "centroid", projection(site["centroid"])
    )
    cmd.png(str(HERE / (pdb + ".png")), width=1800, height=1150, dpi=600, ray=1)


if __name__ == "__main__":
    examples = json.loads(
        (HERE.parent / "results/zinc/coordinate_examples.json").read_text()
    )
    draw("9g0j", examples["9g0j"][0], 40)
    draw("12um", examples["12um"][1], -26)
