"""Render the molecular contexts for the atom views."""

from pathlib import Path
from pymol import cmd

HERE = Path(__file__).resolve().parent


def draw(name, file, turn):
    cmd.reinitialize()
    cmd.set("max_threads", 2)
    cmd.load(str(file), "molecule")
    cmd.remove("not polymer and not elem Zn")
    cmd.bg_color("white")
    for key, value in dict(
        orthoscopic=1,
        ray_opaque_background=1,
        depth_cue=0,
        ray_trace_fog=0,
        ray_shadows=0,
        specular=0.18,
        ambient=0.48,
        antialias=1,
        cartoon_fancy_helices=1,
        cartoon_nucleic_acid_mode=1,
        cartoon_ladder_mode=1,
        cartoon_ring_mode=0,
        cartoon_tube_radius=0.55,
    ).items():
        cmd.set(key, value)
    cmd.set_color("pearl", [0.72, 0.75, 0.77])
    cmd.set_color("ocean", [0.22, 0.38, 0.53])
    cmd.set_color("oxide", [0.69, 0.24, 0.12])
    cmd.hide()
    cmd.show("cartoon", "polymer")
    cmd.color("pearl", "all")
    if name == "trna":
        cmd.color("ocean", "chain A and resi 27-43")
        cmd.color("oxide", "chain A and resi 31+38+39")
        cmd.show("sticks", "chain A and resi 31+38+39 and not backbone")
        cmd.set("stick_radius", 0.25)
        cmd.set("cartoon_tube_radius", 0.83)
    else:
        cmd.color("ocean", "polymer.protein")
        cmd.show("sticks", "resi 429+432+445+449+457+460+473+477 and not backbone")
        cmd.set("stick_radius", 0.15)
        cmd.color("oxide", "elem Zn")
        cmd.show("spheres", "elem Zn")
        cmd.set("sphere_scale", 0.95, "elem Zn")
    cmd.viewport(950, 1000)
    cmd.orient("polymer")
    for a, t in zip("xyz", turn):
        cmd.turn(a, t)
    cmd.zoom("all", buffer=7.5 if name == "trna" else 2.2, complete=0)
    cmd.png(str(HERE / (name + ".png")), width=950, height=1000, dpi=600, ray=1)


if __name__ == "__main__":
    draw("trna", HERE.parent / "data/trna_3l0u/3L0U.pdb", (0, 0, 90))
    draw("fingers", HERE / "12um.cif.gz", (0, 0, 90))
