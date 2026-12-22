"""Overlay two retrieved 1AZP poses in the released FTDMP candidate pool."""

from pathlib import Path
from pymol import cmd

HERE = Path(__file__).resolve().parent


def render():
    cmd.reinitialize()
    cmd.set("max_threads", 2)
    for obj in ("ftdmp", "direct"):
        cmd.load(str(HERE.parent / "data/docking/1AZP" / (obj + ".pdb")), obj)
    fit = cmd.pair_fit(
        "direct and chain A and name CA", "ftdmp and chain A and name CA"
    )
    print("Protein fit (angstroms)", fit)
    cmd.remove("direct and chain A")
    cmd.bg_color("white")
    for key, value in dict(
        orthoscopic=1,
        ray_opaque_background=1,
        depth_cue=0,
        ray_trace_fog=0,
        ray_shadows=0,
        specular=0.2,
        ambient=0.48,
        antialias=1,
        cartoon_fancy_helices=1,
        cartoon_nucleic_acid_mode=1,
        cartoon_ladder_mode=0,
        cartoon_ring_mode=0,
        cartoon_tube_radius=0.60,
    ).items():
        cmd.set(key, value)
    cmd.set_color("pearl", [0.66, 0.69, 0.71])
    cmd.set_color("ocean", [0.14, 0.34, 0.51])
    cmd.set_color("oxide", [0.69, 0.24, 0.12])
    cmd.hide()
    cmd.dss("chain A")
    cmd.show("cartoon", "all")
    cmd.show("sticks", "chain B+C")
    cmd.set("stick_radius", 0.18)
    cmd.color("pearl", "chain A")
    cmd.color("ocean", "direct and chain B+C")
    cmd.color("oxide", "ftdmp and chain B+C")
    cmd.viewport(1650, 1100)
    cmd.orient("all")
    cmd.turn("x", 10)
    cmd.zoom("all", buffer=3.8, complete=0)
    cmd.png(str(HERE / "poses.png"), width=1650, height=1100, dpi=600, ray=1)


if __name__ == "__main__":
    render()
