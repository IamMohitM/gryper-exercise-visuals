"""Thumb-over ("false") grip: the thumb lies over the bar beside the index finger.

Reworks only the thumb of a grip.py solution. The four fingers, the handle line and the
native bone lengths stay the same. The thumb starts beside the index knuckle and follows the
fingers over the bar, with its pad on the metal.
"""
import math

from mathutils import Vector

from grip import FLEXION_LIMITS, flexion, pad_depths, solve_both, wrap_chain


def solve_thumb_over(rig, body, depsgraph, settings):
    """solve_both() with the thumb over the bar. The profile's own thumb mode is skipped, since
    its opposed thumb has no solution once the bar is rolled across the palm."""
    fit = rig.get("gripAppearance", "{}")
    rig["gripAppearance"] = "{}"
    try:
        grips = solve_both(rig, body, depsgraph, settings)
    finally:
        rig["gripAppearance"] = fit
    return thumb_over(rig, body, depsgraph, grips, settings["handleRadiusMetres"])


def thumb_over(rig, body, depsgraph, grips, handle_radius, gap=0.0005, beside=0.021):
    pads = pad_depths(rig, body, depsgraph)
    for side, sol in grips.items():
        centre, axis, palm = sol["centre"], sol["axis"], sol["palm"]
        across = palm.cross(axis)
        if across.y < 0:
            across = -across
        names = [f"finger1-{p}.{side}" for p in (1, 2, 3)]
        cmc = sol["joints"][names[0]][0]
        lengths = [(sol["joints"][n][1] - sol["joints"][n][0]).length for n in names]
        radii = [handle_radius + pads[n]["depth"] + gap for n in names]
        index = (sol["joints"][f"finger2-1.{side}"][0] - centre).dot(axis)

        best = None
        for i in range(120):
            for j in range(60):
                theta, phi = 2 * math.pi * i / 120, math.pi * j / 59
                mcp = cmc + lengths[0] * Vector((math.sin(phi) * math.cos(theta),
                                                 math.sin(phi) * math.sin(theta), math.cos(phi)))
                rel = mcp - centre
                u, v, along = rel.dot(across), rel.dot(palm), rel.dot(axis)
                # The metacarpal stays on the palm side of the bar; the joint crosses the gap
                # to the bar and the last segment lies over the top next to the index finger.
                if v > -radii[1] * 0.8 or u > -0.02 or along > index:
                    continue
                target = index - beside
                steps = [along, target, target]
                flat = [length ** 2 - (b - a) ** 2 for length, a, b in zip(lengths[1:], steps, steps[1:])]
                if min(flat) <= 0:
                    continue
                try:
                    pts = wrap_chain((u, v), (0, 0), [math.sqrt(f) for f in flat], radii[1:], 1)
                except ValueError:
                    continue
                world = [cmc] + [centre + axis * a + across * p + palm * q for (p, q), a in zip(pts, steps)]
                mcp_deg = flexion(world[1] - world[0], world[2] - world[1])
                ip_deg = flexion(world[2] - world[1], world[3] - world[2])
                if mcp_deg > FLEXION_LIMITS["thumbMcp"] or ip_deg > FLEXION_LIMITS["thumbIp"]:
                    continue
                cost = mcp_deg + 0.6 * ip_deg + max(0.0, -radii[1] - v) * 2000
                if best is None or cost < best[0]:
                    best = (cost, world, mcp_deg, ip_deg)
        if best is None:
            raise ValueError(f"No thumb-over solution for {side}")
        _, world, mcp_deg, ip_deg = best
        for i, n in enumerate(names):
            head, tail = world[i], world[i + 1]
            mid = (head + tail) / 2
            sol["joints"][n] = (head, tail)
            sol["ups"][n] = centre + axis * (mid - centre).dot(axis) - mid
        sol["report"]["thumb"] = {"mode": "over-bar", "mcpDegrees": mcp_deg, "ipDegrees": ip_deg,
                                  "besideIndexMetres": index - (world[3] - centre).dot(axis)}
    return grips
