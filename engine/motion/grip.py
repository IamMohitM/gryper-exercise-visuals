"""Fit a handle along the knuckle line. Curl each finger until its pad touches the cylinder."""
import json
import math

from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from arm_frames import frame, perpendicular

FINGERS = [2, 3, 4, 5]
# Advisory authoring bounds in degrees; not clinical ranges.
FLEXION_LIMITS = {"mcp": 95.0, "pip": 110.0, "dip": 90.0, "thumbMcp": 75.0, "thumbIp": 90.0}


def wrap_chain(start, centre, lengths, radii, direction):
    """2D joints on successive circles around `centre` (+1 counter-clockwise)."""
    points = [start]
    for length, radius in zip(lengths, radii):
        px, py = points[-1]
        dx, dy = px-centre[0], py-centre[1]
        distance = math.hypot(dx, dy)
        along = (distance*distance+radius*radius-length*length)/(2*distance)
        if radius*radius-along*along < 0:
            raise ValueError("Phalanx cannot reach its handle contact circle")
        height = math.sqrt(radius*radius-along*along)
        ux, uy = dx/distance, dy/distance
        points.append((centre[0]+along*ux-direction*height*uy, centre[1]+along*uy+direction*height*ux))
    return points


def flexion(previous, following):
    """Unsigned angle between consecutive segment directions, degrees."""
    a, b = Vector(previous).normalized(), Vector(following).normalized()
    return math.degrees(a.angle(b))


def pad_depths(rig, body, depsgraph):
    """Measured palmar direction and depth for each finger bone at rest."""
    evaluated = body.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    tree = BVHTree.FromPolygons([body.matrix_world@v.co for v in mesh.vertices],
                                [tuple(p.vertices) for p in mesh.polygons])
    evaluated.to_mesh_clear()
    result = {}
    for bone in rig.data.bones:
        if not bone.name.startswith("finger"):
            continue
        axis = (bone.tail_local-bone.head_local).normalized()
        basis = bone.matrix_local.to_3x3()
        middle = (bone.head_local+bone.tail_local)/2
        best = None
        for step in range(24):
            angle = 2*math.pi*step/24
            direction = (basis.col[2]*math.cos(angle)+basis.col[0]*math.sin(angle)).normalized()
            hit = tree.ray_cast(middle, direction)
            depth = (hit[0]-middle).length if hit[0] else 0
            if best is None or depth > best[0]:
                best = (depth, direction)
        # The finger pad is the thick side of each phalanx; thumbs are rolled differently.
        if bone.name.startswith(("finger2", "finger3", "finger4", "finger5")):
            pad = basis.col[2]
            hit = tree.ray_cast(middle, pad)
            depth = (hit[0]-middle).length if hit[0] else best[0]
            head_hit = tree.ray_cast(bone.head_local, pad)
            head_depth = (head_hit[0]-bone.head_local).length if head_hit[0] else depth
        else:
            depth, pad = best
            head_depth = depth
        result[bone.name] = {"pad": perpendicular(pad, axis).normalized(),
                             "depth": depth, "headDepth": head_depth}
    return result


def opposed_thumb(cmc, lengths, radii, centre, axis, across, palm, index_along):
    """Opt-in diagonal opposition without stretching the native thumb bones.

    The old solve tried to put an unreachable MCP on the bar and left the whole
    thumb on one axial slice, under the middle fingers. Keep the MCP on the
    radial side of the index and let the distal segments wrap diagonally inward.
    This is an authored fit hypothesis, not a validated anatomical constraint.
    """
    def plane(point):
        relative = point-centre
        return (relative.dot(across), relative.dot(palm)), relative.dot(axis)

    best = None
    for i in range(96):
        for j in range(48):
            theta, phi = 2*math.pi*i/96, math.pi*j/47
            mcp = cmc+lengths[0]*Vector((math.sin(phi)*math.cos(theta),
                                        math.sin(phi)*math.sin(theta), math.cos(phi)))
            (u, v), along = plane(mcp)
            if u >= 0 or along > index_along-.002:
                continue
            tip_along = index_along+.004
            steps = [along+(tip_along-along)*f for f in (0, .52, 1)]
            projected = [math.sqrt(max(0, length*length-(b-a)**2))
                         for length, a, b in zip(lengths[1:], steps, steps[1:])]
            if any(abs(b-a) >= length for length, a, b in zip(lengths[1:], steps, steps[1:])):
                continue
            try:
                points = wrap_chain((u, v), (0, 0), projected, radii[1:], -1)
            except ValueError:
                continue
            world = [cmc]+[centre+axis*a+across*p+palm*q
                           for (p, q), a in zip(points, steps)]
            mcp_angle = flexion(world[1]-world[0], world[2]-world[1])
            ip_angle = flexion(world[2]-world[1], world[3]-world[2])
            if mcp_angle > FLEXION_LIMITS["thumbMcp"] or ip_angle > FLEXION_LIMITS["thumbIp"]:
                continue
            cost = abs(along-(index_along-.004))*3+abs(math.hypot(u, v)-radii[1])
            if best is None or cost < best[0]:
                best = (cost, world)
    if best is None:
        raise ValueError("No unstretched diagonal thumb opposition within authored bounds")
    return best


def solve(rig, side, pads, settings):
    """Hand-local handle line and wrapped digit joints for one hand."""
    hand = rig.data.bones[f"hand.{side}"]
    to_local = hand.matrix_local.inverted()
    local = {b.name: (to_local@b.head_local, to_local@b.tail_local)
             for b in rig.data.bones if b.name.startswith("finger") and b.name.endswith(side)}
    pad_local = {name: (to_local.to_3x3()@pads[name]["pad"]).normalized() for name in local}
    radius, gap = settings["handleRadiusMetres"], settings.get("contactGapMetres", .0005)
    mcps = [local[f"finger{d}-1.{side}"][0] for d in FINGERS]
    palm = Vector((0, 0, 1))
    axis = perpendicular(mcps[-1]-mcps[0], palm).normalized()
    # A supported back squat can seat the shaft across the palm instead of
    # following the diagonal knuckle line. Re-solve the full wrap on that axis.
    if roll := settings.get("handleAcrossPalmDegrees", 0.0):
        axis = Matrix.Rotation(math.radians(roll if side == "L" else -roll), 3, "Z") @ axis
    across = palm.cross(axis)  # in-plane, perpendicular to the handle
    if across.dot(Vector((0, 1, 0))) < 0:
        across = -across  # distal
    origin = sum(mcps, Vector())/len(mcps)
    offset = settings.get("handleProximalOffsetMetres", .004)
    height = 0.0
    for digit, mcp in zip(FINGERS, mcps):
        u = (mcp-origin).dot(across)+offset
        need = radius+pads[f"finger{digit}-1.{side}"]["headDepth"]+gap
        height = max(height, math.sqrt(max(0, need*need-u*u)))
    centre = origin+palm*height-across*offset

    def plane(point):
        relative = point-centre
        return (relative.dot(across), relative.dot(palm)), relative.dot(axis)

    joints, report, contacts = {}, {}, []
    for digit in FINGERS:
        names = [f"finger{digit}-{p}.{side}" for p in (1, 2, 3)]
        start, along = plane(local[names[0]][0])
        lengths = [(local[n][1]-local[n][0]).length for n in names]
        radii = [radius+pads[n]["depth"]+gap for n in names]
        points = wrap_chain(start, (0, 0), lengths, radii, 1)
        world = [centre+axis*along+across*u+palm*v for u, v in points]
        joints.update({n: (world[i], world[i+1]) for i, n in enumerate(names)})
        metacarpal = local[names[0]][0]-to_local@rig.data.bones[f"hand.{side}"].tail_local
        report[f"finger{digit}"] = {
            "mcpDegrees": flexion(metacarpal, world[1]-world[0]),
            "pipDegrees": flexion(world[1]-world[0], world[2]-world[1]),
            "dipDegrees": flexion(world[2]-world[1], world[3]-world[2]),
            "wrapDegrees": math.degrees(math.atan2(points[-1][1], points[-1][0])-math.atan2(points[0][1], points[0][0])) % 360}
        contacts += [centre+axis*along]
    names = [f"finger1-{p}.{side}" for p in (1, 2, 3)]
    cmc = local[names[0]][0]
    lengths = [(local[n][1]-local[n][0]).length for n in names]
    thumb_radius = [radius+pads[n]["depth"]+gap for n in names]
    index_along = plane(mcps[0])[1]
    # The thumb wraps beside the index finger on its radial side (axis runs index -> little).
    target_along = index_along-settings.get("thumbAxialOffsetMetres", .019)
    best = None
    for i in range(72):
        for j in range(36):
            theta, phi = 2*math.pi*i/72, math.pi*j/35
            candidate = cmc+lengths[0]*Vector((math.sin(phi)*math.cos(theta), math.sin(phi)*math.sin(theta), math.cos(phi)))
            (u, v), along = plane(candidate)
            error = abs(math.hypot(u, v)-thumb_radius[1])*4+abs(along-target_along)
            if u < 0 and (best is None or error < best[0]):
                best = (error, candidate)
    thumb_mcp = best[1]
    start, along = plane(thumb_mcp)
    points = wrap_chain(start, (0, 0), lengths[1:], thumb_radius[1:], -1)
    world = [cmc]+[centre+axis*along+across*u+palm*v for u, v in points]
    fit = json.loads(rig.get("gripAppearance", "{}"))
    if fit.get("thumbMode") == "diagonal-opposition":
        cost, world = opposed_thumb(cmc, lengths, thumb_radius, centre, axis, across, palm, index_along)
        thumb_mcp, best = world[1], (cost, world[1])
    joints.update({n: (world[i], world[i+1]) for i, n in enumerate(names)})
    report["thumb"] = {"mcpDegrees": flexion(world[1]-world[0], world[2]-world[1]),
                       "ipDegrees": flexion(world[2]-world[1], world[3]-world[2]),
                       "thumbMcpBarGapMetres": (plane(thumb_mcp)[0][0]**2+plane(thumb_mcp)[0][1]**2)**.5
                       - thumb_radius[1], "thumbSearchCost": best[0],
                       "cmcPlane": [*plane(cmc)[0], plane(cmc)[1]], "targetAlong": target_along,
                       "mcpPlane": [*plane(thumb_mcp)[0], plane(thumb_mcp)[1]],
                       "targetRadius": thumb_radius[1]}
    if fit.get("thumbMode") == "diagonal-opposition":
        report["thumb"]["mode"] = "diagonal-opposition"
        report["thumb"]["tipAlong"] = plane(world[-1])[1]
    limits = []
    for digit, values in report.items():
        for joint, value in values.items():
            key = {"mcpDegrees": "thumbMcp" if digit == "thumb" else "mcp", "pipDegrees": "pip",
                   "dipDegrees": "dip", "ipDegrees": "thumbIp"}.get(joint)
            if key and value > FLEXION_LIMITS[key]:
                limits.append(f"{digit}.{joint}={value:.0f}>{FLEXION_LIMITS[key]:.0f}")
    if limits:
        raise ValueError("Grip exceeds advisory flexion bounds: "+", ".join(limits))
    ups = {n: (centre+axis*plane((h+t)/2)[1]-(h+t)/2) for n, (h, t) in joints.items()}
    return {"centre": centre, "axis": axis, "palm": palm, "joints": joints, "ups": ups,
            "restPads": pad_local, "report": report}


def solve_both(rig, body, depsgraph, settings):
    pads = pad_depths(rig, body, depsgraph)
    solution = {side: solve(rig, side, pads, settings) for side in "LR"}
    rig["gripSolution"] = json.dumps({side: s["report"] for side, s in solution.items()})
    return solution


def hand_matrix(solution, bar_axis, palm_normal):
    """World hand rotation putting the local handle axis on the bar, palm toward it."""
    a, z = solution["axis"], solution["palm"]
    local = frame_columns(a, z)
    world = frame_columns(bar_axis.normalized(), perpendicular(palm_normal, bar_axis).normalized())
    return world@local.transposed()


def frame_columns(axis, normal):
    return Matrix((axis, normal.cross(axis), normal)).transposed()


def finger_rotations(rig, side, solution, hand_world):
    """World (head, rotation) for each digit bone, given the posed hand matrix."""
    rotation, result = hand_world.to_3x3(), {}
    for name, (head, tail) in solution["joints"].items():
        rest = rig.data.bones[name]
        rest_dir = rest.tail_local-rest.head_local
        to_rest = frame(rest_dir, rig.data.bones[f"hand.{side}"].matrix_local.to_3x3()@solution["restPads"][name])
        posed = frame(rotation@(tail-head), rotation@solution["ups"][name])
        result[name] = (hand_world@head, posed@to_rest.transposed()@rest.matrix_local.to_3x3())
    return result
