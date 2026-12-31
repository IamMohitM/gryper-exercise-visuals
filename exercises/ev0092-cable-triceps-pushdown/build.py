"""Cable Triceps Pushdown."""
import math

import bpy
from engine.paths import coaching
from mathutils import Matrix, Vector


from arms_seat import BODY, BRA, SHORTS, elbow_angles, flat_feet, grip_arm, hands_ok, key_object
from common import (asymmetric_cycle_wave, check_floor_feet, check_handle_grip, clear_scene, defer_meshes,
                    linearize_keys, load_athlete, pose_torso, standing_hip_z, verify_source)
from equipment import _cyl_x, _cyl_z, _empty, studio_materials
from grip import solve_both
from machines_upper import create_cable_station, key_stack
from cable_machines import place_cable_segment

HANDLE_RADIUS = 0.0145
LEAN = math.radians(9.0)
TOE_OUT = math.radians(10.0)
DROOP = math.radians(7.0)  # each side of the bar angles down, so the palms turn in slightly
START_ELBOW, END_ELBOW = 72.0, 171.0  # interior elbow angle, 180 = straight

COACHING = coaching(__file__)
CYCLE_FRAMES = COACHING["frames"]
FPS = COACHING["tempo"]["fps"]


def pose_body(rig, rest, dims, hip, frame):
    joints = pose_torso(rig, rest, hip, LEAN, frame, head_pitch=LEAN * 0.3, protraction=-0.020)
    flat_feet(rig, rest, joints, 0.135 * dims["hipHalf"] / 0.1142, rest["ankle.L"].y, TOE_OUT, frame,
              pole=(0.05, -0.60, -0.30))
    return joints


def parked_elbow(dims, joints):
    """Elbow just in front of the ribs. The slight flare is what lets the palms face down on the bar."""
    flare = 0.40 if dims["isFemale"] else 0.31
    return joints["shoulder.L"] + Vector((flare, -0.20, -1.0)).normalized() * dims["uaLen"]


def on_arc(elbow, radius, swing):
    """Bar position on a circle around the elbow, seen from the side: 0 = hanging down, 90 = forward."""
    return Vector((0.0, elbow.y - radius * math.sin(swing), elbow.z - radius * math.cos(swing)))


def pose_arms(rig, joints, grips, bar, bar_pos, grip_x, elbow, frame):
    key_object(bar, frame, bar_pos, Matrix.Identity(3))
    out = {}
    for side, sign in (("L", 1.0), ("R", -1.0)):
        shoulder = joints[f"shoulder.{side}"]
        aim = Vector((sign * elbow.x, elbow.y, elbow.z))
        pole = shoulder + (aim - shoulder) * 4 + Vector((0, 0.35, 0))
        out[side] = grip_arm(rig, side, grips[side], shoulder, bar_pos + Vector((sign * grip_x, 0, -grip_x * math.tan(DROOP))),
                             Vector((math.cos(DROOP), 0, -sign * math.sin(DROOP))),
                             pole, Vector((0, 0.6, -0.8)), frame)
    return out


def solve_arc(rig, joints, grips, bar, grip_x, elbow, reach):
    """Start (START_ELBOW) and end (END_ELBOW) of the bar path as radius and swing about the elbow."""
    def angle(radius, swing):
        try:
            return pose_arms(rig, joints, grips, bar, on_arc(elbow, radius, swing), grip_x, elbow, 1)["L"]
        except ValueError:
            return None

    lo, hi = math.radians(60), math.radians(125)
    for _ in range(12):  # more swing = more bend
        mid = (lo + hi) / 2
        m = angle(reach, mid)
        lo, hi = (mid, hi) if m is not None and m["elbowDeg"] > START_ELBOW else (lo, mid)
    start = (reach, lo)
    swing = math.atan2(0.20, 1.0)  # in line with the upper arm
    lo, hi = reach * 0.80, reach * 1.12
    for _ in range(14):
        mid = (lo + hi) / 2
        m = angle(mid, swing)
        lo, hi = (mid, hi) if m is not None and m["elbowDeg"] < END_ELBOW else (lo, mid)
    return start, (lo, swing)


def build(out_dir, gender="male", quick=False):
    clear_scene()
    rig, rest, body, _, dims = load_athlete(gender)
    scene = bpy.context.scene
    scene.render.fps, scene.frame_start, scene.frame_end = FPS, 1, CYCLE_FRAMES

    mats = studio_materials()
    grips = solve_both(rig, body, bpy.context.evaluated_depsgraph_get(),
                       {"handleRadiusMetres": HANDLE_RADIUS, "contactGapMetres": 0.0005})
    female = dims["isFemale"]
    grip_x = 0.172 if not female else 0.164
    reach = dims["faLen"] + (0.072 if not female else 0.062)
    hip = Vector((0, rest["hip"].y + 0.035, standing_hip_z(rest, 0.27 * dims["hipHalf"] / 0.1142, factor=0.992)))

    eq = create_cable_station(pulley_y=-0.47 if not female else -0.42, pulley_z=2.02 if not female else 1.88, mats=mats)
    bar = _empty("Pushdown bar", eq["root"], (0, -0.4, 1.2))
    half = 0.25 if not female else 0.22
    for side, sign in (("L", 1), ("R", -1)):
        arm = _empty(f"Pushdown bar arm.{side}", bar)
        arm.rotation_euler.y = sign * DROOP
        run = half / math.cos(DROOP)
        _cyl_x(f"Pushdown bar shaft.{side}", HANDLE_RADIUS, run, (sign * run / 2, 0, 0), mats["chrome"], arm, verts=44,
               bevel=0.0015)
        _cyl_x(f"Pushdown bar end.{side}", HANDLE_RADIUS + 0.008, 0.020, (sign * run, 0, 0), mats["rubber"], arm, verts=28,
               bevel=0.004)
    _cyl_x("Pushdown bar centre", HANDLE_RADIUS + 0.004, 0.050, (0, 0, 0), mats["chrome"], bar, verts=32, bevel=0.003)
    _cyl_z("Pushdown bar eye", 0.012, 0.060, (0, 0, 0.034), mats["chrome"], bar, verts=20, bevel=0.002)

    m = {}
    with defer_meshes():
        for frame in range(1, CYCLE_FRAMES + 2):
            scene.frame_set(frame)
            phase = asymmetric_cycle_wave(frame, CYCLE_FRAMES, phase1_end=24, hold1_end=30, phase2_end=78)
            joints = pose_body(rig, rest, dims, hip, frame)
            elbow = parked_elbow(dims, joints)
            if frame == 1:
                start, end = solve_arc(rig, joints, grips, bar, grip_x, elbow, reach)
            pos = on_arc(elbow, *(a * (1 - phase) + b * phase for a, b in zip(start, end)))
            m[frame] = pose_arms(rig, joints, grips, bar, pos, grip_x, elbow, frame)["L"]
            place_cable_segment(eq["cable"], eq["pulley"] + Vector((0, 0.052, 0)), pos + Vector((0, 0, 0.060)), frame)
            if frame == 1:
                start_z = pos.z
            key_stack(eq, start_z - pos.z, frame)
    linearize_keys()
    drift = max((v["elbow"] - m[1]["elbow"]).yz.length for v in m.values())
    print(f"ev0092[{gender}] start={m[1]['elbowDeg']} end={m[27]['elbowDeg']} elbowDrift={drift * 1000:.0f}mm "
          f"maxWrist={max(v['wristDevDeg'] for v in m.values())}", flush=True)

    def extra_check(sc, r, frame):
        g = bpy.context.evaluated_depsgraph_get()
        b = sc.objects[BODY]
        extras = [sc.objects[n] for n in ("Pushdown bar eye", "Cable cable", "Cable pulley")]
        hands, hits = check_handle_grip(sc, r, b, grips, {s: sc.objects[f"Pushdown bar shaft.{s}"] for s in "LR"}, extras, g)
        # The bar must clear the thighs and shorts at the bottom (hands excluded by group).
        feet = check_floor_feet(sc, b, g)
        elbows = elbow_angles(r)
        moved = max((r.pose.bones[f"forearm.{s}"].head.yz - first).length for s in "LR")
        rng = {1: max(elbows.values()) <= 78.0, 27: min(elbows.values()) >= 165.0}.get(frame, True)
        ok = (hands_ok(hands, hits) and rng and moved < 0.030
              and all(-0.004 <= f["minZ"] <= 0.006 for f in feet.values()))
        return ok, {"handles": hands, "extras": hits, "feet": feet, "elbowDeg": elbows, "elbowDriftM": round(moved, 4)}

    first = m[1]["elbow"].yz.copy()
    cam_z = 1.04 if not female else 0.97
    ortho = 2.52 if not female else 2.36
    target = [0.0, -0.22, cam_z]
    verify_source(scene, rig, out_dir, COACHING,
                      {"position": [3.80, -3.50, cam_z + 0.42], "target": target, "orthoScale": ortho},
                      {"position": [4.6, -0.22, cam_z + 0.10], "target": target, "orthoScale": ortho},
                      extra_frame_check=extra_check, quick=quick, gender=gender)
