"""Check the saved rig, clothing, exercise contacts and loop closure."""
from engine.paths import digest
from mathutils.bvhtree import BVHTree
import json
from pathlib import Path

import bpy


from contact_checks import inspect_contacts
from muscle_masks import attach_muscle_aovs

from studio_render import configure_studio
from clean_blend import save_source


def closure_error(rig, first_mats):
    return max(
        abs(a - b)
        for bone in rig.pose.bones
        for r1, r2 in zip(first_mats[bone.name], bone.matrix, strict=True)
        for a, b in zip(r1, r2, strict=True)
    )


def check_garments_frame(scene, graph):
    """Advisory garment-vs-skin crossing counts for shorts and sports bra on the current frame."""
    body = scene.objects["body.surface.continuous-candidate"]
    skin_tree = BVHTree.FromObject(body, graph)
    out = {}
    for key, obj_name in (("shorts", "clothing.shorts.fitted"), ("sportsBra", "clothing.sports_bra.fitted")):
        garment = scene.objects.get(obj_name)
        if garment is not None:
            g_tree = BVHTree.FromObject(garment, graph)
            out[key] = len(skin_tree.overlap(g_tree))
    return out


def verify_source(scene, rig, out_dir, coaching, camera, side_camera,
                  extra_frame_check=None, quick=False, below_knee_pull=False, gender="male"):
    """Save and reopen the scene before evaluating its animated meshes."""
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    attach_muscle_aovs(scene, rig, coaching["primaryKeys"], coaching["supportingKeys"])
    configure_studio(scene, size=720, camera=camera, engine="EEVEE", samples=48)
    scene.frame_set(1)
    blend_path = out_dir / (coaching["slug"] + ".blend")
    save_source(blend_path)
    bpy.ops.wm.open_mainfile(filepath=str(blend_path))

    scene = bpy.context.scene
    rig = next(o for o in scene.objects if o.type == "ARMATURE")
    total = scene.frame_end
    closing = total + 1
    poster = coaching["posterFrame"]

    scene.frame_set(1)
    first_mats = {b.name: b.matrix.copy() for b in rig.pose.bones}
    if quick:
        step = max(1, total // 8)
        check_frames = sorted({1, poster, closing, *range(1, closing + 1, step)})
    else:
        check_frames = list(range(1, closing + 1))

    rows = []
    max_garment = {"shorts": 0, "sportsBra": 0}
    for number, frame in enumerate(check_frames, 1):
        if number % 10 == 0:
            print(f"Checking pose {number}/{len(check_frames)}", flush=True)
        scene.frame_set(frame)
        graph = bpy.context.evaluated_depsgraph_get()
        guard = inspect_contacts(scene, rig)
        if below_knee_pull:
            body_ok = (
                not guard["blockingSurfaceIntersection"]
                and not guard["arms"]["blockingArmDefect"]
                and (not guard["blockingSignedPenetration"] or guard["minimumHandThighDistanceMetres"] > 0.05)
            )
        else:
            body_ok = not guard["blockingContactDefect"]
        g_hits = check_garments_frame(scene, graph)
        for gk, gv in g_hits.items():
            max_garment[gk] = max(max_garment[gk], gv)
        row = {
            "frame": frame,
            "bodyGuardPass": body_ok,
            "handLowerBodyPairs": guard["handLowerBodyIntersectionPairs"],
            "blockingArmPairs": guard["arms"]["blockingIntersectionPairs"],
            "armDepths": {k: round(v, 5) for k, v in guard["arms"]["minimumSignedArmDepthMetres"].items()},
            "garmentCrossings": g_hits,
        }
        if extra_frame_check is not None:
            extra_ok, extra_data = extra_frame_check(scene, rig, frame)
            row["extraPass"] = extra_ok
            row["extra"] = extra_data
        else:
            row["extraPass"] = True
        row["pass"] = row["bodyGuardPass"] and row["extraPass"]
        rows.append(row)

    scene.frame_set(closing)
    c_err = closure_error(rig, first_mats)
    failed = [r["frame"] for r in rows if not r["pass"]]
    passed = c_err < 1e-5 and not failed
    report = {
        "assetId": coaching["assetId"],
        "gender": gender,
        "blendFile": blend_path.name,
        "blendSha256": digest(blend_path),
        "camera": camera,
        "sideCamera": side_camera,
        "fps": scene.render.fps,
        "exportFrames": total,
        "closureFrame": closing,
        "checkedFrames": len(check_frames),
        "closureError": c_err,
        "maxGarmentCrossings": max_garment,
        "failedFrames": failed,
        "pass": passed,
        "rows": rows,
    }
    (out_dir / "checks.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"{coaching['assetId']}[{gender}]: {len(check_frames)}/{closing} pass={passed} "
        f"failed={failed[:6]} closure={c_err:.2e} garmentMax={max_garment}",
        flush=True,
    )
    if not passed:
        for r in rows:
            if not r["pass"]:
                print("  FAIL FRAME", r["frame"], r, flush=True)
                break
        raise ValueError(f"{coaching['assetId']}[{gender}] failed checks on frames {failed}")

    return report
