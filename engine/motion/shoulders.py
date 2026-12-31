"""Source-length clavicle/shoulder chains with optional scapulohumeral elevation."""
import json
import math

from mathutils import Matrix, Vector

ELEVATION_START_DEG = 50.0
ELEVATION_END_DEG = 175.0
MAX_CLAVICLE_ELEVATION_DEG = 28.0
MAX_SCAPULA_EXTRA_DEG = 23.0
MAX_SCAPULAR_POSTERIOR_TILT_DEG = 13.0
MAX_OVERHEAD_RETRACTION_RAD = 0.06


def source(native):
    return {f'{name}.{side}': native[f'{name}.{side}']
            for side in 'LR' for name in ('clavicle', 'shoulder01')}


def _smoothstep(x):
    t = max(0.0, min(1.0, x))
    return t * t * (3.0 - 2.0 * t)


def elevation_for_angle_deg(arm_elevation_deg):
    """Smooth scapulohumeral elevation fraction [0, 1] from arm elevation angle (0=down, 180=up)."""
    return _smoothstep((arm_elevation_deg - ELEVATION_START_DEG) / (ELEVATION_END_DEG - ELEVATION_START_DEG))


def elevation_from_arm_dir(arm_dir, torso_up=Vector((0.0, 0.0, 1.0))):
    """Scapulohumeral elevation fraction [0, 1] for an upper-arm direction vector."""
    down = -Vector(torso_up).normalized()
    cos_a = max(-1.0, min(1.0, Vector(arm_dir).normalized().dot(down)))
    return elevation_for_angle_deg(math.degrees(math.acos(cos_a)))


def targets(native, rest_hip, hip, hinge, protraction, elevation=0.0):
    """Compute clavicle & shoulder01 segments/joints/rotations.

    `elevation`: float or {'L': frac, 'R': frac} in [0, 1] driving scapulohumeral upward rotation
    + posterior tilt (clavicle lifts up to 23 deg + shoulder01 adds 20 deg upward + 26 deg posterior tilt).
    Default 0.0 preserves legacy behavior bit-for-bit.
    """
    rotation = Matrix.Rotation(hinge, 3, 'X')
    segments, joints, rotations = {}, {}, {}
    for side, sign in [('L', 1), ('R', -1)]:
        elev = float(elevation[side]) if isinstance(elevation, dict) else float(elevation)
        elev = max(0.0, min(1.0, elev))
        clav_elev = math.radians(MAX_CLAVICLE_ELEVATION_DEG) * elev
        scap_extra = math.radians(MAX_SCAPULA_EXTRA_DEG) * elev
        scap_tilt = math.radians(MAX_SCAPULAR_POSTERIOR_TILT_DEG) * elev
        eff_protraction = protraction - MAX_OVERHEAD_RETRACTION_RAD * elev

        a, b = map(Vector, native[f'clavicle.{side}'])
        start = hip + rotation @ (a - rest_hip)
        # Rotate +X (L) toward +Z with -Y rotation; -X (R) toward +Z with +Y rotation.
        clav_local = Matrix.Rotation(-sign * eff_protraction, 3, 'Z') @ Matrix.Rotation(-sign * clav_elev, 3, 'Y')
        tail = start + rotation @ clav_local @ (b - a)
        segments[f'clavicle.{side}'] = (start, tail)
        rotations[f'clavicle.{side}'] = rotation @ clav_local

        a, b = map(Vector, native[f'shoulder01.{side}'])
        scap_local = clav_local @ Matrix.Rotation(-sign * scap_extra, 3, 'Y')
        tilt_rot = Matrix.Rotation(-scap_tilt, 3, 'X') if scap_tilt > 1e-6 else Matrix.Identity(3)
        scap_rot = rotation @ tilt_rot @ scap_local
        end = tail + scap_rot @ (b - a)
        segments[f'shoulder01.{side}'] = (tail, end)
        rotations[f'shoulder01.{side}'] = scap_rot
        joints[f'shoulder.{side}'] = end
    return segments, joints, rotations


def stored(rig):
    return json.loads(rig['sourceShoulders'])
