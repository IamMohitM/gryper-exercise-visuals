"""Shared mesh measurements, mirrored arm coordinates and skin weight utilities."""
import hashlib

import numpy as np


def trapezoid(x, edges):
    """0 outside [a, d], 1 on [b, c], cosine ramps between."""
    a, b, c, d = edges
    ramp = np.minimum(np.clip((x-a)/max(b-a, 1e-9), 0, 1), np.clip((d-x)/max(d-c, 1e-9), 0, 1))
    return .5-.5*np.cos(np.pi*ramp)


def smoothstep(x, edges):
    s = np.clip((x-edges[0])/max(edges[1]-edges[0], 1e-9), 0, 1)
    return s*s*(3-2*s)


def weight_table(body):
    names = [group.name for group in body.vertex_groups]
    table = np.zeros((len(body.data.vertices), len(names)))
    for vertex in body.data.vertices:
        for group in vertex.groups:
            table[vertex.index, group.group] = group.weight
    return names, table


def arm_coordinates(rig, rest, side):
    """Rest cylindrical coordinates about one upper-arm bone and the world outward radial."""
    bone = rig.data.bones[f"upper_arm.{side}"]
    matrix = np.array(rig.matrix_world@bone.matrix_local)
    rotation, head = matrix[:3, :3]/np.linalg.norm(matrix[:3, :3], axis=0), matrix[:3, 3]
    local = (rest-head)@rotation
    radial = local*np.array([1.0, 0, 1.0])
    radius = np.linalg.norm(radial, axis=1)
    anterior = rotation.T@np.array([0, -1.0, 0])
    anterior[1] = 0
    anterior /= np.linalg.norm(anterior)
    lateral = rotation.T@np.array([np.sign(head[0]), 0, 0])
    lateral[1] = 0
    lateral -= anterior*(lateral@anterior)
    lateral /= np.linalg.norm(lateral)
    return {"t": local[:, 1]/bone.length, "radius": radius,
            "angle": np.degrees(np.arctan2(local@lateral, local@anterior)),
            "outward": (radial/np.maximum(radius, 1e-9)[:, None])@rotation.T}


def contour_amount(coordinates, gate, contour):
    amount = np.zeros(len(gate))
    for lobe in contour["lobes"]:
        amount += (lobe["amplitudeMetres"]*trapezoid(coordinates["t"], lobe["axialWindow"])
                   * trapezoid(coordinates["angle"], lobe["angularWindowDegrees"]))
    return amount*gate


def release_fraction(coordinates, gate, release):
    return (release["spineStrength"]*smoothstep(coordinates["t"], release["axialRamp"])
            * trapezoid(coordinates["angle"], release["angularWindowDegrees"])*gate)


def mirror_error(rest, values):
    """Largest left/right difference of a per-vertex scalar on mirrored rest positions."""
    lookup = {tuple(np.round(p*np.array([-1, 1, 1]), 5)): i for i, p in enumerate(rest)}
    worst, unmatched = 0.0, 0
    for index in np.flatnonzero((np.abs(values) > 0) & (rest[:, 0] > 0)):
        partner = lookup.get(tuple(np.round(rest[index], 5)))
        if partner is None:
            unmatched += 1
        else:
            worst = max(worst, abs(float(values[index]-values[partner])))
    return worst, unmatched


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array, np.float32).tobytes()).hexdigest()
