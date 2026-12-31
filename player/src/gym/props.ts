// Background gym equipment placed around the room perimeter.
// Each builder creates a Group in local space (front faces +Z), positioned with x, z, and yaw.
// Everything stays outside a 2.6 m clear zone around the athlete and casts no shadows.
import * as T from 'three'

type Mats = Record<'frame' | 'rubber' | 'pad' | 'chrome' | 'stack' | 'console' | 'box', T.Material>

export function materials(): Mats {
  const std = (color: number, roughness: number, metalness = 0, env = 0.3) =>
    new T.MeshStandardMaterial({color, roughness, metalness, envMapIntensity: env})
  return {
    frame: std(0x101113, 0.45, 0.5),
    rubber: std(0x0b0b0c, 0.7),
    pad: std(0x18191c, 0.6),
    chrome: std(0xc9ccd2, 0.25, 0.9, 0.6),
    stack: std(0x55575c, 0.35, 0.8),
    console: std(0x1d2a38, 0.3, 0.2, 0.5),
    box: std(0x2a2b2e, 0.8),
  }
}

function part(g: T.Group, mat: T.Material, geo: T.BufferGeometry, pos: [number, number, number], rot: [number, number, number] = [0, 0, 0]) {
  const m = new T.Mesh(geo, mat)
  m.position.set(...pos)
  m.rotation.set(...rot)
  g.add(m)
  return m
}

const bx = (g: T.Group, mat: T.Material, s: [number, number, number], p: [number, number, number], r?: [number, number, number]) =>
  part(g, mat, new T.BoxGeometry(...s), p, r)
const cy = (g: T.Group, mat: T.Material, rad: number, h: number, p: [number, number, number], r?: [number, number, number], seg = 32) =>
  part(g, mat, new T.CylinderGeometry(rad, rad, h, seg), p, r)

function barbell(g: T.Group, m: Mats, y: number, z = 0) {
  cy(g, m.chrome, 0.014, 2.2, [0, y, z], [0, 0, Math.PI / 2], 16)
  for (const s of [-1, 1]) for (const [o, r] of [[0.78, 0.225], [0.84, 0.2]]) {
    cy(g, m.rubber, r, 0.05, [s * o, y, z], [0, 0, Math.PI / 2], 40)
  }
}

function powerRack(m: Mats) {
  const g = new T.Group()
  for (const x of [-0.6, 0.6]) for (const z of [-0.55, 0.55]) bx(g, m.frame, [0.075, 2.3, 0.075], [x, 1.15, z])
  for (const z of [-0.55, 0.55]) bx(g, m.frame, [1.28, 0.075, 0.075], [0, 2.28, z])
  for (const x of [-0.6, 0.6]) {
    bx(g, m.frame, [0.075, 0.075, 1.18], [x, 2.28, 0])
    bx(g, m.frame, [0.075, 0.06, 1.18], [x, 0.03, 0])
    bx(g, m.chrome, [0.05, 0.05, 1.1], [x, 0.62, 0])
  }
  barbell(g, m, 1.38, 0.5)
  return g
}

function adjustableBench(m: Mats) {
  const g = new T.Group()
  bx(g, m.pad, [0.3, 0.07, 0.45], [0, 0.46, 0.35])
  bx(g, m.pad, [0.3, 0.07, 0.85], [0, 0.72, -0.2], [-0.62, 0, 0])
  bx(g, m.frame, [0.06, 0.06, 1.25], [0, 0.18, 0])
  for (const z of [-0.55, 0.55]) bx(g, m.frame, [0.42, 0.05, 0.06], [0, 0.03, z])
  bx(g, m.frame, [0.06, 0.4, 0.06], [0, 0.32, 0.3])
  return g
}

function treadmill(m: Mats) {
  const g = new T.Group()
  bx(g, m.rubber, [0.75, 0.16, 1.9], [0, 0.1, 0])
  bx(g, m.pad, [0.52, 0.02, 1.6], [0, 0.19, 0.05])
  for (const x of [-0.36, 0.36]) bx(g, m.frame, [0.06, 1.15, 0.08], [x, 0.7, -0.85], [0.18, 0, 0])
  bx(g, m.frame, [0.8, 0.06, 0.06], [0, 1.2, -0.75])
  bx(g, m.console, [0.62, 0.36, 0.05], [0, 1.38, -0.82], [-0.35, 0, 0])
  return g
}

function spinBike(m: Mats) {
  const g = new T.Group()
  for (const z of [-0.45, 0.45]) bx(g, m.frame, [0.5, 0.05, 0.07], [0, 0.03, z])
  bx(g, m.frame, [0.07, 0.85, 0.07], [0, 0.45, 0.25], [-0.32, 0, 0])
  bx(g, m.frame, [0.07, 0.9, 0.07], [0, 0.5, -0.3], [0.22, 0, 0])
  cy(g, m.chrome, 0.24, 0.05, [0, 0.42, -0.42], [0, 0, Math.PI / 2], 40)
  bx(g, m.pad, [0.16, 0.06, 0.26], [0, 0.95, 0.42])
  bx(g, m.frame, [0.46, 0.04, 0.05], [0, 1.08, -0.42])
  return g
}

function rower(m: Mats) {
  const g = new T.Group()
  bx(g, m.frame, [0.1, 0.06, 2.3], [0, 0.34, 0])
  cy(g, m.frame, 0.27, 0.22, [0, 0.5, -1.05], [0, 0, Math.PI / 2], 40)
  bx(g, m.pad, [0.28, 0.06, 0.3], [0, 0.42, 0.2])
  for (const z of [-1.1, 0.95]) bx(g, m.frame, [0.5, 0.32, 0.06], [0, 0.16, z])
  return g
}

function latPulldown(m: Mats) {
  const g = new T.Group()
  bx(g, m.frame, [0.14, 2.35, 0.14], [0, 1.175, -0.6])
  bx(g, m.frame, [0.1, 0.1, 1.0], [0, 2.3, -0.15])
  bx(g, m.stack, [0.3, 0.6, 0.18], [0, 0.35, -0.45])
  bx(g, m.pad, [0.4, 0.08, 0.36], [0, 0.48, 0.3])
  bx(g, m.pad, [0.42, 0.09, 0.12], [0, 0.72, 0.18])
  bx(g, m.frame, [0.08, 0.45, 0.08], [0, 0.24, 0.3])
  cy(g, m.chrome, 0.012, 1.1, [0, 1.75, 0.3], [0, 0, Math.PI / 2], 12)
  cy(g, m.chrome, 0.004, 0.55, [0, 2.02, 0.3], undefined, 6)
  return g
}

function legPress(m: Mats) {
  const g = new T.Group()
  bx(g, m.frame, [1.0, 0.08, 2.2], [0, 0.04, 0])
  bx(g, m.frame, [0.08, 0.08, 1.9], [-0.35, 0.75, -0.25], [0.75, 0, 0])
  bx(g, m.frame, [0.08, 0.08, 1.9], [0.35, 0.75, -0.25], [0.75, 0, 0])
  bx(g, m.chrome, [0.7, 0.55, 0.05], [0, 1.05, -0.55], [0.75, 0, 0])
  bx(g, m.pad, [0.55, 0.08, 0.5], [0, 0.42, 0.6])
  bx(g, m.pad, [0.55, 0.65, 0.08], [0, 0.78, 0.92], [-0.6, 0, 0])
  for (const s of [-1, 1]) cy(g, m.rubber, 0.225, 0.05, [s * 0.45, 1.15, -0.8], [0, 0, Math.PI / 2], 40)
  return g
}

function kbShelf(m: Mats) {
  const g = new T.Group()
  for (const y of [0.32, 0.78]) bx(g, m.frame, [1.3, 0.04, 0.45], [0, y, 0])
  for (const x of [-0.63, 0.63]) bx(g, m.frame, [0.05, 1.25, 0.45], [x, 0.62, 0])
  for (const [i, x] of [-0.45, -0.15, 0.15, 0.45].entries()) {
    const s = 0.85 + i * 0.1
    part(g, m.rubber, new T.SphereGeometry(0.11 * s, 20, 12), [x, 0.45 + 0.1 * s, 0])
    part(g, m.rubber, new T.TorusGeometry(0.075 * s, 0.017 * s, 8, 20), [x, 0.57 + 0.12 * s, 0])
  }
  for (const x of [-0.3, 0.28]) part(g, m.rubber, new T.SphereGeometry(0.17, 24, 14), [x, 0.97, 0])
  return g
}

function plyoBoxes(m: Mats) {
  const g = new T.Group()
  bx(g, m.box, [0.75, 0.6, 0.6], [0, 0.3, 0])
  bx(g, m.box, [0.6, 0.5, 0.5], [0.85, 0.25, 0.1], [0, 0.3, 0])
  bx(g, m.box, [0.5, 0.3, 0.45], [0, 0.75, 0])
  return g
}

function dumbbellRack(m: Mats) {
  const g = new T.Group()
  for (const y of [0.45, 0.78]) {
    bx(g, m.frame, [1.8, 0.04, 0.34], [0, y, 0])
    for (let i = 0; i < 5; i++) for (const e of [-0.11, 0.11]) {
      cy(g, m.rubber, 0.07, 0.06, [-0.72 + i * 0.36, y + 0.09, e], [Math.PI / 2, 0, 0], 6)
    }
  }
  for (const x of [-0.88, 0.88]) bx(g, m.frame, [0.06, 0.8, 0.4], [x, 0.4, 0])
  return g
}

// [builder, x, z, yaw]: yaw turns the item's front (+Z) toward the room center.
const LAYOUT: [(m: Mats) => T.Group, number, number, number][] = [
  [powerRack, 0.9, -4.6, 0], [latPulldown, 2.9, -4.7, 0], [legPress, 3.85, -3.5, -Math.PI / 2],
  [adjustableBench, 2.3, -3.0, -0.5], [adjustableBench, -3.6, 2.7, 2.4],
  [treadmill, 3.9, 4.3, Math.PI], [treadmill, 2.8, 4.3, Math.PI], [treadmill, 1.7, 4.3, Math.PI],
  [spinBike, 4.3, -0.9, -Math.PI / 2], [spinBike, 4.3, 0.2, -Math.PI / 2], [spinBike, 4.3, 1.3, -Math.PI / 2],
  [rower, -0.2, 3.95, Math.PI / 2], [rower, -0.2, 4.75, Math.PI / 2],
  [kbShelf, -5.2, 3.5, Math.PI / 2], [plyoBoxes, 4.0, -2.0, -1.2],
  [dumbbellRack, -0.8, -5.05, 0], [dumbbellRack, 4.65, 2.55, -Math.PI / 2],
]

export function moreEquipment(group: T.Group) {
  const m = materials()
  for (const [build, x, z, yaw] of LAYOUT) {
    const item = build(m)
    item.position.set(x, 0, z)
    item.rotation.y = yaw
    group.add(item)
  }
  return LAYOUT.length
}
