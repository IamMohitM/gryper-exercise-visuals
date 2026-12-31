// Dark hex-light gym and light studio rooms.
// Coordinates are glTF (Y up). Blender (x, y, z) maps to (x, z, -y).
import * as T from 'three'
import {mergeGeometries} from 'three/addons/utils/BufferGeometryUtils.js'
import {RoomEnvironment} from 'three/addons/environments/RoomEnvironment.js'
import {NEUTRAL_BRAND, type BrandSpec} from '../config'
import {moreEquipment} from './props'
import {brandEnvironment} from './brand'

export type EnvName = 'gym' | 'studio'

function canvasTexture(w: number, h: number, draw: (g: CanvasRenderingContext2D) => void) {
  const c = document.createElement('canvas')
  c.width = w
  c.height = h
  draw(c.getContext('2d')!)
  const t = new T.CanvasTexture(c)
  t.colorSpace = T.SRGBColorSpace
  return t
}

function speckle(base = '#2a2b2e', lo = 70, span = 90) {
  const t = canvasTexture(512, 512, g => {
    g.fillStyle = base
    g.fillRect(0, 0, 512, 512)
    for (let i = 0; i < 9000; i++) {
      const v = lo + Math.random() * span
      g.fillStyle = `rgba(${v},${v},${v + 4},${0.35 + Math.random() * 0.5})`
      g.fillRect(Math.random() * 512, Math.random() * 512, 1.4, 1.4)
    }
  })
  t.wrapS = t.wrapT = T.RepeatWrapping
  t.repeat.set(14, 14)
  t.anisotropy = 8
  return t
}

function glassRoom() {
  return canvasTexture(64, 256, g => {
    const grad = g.createLinearGradient(0, 0, 0, 256)
    grad.addColorStop(0, '#9c8a73')
    grad.addColorStop(0.47, '#857560')
    grad.addColorStop(0.475, '#d8d8d8')
    grad.addColorStop(0.61, '#cfcfd0')
    grad.addColorStop(0.615, '#7a6b58')
    grad.addColorStop(1, '#5d5143')
    g.fillStyle = grad
    g.fillRect(0, 0, 64, 256)
  })
}

function hexGrid(y: number, radius = 0.58, bar = 0.04) {
  const parts: T.BufferGeometry[] = []
  for (let ci = -12; ci < 12; ci++) for (let ri = -10; ri < 10; ri++) {
    const cx = 1.5 * radius * ci - 0.6
    const cz = Math.sqrt(3) * radius * (ri + 0.5 * (((ci % 2) + 2) % 2))
    const ex = (cx + 0.6) / 5.6
    const ez = cz / 4.9
    if (ex * ex + ez * ez > 1 + 0.12 * Math.sin(ci * 1.7 + ri * 2.3)) continue
    for (let k = 0; k < 6; k++) {
      const a0 = (Math.PI / 3) * k
      const a1 = (Math.PI / 3) * (k + 1)
      const x0 = cx + radius * Math.cos(a0)
      const z0 = cz + radius * Math.sin(a0)
      const x1 = cx + radius * Math.cos(a1)
      const z1 = cz + radius * Math.sin(a1)
      const g = new T.BoxGeometry(Math.hypot(x1 - x0, z1 - z0), 0.03, bar)
      g.rotateY(-Math.atan2(z1 - z0, x1 - x0))
      g.translate((x0 + x1) / 2, y, (z0 + z1) / 2)
      parts.push(g)
    }
  }
  return new T.Mesh(mergeGeometries(parts), new T.MeshBasicMaterial({color: 0xf4f8ff, toneMapped: false}))
}

function box(group: T.Group, mat: T.Material, size: [number, number, number], pos: [number, number, number], yaw = 0) {
  const m = new T.Mesh(new T.BoxGeometry(...size), mat)
  m.position.set(...pos)
  m.rotation.y = yaw
  m.castShadow = m.receiveShadow = false
  group.add(m)
  return m
}

function cyl(group: T.Group, mat: T.Material, r: number, h: number, pos: [number, number, number], rot: [number, number, number]) {
  const m = new T.Mesh(new T.CylinderGeometry(r, r, h, 40), mat)
  m.position.set(...pos)
  m.rotation.set(...rot)
  group.add(m)
}

function props(group: T.Group) {
  const frame = new T.MeshStandardMaterial({color: 0x101113, roughness: 0.45, metalness: 0.5, envMapIntensity: 0.25})
  const rubber = new T.MeshStandardMaterial({color: 0x0b0b0c, roughness: 0.7, envMapIntensity: 0.25})
  const stack = new T.MeshStandardMaterial({color: 0x55575c, roughness: 0.35, metalness: 0.8})
  // Cable station against the north wall.
  for (const s of [-1, 1]) {
    box(group, frame, [0.12, 2.25, 0.12], [-5 + s * 0.62, 1.125, -4.95])
    box(group, stack, [0.3, 0.55, 0.16], [-5 + s * 0.62, 0.3, -4.95])
  }
  box(group, frame, [1.4, 0.12, 0.14], [-5, 2.28, -4.95])
  // Pull-up tower.
  for (const s of [-1, 1]) {
    box(group, frame, [0.08, 2.3, 0.08], [-2.4 + s * 0.42, 1.15, -4.8])
    box(group, frame, [0.08, 0.06, 1.1], [-2.4 + s * 0.42, 0.03, -4.6])
  }
  box(group, frame, [1.3, 0.07, 0.07], [-2.4, 2.3, -4.75])
  // Plate trees and benches on south and west walls.
  for (const [x, z, yaw] of [[-4.9, 4.95, 0], [-5.05, -3.3, Math.PI / 2]] as const) {
    box(group, frame, [0.07, 1.55, 0.07], [x, 0.8, z])
    for (const [y, r] of [[0.32, 0.225], [0.8, 0.225], [1.26, 0.2]]) {
      for (const s of [-1, 1]) {
        const dx = yaw ? s * 0.09 : 0
        const dz = yaw ? 0 : s * 0.09
        cyl(group, rubber, r, 0.065, [x + dx, y, z + dz], yaw ? [0, 0, Math.PI / 2] : [Math.PI / 2, 0, 0])
      }
    }
  }
  for (const [x, z, yaw] of [[-2.9, 4.25, 0.2], [-4.2, -1.5, 1.4]] as const) {
    box(group, rubber, [1.2, 0.08, 0.3], [x, 0.44, z], yaw)
    box(group, frame, [0.96, 0.06, 0.06], [x, 0.36, z], yaw)
  }
  // Dumbbell rack on the west wall.
  for (const y of [0.45, 0.78]) {
    box(group, frame, [0.34, 0.04, 1.8], [-5.15, y, 1.2])
    for (let i = 0; i < 5; i++) for (const e of [-0.11, 0.11]) {
      cyl(group, rubber, 0.07, 0.06, [-5.15 + e, y + 0.09, 0.48 + i * 0.36], [0, 0, Math.PI / 2])
    }
  }
}

function spotBeam(from: T.Vector3, to: T.Vector3, radius: number, color: number, strength: number) {
  const len = from.distanceTo(to)
  const geo = new T.CylinderGeometry(0.06, radius, len, 48, 1, true)
  geo.translate(0, -len / 2, 0)
  const mat = new T.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: T.AdditiveBlending,
    side: T.DoubleSide,
    uniforms: {uColor: {value: new T.Color(color)}, uStrength: {value: strength}},
    vertexShader: `varying float vY; varying vec3 vN; varying vec3 vV;
      void main(){ vY = -position.y; vec4 mv = modelViewMatrix * vec4(position,1.0);
      vN = normalize(normalMatrix * normal); vV = normalize(-mv.xyz); gl_Position = projectionMatrix * mv; }`,
    fragmentShader: `uniform vec3 uColor; uniform float uStrength; varying float vY; varying vec3 vN; varying vec3 vV;
      void main(){ float rim = pow(abs(dot(vN, vV)), 2.0); float fade = 1.0 - smoothstep(0.0, ${len.toFixed(2)}, vY);
      gl_FragColor = vec4(uColor * uStrength * rim * fade, 1.0); }`,
  })
  const beam = new T.Mesh(geo, mat)
  beam.position.copy(from)
  beam.lookAt(to)
  beam.rotateX(-Math.PI / 2)
  return beam
}

// One PMREM environment texture per renderer so multiple players on a page never share WebGL state.
const envMaps = new WeakMap<T.WebGLRenderer, T.Texture>()
function studioLight(renderer: T.WebGLRenderer) {
  let tex = envMaps.get(renderer)
  if (!tex) {
    const pmrem = new T.PMREMGenerator(renderer)
    const room = new RoomEnvironment()
    tex = pmrem.fromScene(room, 0.04).texture
    room.dispose()
    pmrem.dispose()
    envMaps.set(renderer, tex)
  }
  return tex
}

export function disposeStudioLight(renderer: T.WebGLRenderer) {
  const tex = envMaps.get(renderer)
  if (tex) {
    tex.dispose()
    envMaps.delete(renderer)
  }
}

function pool(radius: number, color: string, strength: number) {
  const tex = canvasTexture(256, 256, g => {
    const grad = g.createRadialGradient(128, 128, 0, 128, 128, 128)
    grad.addColorStop(0, color)
    grad.addColorStop(0.55, color + '99')
    grad.addColorStop(1, color + '00')
    g.fillStyle = grad
    g.fillRect(0, 0, 256, 256)
  })
  const m = new T.Mesh(
    new T.PlaneGeometry(radius * 2, radius * 2),
    new T.MeshBasicMaterial({
      map: tex,
      transparent: true,
      opacity: strength,
      blending: T.AdditiveBlending,
      depthWrite: false,
      toneMapped: false,
    }),
  )
  m.rotation.x = -Math.PI / 2
  m.position.y = 0.003
  return m
}

function disposeGroup(group: T.Group) {
  group.traverse(o => {
    const m = o as T.Mesh
    if (!m.isMesh) return
    m.geometry.dispose()
    for (const mat of [m.material].flat() as T.MeshBasicMaterial[]) {
      if (mat.map && !mat.map.userData.keep) mat.map.dispose()
      mat.dispose()
    }
  })
}

// Static lighting: the athlete gets even studio light (environment map plus one soft key) that
// does not change as it moves, and receives no cast shadows. One overhead light casts onto the floor.
export function buildEnvironment(
  scene: T.Scene,
  name: EnvName,
  target: T.Vector3,
  renderer: T.WebGLRenderer,
  brand: BrandSpec = NEUTRAL_BRAND,
  fontFamily = 'Space Grotesk',
  onUpdate?: () => void,
) {
  const group = new T.Group()
  const propGroup = new T.Group()
  const light = name === 'studio'
  const theme = light ? 'light' : 'dark'
  let brandGroup: T.Group | null = null

  scene.environment = studioLight(renderer)
  scene.environmentIntensity = 0.9
  const floorTarget = new T.Vector3(target.x, 0, target.z)

  scene.background = new T.Color(light ? 0xcfd0d0 : 0x070708)
  const floor = new T.Mesh(
    new T.PlaneGeometry(24, 24),
    new T.MeshStandardMaterial({
      map: light ? speckle('#a9aaac', 40, 60) : speckle(),
      roughness: 0.85,
      envMapIntensity: light ? 0.9 : 0.06,
    }),
  )
  floor.rotation.x = -Math.PI / 2
  floor.receiveShadow = true
  group.add(floor)

  const wall = new T.MeshStandardMaterial({
    color: light ? 0xd9d6d0 : 0x09090b,
    roughness: 0.9,
    envMapIntensity: light ? 0.9 : 0.04,
  })
  box(group, wall, [24, 3.45, 0.1], [0, 1.725, -5.55])
  box(group, wall, [24, 3.45, 0.1], [0, 1.725, 5.55])
  box(group, wall, [0.1, 3.45, 24], [-5.65, 1.725, 0])
  box(group, wall, [0.1, 3.45, 24], [5.05, 1.725, 0])
  box(group, new T.MeshBasicMaterial({color: light ? 0x8f9092 : 0x050506}), [24, 0.05, 24], [0, 3.47, 0])

  const room = new T.MeshBasicMaterial({map: glassRoom()})
  const mullion = new T.MeshStandardMaterial({color: 0x060607, roughness: 0.4, envMapIntensity: 0.3})
  for (const [a, b, z] of [[-6.6, -3.9, -5.49], [-3.4, -0.9, -5.49], [-6.6, -3.9, 5.49], [-3.4, -0.9, 5.49]]) {
    const p = new T.Mesh(new T.PlaneGeometry(b - a, 2.5), room)
    p.position.set((a + b) / 2, 1.3, z)
    if (z > 0) p.rotation.y = Math.PI
    group.add(p)
    for (let i = 0; i <= 3; i++) {
      box(group, mullion, [0.05, 2.55, 0.05], [a + ((b - a) * i) / 3, 1.3, z + (z > 0 ? -0.03 : 0.03)])
    }
  }
  const west = new T.Mesh(new T.PlaneGeometry(4.8, 2.5), room)
  west.position.set(-5.59, 1.3, 0)
  west.rotation.y = Math.PI / 2
  group.add(west)

  group.add(hexGrid(3.15))
  props(propGroup)
  moreEquipment(propGroup)
  group.add(propGroup)

  function setBrand(nextBrand: BrandSpec, nextFont = fontFamily) {
    if (brandGroup) {
      group.remove(brandGroup)
      disposeGroup(brandGroup)
      brandGroup = null
    }
    const created = brandEnvironment(nextBrand, theme, nextFont, onUpdate)
    if (created) {
      brandGroup = created
      group.add(created)
    }
  }
  setBrand(brand, fontFamily)

  group.add(pool(1.7, light ? '#ffffff' : '#fff1df', light ? 0.35 : 0.55))
  if (!light) group.add(spotBeam(new T.Vector3(0.45, 3.37, 0.65), floorTarget, 1.35, 0xfff1df, 0.09))
  group.add(new T.HemisphereLight(light ? 0xffffff : 0xc8d4ff, light ? 0xbdbdbd : 0x202022, light ? 0.8 : 0.12))

  const shadowFloor = new T.Mesh(
    new T.PlaneGeometry(6.8, 6.8),
    new T.ShadowMaterial({opacity: name === 'gym' ? 0.5 : 0.3}),
  )
  shadowFloor.rotation.x = -Math.PI / 2
  shadowFloor.position.y = 0.004
  shadowFloor.receiveShadow = true
  group.add(shadowFloor)

  const caster = new T.DirectionalLight(0xffffff, 0.0001)
  caster.position.copy(target).add(new T.Vector3(0.35, 5, 0.5))
  caster.target.position.copy(floorTarget)
  caster.castShadow = true
  caster.shadow.mapSize.set(2048, 2048)
  Object.assign(caster.shadow.camera, {left: -3.5, right: 3.5, top: 3.5, bottom: -3.5, near: 0.5, far: 12})
  caster.shadow.radius = 6
  caster.shadow.blurSamples = 16
  caster.shadow.bias = -0.0003
  caster.shadow.normalBias = 0.02
  caster.shadow.intensity = 1

  const key = new T.DirectionalLight(0xfff6ee, name === 'gym' ? 1.1 : 1.3)
  key.position.set(2.4, 3.2, 3.4)
  const rim = new T.DirectionalLight(0xdce8ff, name === 'gym' ? 1.4 : 0.8)
  rim.position.set(-2.4, 2.8, -2.8)
  group.add(caster, caster.target, key, rim)
  scene.add(group)

  return {
    group,
    get brand() { return brandGroup },
    setBrand,
    dispose() {
      scene.remove(group)
      scene.environment = null
      disposeGroup(group)
      brandGroup = null
    },
    // Hide equipment that gets too close to the orbiting camera so it never fills the frame.
    cull(cam: T.Vector3) {
      for (const c of propGroup.children) {
        c.visible = Math.hypot(c.position.x - cam.x, c.position.z - cam.z) > 1.7
      }
    },
  }
}
