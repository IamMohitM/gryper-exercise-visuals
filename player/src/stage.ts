import * as T from 'three'
import {OrbitControls} from 'three/addons/controls/OrbitControls.js'
import {buildEnvironment, disposeStudioLight} from './gym/env'
import {
  NEUTRAL_BRAND,
  type BrandSpec,
  type CameraFraming,
  type Step,
  type Studio,
  type View,
} from './config'
import type {Model} from './motion'

// Blender (x, y, z) maps to glTF (x, z, -y).
const toThree = (v: number[]) => new T.Vector3(v[0], v[2], -v[1])

export function createStage(canvas: HTMLCanvasElement, onUpdate?: () => void) {
  const renderer = new T.WebGLRenderer({canvas, alpha: true, antialias: true})
  renderer.setPixelRatio(Math.min(innerWidth < 680 ? 1.35 : 2, devicePixelRatio))
  renderer.shadowMap.enabled = true
  renderer.shadowMap.type = T.PCFSoftShadowMap
  renderer.toneMappingExposure = 1.15

  const world = new T.Scene()
  const camera = new T.PerspectiveCamera(34, 1, .05, 80)
  const orbit = new OrbitControls(camera, canvas)
  orbit.enablePan = false
  orbit.minDistance = 1.1
  orbit.maxDistance = 6.5
  orbit.minPolarAngle = .3
  orbit.maxPolarAngle = Math.PI / 2 - .03

  // Lighting used by Minimal and Transparent presets.
  const plainLights = new T.Group()
  const key = new T.DirectionalLight(0xfff4ea, 1.85)
  key.position.set(2.2, 5, 3)
  key.castShadow = true
  key.shadow.mapSize.set(1024, 1024)
  Object.assign(key.shadow.camera, {left: -2, right: 2, top: 2.8, bottom: -2, near: .2, far: 12})
  key.shadow.normalBias = .003
  key.shadow.bias = -.00025
  const rim = new T.DirectionalLight(0xffdbac, 2)
  rim.position.set(-3, 3, -3)
  const fill = new T.HemisphereLight(0xeef6ff, 0xf4cdb6, 1.52)
  plainLights.add(key, rim, fill)
  world.add(plainLights)

  let env: ReturnType<typeof buildEnvironment> | null = null
  let envId = ''
  let brandKey = ''
  let home = {target: new T.Vector3(0, .9, 0), distance: 4}

  function framing(camSpec: CameraFraming) {
    const target = toThree(camSpec.target)
    const cam = toThree(camSpec.position)
    const flat = Math.hypot(cam.x - target.x, cam.z - target.z)
    return {
      target,
      base: Math.atan2(cam.x - target.x, cam.z - target.z),
      lift: (cam.y - target.y) / flat,
      distance: Math.max(3.2, camSpec.ortho * 1.15 / (2 * Math.tan(T.MathUtils.degToRad(camera.fov / 2)))),
    }
  }

  // Applies a camera preset, or zooms onto hands or feet for a Learn close-up step.
  function view(name: View, camSpec: CameraFraming, step?: Step, model?: Model) {
    const f = framing(camSpec)
    const offsets: Record<View, number> = {
      diag: 0,
      front: -f.base,
      side: Math.PI / 2 - f.base,
      rear: Math.PI - f.base,
    }
    const a = f.base + offsets[name]
    home = {target: f.target, distance: f.distance}
    let target = f.target.clone()
    let distance = f.distance
    let lift = f.lift
    if (step?.focus && model) {
      target = model.midpoint(step.focus, step.start)
      distance = f.distance * (step.focus === 'feet' ? .45 : .4)
      lift = step.focus === 'feet' ? .9 : .3
    }
    const flat = distance / Math.hypot(1, lift)
    camera.position.set(target.x + Math.sin(a) * flat, target.y + lift * flat, target.z + Math.cos(a) * flat)
    orbit.target.copy(target)
    orbit.update()
  }

  // Rebuilds the room only when the studio kind or athlete framing target changes.
  function studio(
    s: Studio,
    brand: BrandSpec = NEUTRAL_BRAND,
    camSpec?: CameraFraming,
    fontFamily = 'Space Grotesk',
  ) {
    const room = s.kind === 'gym' || s.kind === 'studio'
    renderer.toneMapping = room ? T.AgXToneMapping : T.NoToneMapping
    plainLights.visible = !room
    if (!room) {
      world.background = s.kind === 'minimal' ? new T.Color('#f4f5f6') : null
    }
    const target = camSpec ? framing(camSpec).target : home.target
    const id = room ? s.kind + target.toArray().join() : s.kind
    const nextBrandKey = `${brand.id}:${fontFamily}:${brand.show.walls}:${brand.show.floor}`
    if (envId !== id) {
      env?.dispose()
      env = room ? buildEnvironment(world, s.kind, target, renderer, brand, fontFamily, onUpdate) : null
      envId = id
      brandKey = nextBrandKey
    } else if (env && brandKey !== nextBrandKey) {
      env.setBrand(brand, fontFamily)
      brandKey = nextBrandKey
    }
  }

  function resize(width = canvas.clientWidth, height = canvas.clientHeight) {
    if (!width || !height) return
    renderer.setSize(width, height, false)
    camera.aspect = width / height
    camera.updateProjectionMatrix()
  }

  function draw() {
    env?.cull(camera.position)
    renderer.render(world, camera)
  }

  function dispose() {
    env?.dispose()
    env = null
    disposeStudioLight(renderer)
    orbit.dispose()
    renderer.dispose()
  }

  return {
    renderer,
    world,
    camera,
    orbit,
    resize,
    view,
    studio,
    draw,
    dispose,
    get env() { return env },
    get home() { return home },
  }
}

export type Stage = ReturnType<typeof createStage>
