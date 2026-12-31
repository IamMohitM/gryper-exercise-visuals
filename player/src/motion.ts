import * as T from 'three'
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js'
import {MeshoptDecoder} from 'three/addons/libs/meshopt_decoder.module.js'
import {createMaterialUniforms, prepareMesh, type MaterialUniforms} from './materials'
import {fps} from './config'

export type LoadModelOptions = {
  frames?: number
  uniforms?: MaterialUniforms
  signal?: AbortSignal
}

export type Model = {
  scene: T.Group
  animations: T.AnimationClip[]
  materials: T.MeshStandardMaterial[]
  uniforms: MaterialUniforms
  frames: number
  sample: (frame: number) => void
  midpoint: (part: 'grip' | 'feet', frame: number) => T.Vector3
  dispose: () => void
}

function decodeBase64(base64: string): ArrayBuffer {
  const raw = atob(base64)
  const bytes = new Uint8Array(raw.length)
  for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i)
  return bytes.buffer
}

async function resolveBuffer(source: string | ArrayBuffer | Uint8Array, signal?: AbortSignal): Promise<ArrayBuffer> {
  if (source instanceof ArrayBuffer) return source
  if (source instanceof Uint8Array) {
    return source.buffer.slice(source.byteOffset, source.byteOffset + source.byteLength) as ArrayBuffer
  }
  if (source.startsWith('data:')) {
    const comma = source.indexOf(',')
    return decodeBase64(source.slice(comma + 1))
  }
  const res = await fetch(source, {signal})
  if (!res.ok) throw new Error(`Could not load model (${res.status}): ${source}`)
  return res.arrayBuffer()
}

// Meshopt compression preserves vertex order, so corrective morph targets stay aligned.
export async function loadModel(
  source: string | ArrayBuffer | Uint8Array,
  options: LoadModelOptions = {},
): Promise<Model> {
  const uniforms = options.uniforms ?? createMaterialUniforms()
  const buffer = await resolveBuffer(source, options.signal)
  const gltf = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder)
  const {scene, animations} = await gltf.parseAsync(buffer, '')
  if (!animations.length) throw new Error('No animation found in GLB')

  const firstTrack = animations[0].tracks[0]
  const inferred = firstTrack ? Math.round(firstTrack.times[firstTrack.times.length - 1] * fps) : 0
  const frames = options.frames ?? inferred
  if (!frames) throw new Error('Could not determine frame count from GLB')

  const mixer = new T.AnimationMixer(scene)
  for (const sourceClip of animations) {
    const clip = sourceClip.clone()
    for (const track of clip.tracks) {
      // Source keys cover frames 1..N. Shift to zero and append frame 1 at N/fps to close the loop.
      const n = track.times.length, width = track.getValueSize()
      if (![2, frames].includes(n) || Math.abs(track.times[0] * fps - 1) > 1e-4 ||
        Math.abs(track.times[n - 1] * fps - frames) > 1e-4) {
        throw new Error(`Unexpected animation key times (expected ${frames} frames)`)
      }
      track.times = new Float32Array([...track.times.map(t => t - 1 / fps), frames / fps])
      track.values = new Float32Array([...track.values, ...track.values.slice(0, width)])
    }
    clip.duration = frames / fps
    mixer.clipAction(clip).play()
  }

  const materials = new Set<T.MeshStandardMaterial>()
  scene.traverse(obj => {
    if (obj instanceof T.Mesh) materials.add(prepareMesh(obj, uniforms))
  })

  const bone = (name: string) => scene.getObjectByName(name)
  const joints = {grip: ['handL', 'handR'].map(bone), feet: ['footL', 'footR'].map(bone)}

  function sample(frame: number) {
    mixer.setTime((frame - 1) / fps)
    scene.updateMatrixWorld(true)
  }

  // Midpoint of both hands or feet at a frame, used for Learn close-ups.
  function midpoint(part: 'grip' | 'feet', frame: number) {
    sample(frame)
    const nodes = joints[part]
    if (nodes.some(n => !n)) throw new Error(`Missing ${part} bones in model`)
    const [a, b] = nodes.map(n => n!.getWorldPosition(new T.Vector3()))
    return a.add(b).multiplyScalar(.5)
  }

  function dispose() {
    scene.traverse(obj => {
      if (obj instanceof T.Mesh) obj.geometry.dispose()
      if (obj instanceof T.SkinnedMesh) obj.skeleton.dispose()
    })
    for (const mat of materials) mat.dispose()
    mixer.uncacheRoot(scene)
  }

  return {scene, animations, materials: [...materials], uniforms, frames, sample, midpoint, dispose}
}

export function seekModel(model: Model, frame: number) {
  const clamped = Math.max(1, Math.min(model.frames + 1, frame))
  model.sample(clamped)
}
