export const profiles = ['male', 'female'] as const
export type Profile = typeof profiles[number]

export const studios = [
  {id: 'dark', name: 'Dark gym', kind: 'gym', dark: true},
  {id: 'light', name: 'Light studio', kind: 'studio', dark: false},
  {id: 'minimal', name: 'Minimal', kind: 'minimal', dark: false},
  {id: 'transparent', name: 'Transparent', kind: 'transparent', dark: false},
] as const
export type Studio = typeof studios[number]
export type StudioId = Studio['id']
export type StudioKind = Studio['kind']

export type View = 'diag' | 'front' | 'side' | 'rear'
export const views: Record<View, string> = {
  diag: 'Diagonal',
  front: 'Front',
  side: 'Side',
  rear: 'Rear',
}

export const fps = 24

export type Step = {
  title: string
  cue: string
  start: number
  end: number
  view: View
  focus?: 'grip' | 'feet'
}

// Camera coordinates are Blender space (Z up).
export type CameraFraming = {
  target: number[]
  position: number[]
  ortho: number
}

export type AthleteEntry = {
  model: {file: string, bytes: number, sha256?: string}
  posters?: {dark?: string, light?: string}
  loops?: Record<string, string>
  camera: CameraFraming
  sourceBlendSha256?: string
}

export type ExerciseEntry = {
  slug: string
  name: string
  category?: string
  equipment: string
  status?: 'reviewed' | 'draft'
  frames: number
  muscles: {primary: string[], supporting: string[], detail?: string}
  tempo?: {
    label?: string
    fps?: number
    frames?: number
    turnFrame?: number
    phases?: {name: string, start: number, end: number}[]
  }
  focus: {frame: number, label: string}
  cues?: string[]
  learn: Step[]
  athletes: Partial<Record<Profile, AthleteEntry>>
}

export type LibraryIndex = {
  schemaVersion: number
  version: string
  fps: number
  brand: string
  exercises: Record<string, ExerciseEntry>
}

export type BrandShape = {
  x: number
  y: number
  w: number
  h: number
  r?: number
  color: 'accent' | 'accentSoft' | 'ink'
}

export type BrandColors = {
  accent: string
  accentSoft: string
  ink: string
}

export type BrandSpec = {
  id: string
  schemaVersion?: number
  name: string
  wordmark: string | null
  mark: {viewBox: [number, number], shapes: BrandShape[]} | null
  font: string | null
  colors: {dark: BrandColors, light: BrandColors, equipment?: BrandColors}
  show: {equipment: boolean, walls: boolean, floor: boolean}
  wallLogo?: {dark?: string | null, light?: string | null} | null
  garments: {shorts: string | null, top: string | null, plates: string | null}
  baseUrl?: string
}

export const NEUTRAL_BRAND: BrandSpec = {
  id: 'neutral',
  schemaVersion: 1,
  name: 'Neutral',
  wordmark: null,
  mark: null,
  font: null,
  colors: {
    dark: {accent: '#5b8def', accentSoft: '#9abbf7', ink: '#f5f3ef'},
    light: {accent: '#006ca5', accentSoft: '#5ca4d0', ink: '#1c1a16'},
  },
  show: {equipment: false, walls: false, floor: false},
  wallLogo: null,
  garments: {shorts: null, top: null, plates: null},
}

export function resolveStudio(value: string | null | undefined): Studio {
  const key = (value ?? 'dark').trim().toLowerCase()
  return studios.find(s => s.id === key || s.kind === key) ?? studios[0]
}

export function resolveExerciseId(index: LibraryIndex, ref: string): string | undefined {
  if (index.exercises[ref]) return ref
  const clean = ref.trim().toLowerCase()
  for (const [id, item] of Object.entries(index.exercises)) {
    if (id.toLowerCase() === clean || item.slug.toLowerCase() === clean) return id
  }
  return undefined
}

export function joinUrl(base: string, path: string): string {
  if (/^(?:https?:|data:|blob:|\/)/.test(path)) return path
  const prefix = base.endsWith('/') ? base : base + '/'
  return prefix + path.replace(/^\.?\//, '')
}
