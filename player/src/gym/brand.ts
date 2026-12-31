// Brand signage for gym and studio rooms, driven entirely by brand.json.
// Neutral brands (show.walls and show.floor both false) add no nodes, signs, glow, or floor text.
import * as T from 'three'
import {joinUrl, type BrandColors, type BrandSpec} from '../config'

type Theme = 'dark' | 'light'

const loadedFonts = new Map<string, Promise<string>>()
const textureCache = new Map<string, T.Texture>()

export function loadBrandFont(family: string, url: string, weight = '700'): Promise<string> {
  const key = `${family}:${weight}:${url}`
  const existing = loadedFonts.get(key)
  if (existing) return existing
  const job = (async () => {
    try {
      if (typeof FontFace === 'undefined' || typeof document === 'undefined') return family
      const face = await new FontFace(family, `url(${url})`, {weight}).load()
      document.fonts.add(face)
    } catch {
      // Fall back to system sans-serif if the font file is unavailable.
    }
    return family
  })()
  loadedFonts.set(key, job)
  return job
}

export async function ensureBrandFont(brand: BrandSpec, fallbackFontUrl?: string): Promise<string> {
  if (brand.font && brand.baseUrl) {
    const family = `BrandFont-${brand.id}`
    return loadBrandFont(family, joinUrl(brand.baseUrl, brand.font), '700')
  }
  if (fallbackFontUrl) {
    return loadBrandFont('Space Grotesk', fallbackFontUrl, '700')
  }
  return 'Space Grotesk'
}

function drawMark(
  g: CanvasRenderingContext2D,
  mark: NonNullable<BrandSpec['mark']>,
  x: number,
  y: number,
  scale: number,
  colors: BrandColors,
) {
  for (const shape of mark.shapes) {
    g.fillStyle = colors[shape.color] ?? colors.accent
    g.beginPath()
    g.roundRect(
      x + shape.x * scale,
      y + shape.y * scale,
      shape.w * scale,
      shape.h * scale,
      (shape.r ?? 0) * scale,
    )
    g.fill()
  }
}

export function logoTexture(
  brand: BrandSpec,
  theme: Theme,
  fontFamily = 'Space Grotesk',
  onUpdate?: () => void,
): T.Texture | null {
  const logoFile = brand.wallLogo?.[theme]
  if (logoFile && brand.baseUrl) {
    const url = joinUrl(brand.baseUrl, logoFile)
    const key = `img:${url}`
    const cached = textureCache.get(key)
    if (cached) return cached
    const tex = new T.TextureLoader().load(url, () => onUpdate?.())
    tex.colorSpace = T.SRGBColorSpace
    tex.anisotropy = 8
    tex.userData.keep = true
    textureCache.set(key, tex)
    return tex
  }
  if (!brand.mark && !brand.wordmark) return null

  const key = `canvas:${brand.id}:${theme}:${fontFamily}`
  const cached = textureCache.get(key)
  if (cached) return cached

  const colors = brand.colors[theme]
  const canvas = document.createElement('canvas')
  canvas.width = 2048
  canvas.height = 512
  const g = canvas.getContext('2d')!

  const mark = brand.mark
  const wordmark = brand.wordmark
  let size = 230
  let markScale = mark ? 300 / mark.viewBox[1] : 0
  let markW = mark ? mark.viewBox[0] * markScale : 0
  let gap = mark && wordmark ? 70 : 0

  const setFont = (px: number) => {
    g.font = `700 ${px}px "${fontFamily}", -apple-system, BlinkMacSystemFont, sans-serif`
    ;(g as CanvasRenderingContext2D & {letterSpacing: string}).letterSpacing = `${px * 0.2}px`
  }

  let textW = 0
  if (wordmark) {
    setFont(size)
    textW = g.measureText(wordmark).width
  }
  const total = markW + gap + textW
  if (total > 1920) {
    const ratio = 1920 / total
    size *= ratio
    markScale *= ratio
    markW *= ratio
    gap *= ratio
    if (wordmark) {
      setFont(size)
      textW = g.measureText(wordmark).width
    }
  }

  const x0 = (2048 - (markW + gap + textW)) / 2
  if (mark) {
    const markH = mark.viewBox[1] * markScale
    drawMark(g, mark, x0, 256 - markH / 2, markScale, colors)
  }
  if (wordmark) {
    g.fillStyle = colors.ink
    g.textBaseline = 'middle'
    g.fillText(wordmark, x0 + markW + gap, 262)
  }

  const tex = new T.CanvasTexture(canvas)
  tex.colorSpace = T.SRGBColorSpace
  tex.anisotropy = 8
  tex.userData.keep = true
  textureCache.set(key, tex)
  return tex
}

function halo(color: string) {
  const canvas = document.createElement('canvas')
  canvas.width = 512
  canvas.height = 128
  const g = canvas.getContext('2d')!
  const grad = g.createRadialGradient(256, 64, 0, 256, 64, 256)
  grad.addColorStop(0, color + '55')
  grad.addColorStop(1, color + '00')
  g.setTransform(1, 0, 0, 0.25, 0, 48)
  g.fillStyle = grad
  g.fillRect(0, -256, 512, 512)
  const tex = new T.CanvasTexture(canvas)
  tex.colorSpace = T.SRGBColorSpace
  return tex
}

// Wall sign coordinates [x, y, z, yaw, width] on north, south, east, and west walls.
const SIGNS: [number, number, number, number, number][] = [
  [0.5, 2.68, -5.48, 0, 2.6],
  [2.8, 2.45, 5.48, Math.PI, 2.4],
  [4.98, 2.3, 0.2, -Math.PI / 2, 2.4],
  [-5.58, 2.98, 0, Math.PI / 2, 2.2],
]

// Returns null when the brand shows nothing so neutral scenes contain no empty brand nodes.
export function brandEnvironment(
  brand: BrandSpec,
  theme: Theme,
  fontFamily = 'Space Grotesk',
  onUpdate?: () => void,
): T.Group | null {
  if (!brand.show.walls && !brand.show.floor) return null
  const tex = logoTexture(brand, theme, fontFamily, onUpdate)
  if (!tex) return null

  const group = new T.Group()
  group.name = 'brand.environment'

  if (brand.show.walls) {
    const glowTex = theme === 'dark' ? halo(brand.colors.dark.accent) : null
    for (const [x, y, z, yaw, w] of SIGNS) {
      const sign = new T.Mesh(
        new T.PlaneGeometry(w, w / 4),
        new T.MeshBasicMaterial({map: tex, transparent: true, toneMapped: false, depthWrite: false}),
      )
      sign.position.set(x, y, z)
      sign.rotation.y = yaw
      group.add(sign)
      if (glowTex) {
        const glow = new T.Mesh(
          new T.PlaneGeometry(w * 1.5, w * 0.6),
          new T.MeshBasicMaterial({
            map: glowTex,
            transparent: true,
            blending: T.AdditiveBlending,
            depthWrite: false,
            toneMapped: false,
          }),
        )
        glow.position.copy(sign.position)
        glow.rotation.y = yaw
        glow.renderOrder = -1
        group.add(glow)
      }
    }
  }

  if (brand.show.floor) {
    const word = new T.Mesh(
      new T.PlaneGeometry(1.5, 0.375),
      new T.MeshBasicMaterial({
        map: tex,
        transparent: true,
        opacity: theme === 'dark' ? 0.32 : 0.22,
        depthWrite: false,
        toneMapped: false,
      }),
    )
    // Placed in front of the athlete, outside the exercise footprint, facing the default view.
    word.rotation.set(-Math.PI / 2, 0, 0)
    word.rotateOnWorldAxis(new T.Vector3(0, 1, 0), 0.6)
    word.position.set(0.55, 0.006, 0.98)
    group.add(word)
  }

  return group
}
