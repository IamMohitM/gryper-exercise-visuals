import {
  fps, joinUrl, NEUTRAL_BRAND, resolveExerciseId, resolveStudio,
  type BrandSpec, type ExerciseEntry, type Profile, type View,
} from './config'
import {ensureBrandFont} from './gym/brand'
import {fetchBrand, fetchLibraryIndex} from './library'
import {applyLook, createMaterialUniforms, setMuscleColors} from './materials'
import {loadModel, type Model} from './motion'
import {createStage, type Stage} from './stage'

const SHEET = `
:host{display:block;position:relative;width:100%;aspect-ratio:4/3;overflow:hidden}
canvas{display:block;width:100%;height:100%}
.status{position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);padding:8px 12px;border-radius:8px;
  background:rgba(16,22,29,.78);color:#fff;font:600 13px/1.3 -apple-system,BlinkMacSystemFont,sans-serif;
  text-align:center;max-width:85%;pointer-events:none}
.status[hidden]{display:none}
`

const boolAttr = (el: HTMLElement, name: string) =>
  el.hasAttribute(name) && !['false', '0'].includes(el.getAttribute(name) ?? '')

const prefersReducedMotion = () =>
  typeof matchMedia !== 'undefined' && matchMedia('(prefers-reduced-motion: reduce)').matches

export class ExercisePlayerElement extends HTMLElement {
  static observedAttributes = [
    'exercise', 'athlete', 'studio', 'view', 'muscles', 'autoplay', 'library', 'brand', 'brands', 'speed',
  ]

  private canvas: HTMLCanvasElement
  private statusEl: HTMLDivElement
  private stage: Stage | null = null
  private uniforms = createMaterialUniforms()
  private model: Model | null = null
  private currentItem: ExerciseEntry | null = null
  private currentBrand: BrandSpec = NEUTRAL_BRAND
  private brandFont = 'Space Grotesk'

  private rafId = 0
  private resizeObserver: ResizeObserver | null = null
  private intersectionObserver: IntersectionObserver | null = null
  private abortController: AbortController | null = null
  private loadSerial = 0
  private connected = false
  private visible = true
  private pageVisible = true
  private isPlaying = false
  private currentFrame = 1
  private lastEmittedFrame = 0
  private lastTick = 0
  private dirty = true

  private onVisibilityChange = () => {
    this.pageVisible = !document.hidden
    this.lastTick = 0
  }

  constructor() {
    super()
    const shadow = this.attachShadow({mode: 'open'})
    const style = document.createElement('style')
    style.textContent = SHEET
    this.canvas = document.createElement('canvas')
    this.canvas.setAttribute('aria-label', 'Interactive 3D exercise player. Drag to orbit and scroll to zoom.')
    this.statusEl = document.createElement('div')
    this.statusEl.className = 'status'
    this.statusEl.setAttribute('role', 'status')
    this.statusEl.hidden = true
    shadow.append(style, this.canvas, this.statusEl)
  }

  get exercise(): string { return this.getAttribute('exercise') ?? '' }
  set exercise(v: string) { this.setAttribute('exercise', v) }
  get athlete(): Profile { return this.getAttribute('athlete') === 'female' ? 'female' : 'male' }
  set athlete(v: Profile) { this.setAttribute('athlete', v) }
  get studio(): string { return this.getAttribute('studio') ?? 'dark' }
  set studio(v: string) { this.setAttribute('studio', v) }
  get view(): View {
    const v = this.getAttribute('view')
    return v === 'front' || v === 'side' || v === 'rear' ? v : 'diag'
  }
  set view(v: View) { this.setAttribute('view', v) }
  get muscles(): boolean { return boolAttr(this, 'muscles') }
  set muscles(v: boolean) { v ? this.setAttribute('muscles', '') : this.removeAttribute('muscles') }
  get autoplay(): boolean { return boolAttr(this, 'autoplay') }
  set autoplay(v: boolean) { v ? this.setAttribute('autoplay', '') : this.removeAttribute('autoplay') }
  get library(): string { return this.getAttribute('library') ?? '/library/' }
  set library(v: string) { this.setAttribute('library', v) }
  get brand(): string { return this.getAttribute('brand') ?? 'neutral' }
  set brand(v: string) { this.setAttribute('brand', v) }
  get speed(): number {
    const n = Number(this.getAttribute('speed'))
    return Number.isFinite(n) && n > 0 ? n : 1
  }
  set speed(v: number) { this.setAttribute('speed', String(v)) }
  get playing(): boolean { return this.isPlaying }
  get frame(): number { return this.currentFrame }
  get frames(): number { return this.model?.frames ?? 0 }

  play() { this.isPlaying = true; this.lastTick = 0 }
  pause() { this.isPlaying = false; this.lastTick = 0 }
  seek(frame: number) {
    if (!this.model) return
    this.currentFrame = Math.max(1, Math.min(this.model.frames, frame))
    this.dirty = true
    this.drawFrame(true)
  }

  connectedCallback() {
    if (this.connected) return
    this.connected = true
    this.pageVisible = !document.hidden
    this.visible = true
    this.uniforms = createMaterialUniforms()
    setMuscleColors(this.uniforms, {enabled: this.muscles})

    try {
      this.stage = createStage(this.canvas, () => { this.dirty = true })
      this.stage.orbit.addEventListener('change', () => { this.dirty = true })
    } catch (error) {
      this.reportError('Could not initialize WebGL', error)
      return
    }

    this.resizeObserver = new ResizeObserver(() => {
      this.stage?.resize(this.clientWidth, this.clientHeight)
      this.dirty = true
    })
    this.resizeObserver.observe(this)

    if (typeof IntersectionObserver !== 'undefined') {
      this.intersectionObserver = new IntersectionObserver(entries => {
        this.visible = entries.some(e => e.isIntersecting)
        this.lastTick = 0
      }, {threshold: 0.01})
      this.intersectionObserver.observe(this)
    }

    document.addEventListener('visibilitychange', this.onVisibilityChange)
    this.isPlaying = this.autoplay && !prefersReducedMotion()
    this.stage.resize(this.clientWidth, this.clientHeight)
    this.rafId = requestAnimationFrame(this.tick)
    void this.syncBrand()
    if (this.exercise) void this.reloadModel()
  }

  disconnectedCallback() {
    this.connected = false
    cancelAnimationFrame(this.rafId)
    this.rafId = 0
    this.abortController?.abort()
    this.abortController = null
    this.resizeObserver?.disconnect()
    this.resizeObserver = null
    this.intersectionObserver?.disconnect()
    this.intersectionObserver = null
    document.removeEventListener('visibilitychange', this.onVisibilityChange)

    if (this.model) {
      this.stage?.world.remove(this.model.scene)
      this.model.dispose()
      this.model = null
    }
    this.stage?.dispose()
    this.stage = null
    this.currentItem = null
  }

  attributeChangedCallback(name: string, prev: string | null, next: string | null) {
    if (!this.connected || prev === next) return
    if (name === 'exercise' || name === 'athlete' || name === 'library') void this.reloadModel()
    else if (name === 'muscles') { setMuscleColors(this.uniforms, {enabled: this.muscles}); this.dirty = true }
    else if (name === 'studio') this.applyVisualStyle()
    else if (name === 'brand' || name === 'brands') void this.syncBrand()
    else if (name === 'view') this.applyCameraView()
    else if (name === 'autoplay') { this.isPlaying = this.autoplay && !prefersReducedMotion(); this.lastTick = 0 }
  }

  private brandsBaseUrl(): string {
    const attr = this.getAttribute('brands')
    if (attr) return attr
    try { return new URL('../brands/', new URL(this.library, location.href)).href }
    catch { return '/brands/' }
  }

  private async syncBrand() {
    try {
      this.currentBrand = await fetchBrand(this.brand, this.brandsBaseUrl())
      this.brandFont = await ensureBrandFont(this.currentBrand)
      if (this.connected) this.applyVisualStyle()
    } catch (error) {
      this.reportError('Could not load brand', error)
    }
  }

  private async reloadModel() {
    if (!this.stage || !this.exercise) return
    const token = ++this.loadSerial
    this.abortController?.abort()
    const controller = new AbortController()
    this.abortController = controller
    this.statusEl.textContent = 'Loading exercise...'
    this.statusEl.hidden = false

    try {
      const index = await fetchLibraryIndex(this.library, controller.signal)
      const id = resolveExerciseId(index, this.exercise)
      if (!id) throw new Error(`Unknown exercise: ${this.exercise}`)
      const item = index.exercises[id]
      const athleteKey = this.athlete
      const athlete = item.athletes[athleteKey] ?? item.athletes.male ?? item.athletes.female
      if (!athlete?.model?.file) throw new Error(`Model not available for ${item.slug}`)

      const next = await loadModel(joinUrl(this.library, athlete.model.file), {
        frames: item.frames,
        uniforms: this.uniforms,
        signal: controller.signal,
      })
      if (!this.connected || token !== this.loadSerial) { next.dispose(); return }

      if (this.model) {
        this.stage.world.remove(this.model.scene)
        this.model.dispose()
      }
      this.model = next
      this.currentItem = item
      this.currentFrame = 1
      this.lastEmittedFrame = 0
      this.lastTick = 0
      this.stage.world.add(next.scene)
      this.stage.resize(this.clientWidth, this.clientHeight)
      this.applyCameraView()
      this.applyVisualStyle()
      this.statusEl.hidden = true
      this.drawFrame(true)

      this.dispatchEvent(new CustomEvent('ready', {
        bubbles: true, composed: true,
        detail: {id, slug: item.slug, athlete: athleteKey, frames: next.frames},
      }))
    } catch (error) {
      if ((error as Error)?.name === 'AbortError' || !this.connected || token !== this.loadSerial) return
      this.reportError('Could not load exercise', error)
    }
  }

  private currentCamera() {
    if (!this.currentItem) return undefined
    const entry = this.currentItem.athletes[this.athlete] ?? this.currentItem.athletes.male ?? this.currentItem.athletes.female
    return entry?.camera
  }

  private applyCameraView() {
    const cam = this.currentCamera()
    if (!this.stage || !cam) return
    this.stage.view(this.view, cam)
    this.dirty = true
  }

  private applyVisualStyle() {
    if (!this.stage) return
    const studio = resolveStudio(this.studio)
    setMuscleColors(this.uniforms, {enabled: this.muscles})
    this.stage.studio(studio, this.currentBrand, this.currentCamera(), this.brandFont)
    if (this.model) applyLook(this.model.materials, this.uniforms, studio, this.currentBrand)
    this.dirty = true
  }

  private drawFrame(forceEmit = false) {
    if (!this.stage || !this.model) return
    this.model.sample(this.currentFrame)
    this.stage.draw()
    this.dirty = false
    const whole = Math.floor(this.currentFrame)
    if (forceEmit || whole !== this.lastEmittedFrame) {
      this.lastEmittedFrame = whole
      this.dispatchEvent(new CustomEvent('frame', {
        bubbles: true, composed: true,
        detail: {frame: whole, frames: this.model.frames},
      }))
    }
  }

  private tick = (now: number) => {
    if (!this.connected) return
    if (this.isPlaying && this.visible && this.pageVisible && this.model) {
      if (this.lastTick) {
        const total = this.model.frames
        this.currentFrame += (now - this.lastTick) * fps * this.speed / 1000
        this.currentFrame = 1 + ((this.currentFrame - 1) % total + total) % total
        this.dirty = true
      }
      this.lastTick = now
    } else {
      this.lastTick = 0
    }
    if (this.dirty && this.visible && this.pageVisible) this.drawFrame(false)
    this.rafId = requestAnimationFrame(this.tick)
  }

  private reportError(prefix: string, error: unknown) {
    const message = error instanceof Error ? error.message : String(error)
    this.statusEl.textContent = `${prefix}: ${message}`
    this.statusEl.hidden = false
    this.dispatchEvent(new CustomEvent('error', {
      bubbles: true, composed: true,
      detail: {message, error},
    }))
  }
}

export function registerExercisePlayer(tagName = 'exercise-player') {
  if (typeof customElements !== 'undefined' && !customElements.get(tagName)) {
    customElements.define(tagName, ExercisePlayerElement)
  }
}

registerExercisePlayer()
