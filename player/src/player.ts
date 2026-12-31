import {
  fps, joinUrl, NEUTRAL_BRAND, resolveStudio, studios, views,
  type BrandSpec, type LibraryIndex, type Profile, type Studio, type View,
} from './config'
import {ensureBrandFont} from './gym/brand'
import {fetchBrand} from './library'
import {applyLook, createMaterialUniforms, setMuscleColors} from './materials'
import {loadModel, type Model} from './motion'
import {createStage, type Stage} from './stage'

export type PlayerOptions = {
  index: LibraryIndex
  sortedIds: string[]
  brands: Map<string, BrandSpec>
  initialBrand: BrandSpec
  libraryUrl: string
  brandsUrl: string
  fallbackFontUrl: string
  embeddedModels?: Record<string, string>
  qaEnabled: boolean
  initialStudioParam?: string | null
  darkQuery: MediaQueryList
  onBack: () => void
  onThemeChange: (dark: boolean, brand: BrandSpec) => void
  onError: (error: unknown) => void
}

const get = <T extends HTMLElement = HTMLButtonElement>(id: string) => document.getElementById(id) as T
const reducedMotionQuery = matchMedia('(prefers-reduced-motion: reduce)')

function fillSelect<T extends string>(el: HTMLSelectElement, choices: Record<T, string>, change: (v: T) => void) {
  el.replaceChildren()
  for (const value in choices) el.add(new Option(choices[value], value))
  el.onchange = () => change(el.value as T)
}

function makeGroup<T extends string>(key: string, choices: Record<T, string>, change: (v: T) => void) {
  const host = get(key)
  host.replaceChildren()
  for (const value in choices) {
    const button = document.createElement('button')
    button.type = 'button'
    button.textContent = choices[value]
    button.dataset.value = value
    button.onclick = () => change(value)
    host.append(button)
  }
}

function mark(key: string, value: string) {
  for (const button of get(key).children as HTMLCollectionOf<HTMLElement>) {
    button.setAttribute('aria-pressed', String(button.dataset.value === value))
  }
}

export function createPlayer(opts: PlayerOptions) {
  const status = get('status')
  const exerciseSelect = get<HTMLSelectElement>('exercise')
  const studioSelect = get<HTMLSelectElement>('studio')
  const brandSelect = get<HTMLSelectElement>('brand')
  const musclesCheck = get<HTMLInputElement>('muscles')
  const seek = get<HTMLInputElement>('seek')
  const speed = get<HTMLSelectElement>('speed')
  const stepField = get<HTMLSelectElement>('step')
  const frameOut = get<HTMLOutputElement>('frame-out')
  const canvas = document.querySelector<HTMLCanvasElement>('#live canvas')!

  const uniforms = createMaterialUniforms()
  const cache = new Map<string, Promise<Model>>()
  let display: Stage | null = null
  let id = opts.sortedIds[0]
  let profile: Profile = 'male'
  let angle: View | '' = 'diag'
  let activeBrand: BrandSpec = opts.initialBrand
  let brandFont = 'Space Grotesk'
  let model: Model | undefined
  let lesson = -1
  let watchSpeed = '1'
  let watchPlaying = true
  let frame = 1
  let playing = !reducedMotionQuery.matches
  let active = false
  let studioPinned = false
  let loading = false
  let serial = 0
  let last = 0
  let dirty = true

  const item = () => opts.index.exercises[id]
  const frames = () => item().frames
  const athleteData = () => item().athletes[profile] ?? item().athletes.male ?? item().athletes.female!
  const currentStudio = (): Studio => resolveStudio(studioSelect.value)

  function ensureStage(): Stage {
    if (display) return display
    display = createStage(canvas, () => { dirty = true })
    display.orbit.addEventListener('start', () => { angle = ''; mark('views', '') })
    display.orbit.addEventListener('change', () => { dirty = true })
    new ResizeObserver(() => { display?.resize(); dirty = true }).observe(get('live'))
    if (opts.qaEnabled) {
      ;(window as Window & {qa?: Record<string, unknown>}).qa = {
        display,
        uniforms,
        get index() { return opts.index },
        get model() { return model },
        get frame() { return frame },
        get id() { return id },
        get brand() { return activeBrand },
        jump,
      }
    }
    return display
  }

  function applyStyle() {
    const s = currentStudio()
    opts.onThemeChange(s.dark, activeBrand)
    const st = ensureStage()
    st.studio(s, activeBrand, id ? athleteData().camera : undefined, brandFont)
    if (model) applyLook(model.materials, uniforms, s, activeBrand)
    dirty = true
  }

  function setView(v: View) {
    angle = v
    ensureStage().view(v, athleteData().camera)
    mark('views', v)
    dirty = true
  }

  async function selectBrand(name: string) {
    const loaded = opts.brands.get(name) ?? await fetchBrand(name, opts.brandsUrl)
    opts.brands.set(loaded.id, loaded)
    activeBrand = loaded
    brandFont = await ensureBrandFont(loaded, opts.fallbackFontUrl)
    applyStyle()
  }

  function modelSource(exId: string, prof: Profile): string {
    const key = `${exId}-${prof}`
    if (opts.embeddedModels?.[key]) return 'data:model/gltf-binary;base64,' + opts.embeddedModels[key]
    const ath = opts.index.exercises[exId].athletes[prof] ??
      opts.index.exercises[exId].athletes.male ??
      opts.index.exercises[exId].athletes.female
    if (!ath?.model?.file) throw new Error(`No model file for ${exId} (${prof})`)
    return joinUrl(opts.libraryUrl, ath.model.file)
  }

  async function switchModel() {
    const st = ensureStage()
    const token = ++serial
    const key = `${id}-${profile}`
    loading = true
    status.textContent = 'Preparing athlete...'
    status.hidden = false
    mark('profile', profile)
    exerciseSelect.value = id

    // Keep the last four athletes ready; free GPU memory of older ones.
    let pending = cache.get(key)
    if (!pending) {
      try { pending = loadModel(modelSource(id, profile), {frames: frames(), uniforms}) }
      catch (error) { opts.onError(error); return }
    }
    cache.delete(key)
    cache.set(key, pending)
    for (const [old, entry] of cache) {
      if (cache.size <= 4) break
      cache.delete(old)
      entry.then(m => { if (m !== model) m.dispose() }).catch(() => {})
    }

    let next: Model
    try { next = await pending }
    catch (error) { if (token === serial) opts.onError(error); return }
    if (token !== serial) return

    if (model) st.world.remove(model.scene)
    model = next
    st.world.add(model.scene)
    loading = false
    status.hidden = true
    last = 0
    frame = Math.min(frame, frames())
    seek.max = String(frames())

    const info = item()
    get('focus').textContent = `${info.focus.label} · ${info.focus.frame}`
    get('primary').textContent = info.muscles.primary.join(', ')
    get('supporting').textContent = info.muscles.supporting.join(', ') || 'None'
    get('learn').disabled = !info.learn?.length
    st.resize()
    setView(angle || 'diag')
    applyStyle()
    if (lesson >= 0) showStep(lesson, false)
    draw()
  }

  function play(value: boolean) {
    playing = value
    get('play').setAttribute('aria-label', playing ? 'Pause' : 'Play')
    last = 0
  }

  function jump(value: number) {
    frame = Math.max(1, Math.min(frames(), value))
    play(false)
    draw()
  }

  function showStep(stepIndex: number, auto = true) {
    const sequence = item().learn
    if (!sequence.length) return
    const step = sequence[stepIndex]
    lesson = stepIndex
    const held = step.start === step.end
    const full = step.start === 1 && step.end === frames()
    stepField.replaceChildren(...sequence.map((s, i) => new Option(`${i + 1} / ${sequence.length} · ${s.title}`, String(i))))
    stepField.value = String(stepIndex)
    get('cue').textContent = step.cue
    get('badge').textContent = step.title
    get('prev').disabled = stepIndex === 0
    get('next').disabled = stepIndex === sequence.length - 1
    get('replay').textContent = held ? 'Reset view' : 'Replay'
    get('play').disabled = held
    seek.disabled = held
    speed.disabled = held
    seek.min = String(step.start)
    seek.max = String(held ? frames() : step.end)
    speed.value = full ? '1' : '.5'
    ensureStage().view(step.view, athleteData().camera, step, model)
    mark('views', '')
    jump(step.start)
    if (auto && !held && !reducedMotionQuery.matches) play(true)
  }

  function setMode(learn: boolean) {
    if (learn === (lesson >= 0)) return
    document.body.classList.toggle('learning', learn)
    get('learn').setAttribute('aria-pressed', String(learn))
    get('watch').setAttribute('aria-pressed', String(!learn))
    get('lesson').hidden = !learn
    if (learn) {
      watchSpeed = speed.value
      watchPlaying = playing
      showStep(0)
    } else {
      lesson = -1
      get('badge').textContent = 'Live 3D'
      get('play').disabled = seek.disabled = speed.disabled = false
      seek.min = '1'
      seek.max = String(frames())
      speed.value = watchSpeed
      setView(angle || 'diag')
      play(watchPlaying)
    }
  }

  function toggle() {
    if (lesson >= 0) {
      const step = item().learn[lesson]
      if (step.start === step.end) return
      if (frame >= step.end) frame = step.start
    }
    play(!playing)
  }

  function draw() {
    if (!model || loading || !display) return
    model.sample(frame)
    display.draw()
    seek.value = String(Math.floor(frame))
    frameOut.value = `${seek.value} / ${frames()}`
    dirty = false
  }

  function tick(now: number) {
    if (active && playing && !loading && model) {
      if (last) {
        frame += (now - last) * fps * Number(speed.value) / 1000
        if (lesson < 0) frame = 1 + (frame - 1) % frames()
        else if (frame >= item().learn[lesson].end) jump(item().learn[lesson].end)
      }
      last = now
      dirty = true
    }
    if (active && dirty) draw()
    requestAnimationFrame(tick)
  }

  fillSelect(
    exerciseSelect,
    Object.fromEntries(opts.sortedIds.map(k => [k, opts.index.exercises[k].name])),
    v => { id = v; frame = 1; if (lesson >= 0) lesson = 0; void switchModel() },
  )
  makeGroup('profile', {male: 'Male', female: 'Female'}, v => { profile = v; void switchModel() })
  makeGroup('views', views, setView)
  fillSelect(studioSelect, Object.fromEntries(studios.map(s => [s.id, s.name])), () => {
    studioPinned = true
    applyStyle()
  })
  fillSelect(
    brandSelect,
    Object.fromEntries([...opts.brands.values()].map(b => [b.id, b.name])),
    v => { void selectBrand(v) },
  )
  brandSelect.value = activeBrand.id || NEUTRAL_BRAND.id

  musclesCheck.onchange = () => { setMuscleColors(uniforms, {enabled: musclesCheck.checked}); dirty = true }
  get('back').onclick = opts.onBack
  get('learn').onclick = () => setMode(true)
  get('watch').onclick = () => setMode(false)
  get('prev').onclick = () => showStep(lesson - 1)
  get('next').onclick = () => showStep(lesson + 1)
  stepField.onchange = () => showStep(Number(stepField.value))
  get('replay').onclick = () => {
    const rate = speed.value
    showStep(lesson, false)
    speed.value = rate
    if (!seek.disabled) play(true)
  }
  get('play').onclick = toggle
  get('focus').onclick = () => jump(item().focus.frame)
  seek.oninput = () => jump(Number(seek.value))
  get('save').onclick = () => {
    if (loading || !model) return
    draw()
    const a = document.createElement('a')
    a.download = [item().slug, profile, activeBrand.id, currentStudio().id, Math.floor(frame)].join('-') + '.png'
    a.href = canvas.toDataURL('image/png')
    a.click()
  }

  document.addEventListener('keydown', e => {
    if (!active || e.target !== document.body) return
    if (e.code === 'Space') { e.preventDefault(); toggle() }
    if (!seek.disabled && (e.key === 'ArrowLeft' || e.key === 'ArrowRight')) {
      const min = Number(seek.min), max = Number(seek.max), length = max - min + 1
      jump(min + (Math.floor(frame) - min + (e.key === 'ArrowRight' ? 1 : -1) + length) % length)
    }
    if (e.key === 'Escape') opts.onBack()
  })

  void ensureBrandFont(activeBrand, opts.fallbackFontUrl).then(f => { brandFont = f })
  requestAnimationFrame(tick)

  return {
    open(exId: string) {
      active = true
      id = exId
      frame = 1
      if (lesson >= 0) setMode(false)
      if (!studioPinned) {
        studioSelect.value = opts.initialStudioParam
          ? resolveStudio(opts.initialStudioParam).id
          : (opts.darkQuery.matches ? 'dark' : 'light')
      }
      play(!reducedMotionQuery.matches)
      void switchModel()
    },
    close() {
      active = false
      play(false)
      if (lesson >= 0) setMode(false)
    },
    get brand() { return activeBrand },
  }
}
