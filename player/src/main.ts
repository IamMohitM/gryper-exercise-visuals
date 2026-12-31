import {
  joinUrl, NEUTRAL_BRAND, resolveExerciseId,
  type BrandSpec, type LibraryIndex,
} from './config'
import {createGallery} from './gallery'
import {fetchBrand, fetchLibraryIndex} from './library'
import {createPlayer} from './player'

type StandaloneBundle = {
  index: LibraryIndex
  models: Record<string, string>
  brands: BrandSpec[]
  font?: string
  initialExercise?: string
}

declare global {
  interface Window {
    __EV_STANDALONE__?: StandaloneBundle
  }
}

const get = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T
const status = get('status')
const galleryView = get('gallery-view')
const playerView = get('player-view')
const backBtn = get('back')
const darkQuery = matchMedia('(prefers-color-scheme: dark)')

function fail(error: unknown) {
  status.hidden = false
  status.textContent = 'Could not display 3D. ' + (error instanceof Error ? error.message : String(error))
}

window.addEventListener('error', e => fail(e.message))
window.addEventListener('unhandledrejection', e => fail(e.reason))

const standalone = window.__EV_STANDALONE__
const params = new URLSearchParams(location.search)
const libraryUrl = params.get('library') || '/library/'
const brandsUrl = params.get('brands') || '/brands/'
const fallbackFontUrl = standalone?.font ?? '/fonts/SpaceGrotesk_700Bold.ttf'

function applyTheme(dark: boolean, brand: BrandSpec = NEUTRAL_BRAND) {
  document.documentElement.classList.toggle('dark', dark)
  const palette = dark ? brand.colors.dark : brand.colors.light
  document.documentElement.style.setProperty('--accent', palette.accent)
}

async function discoverBrands(): Promise<Map<string, BrandSpec>> {
  const map = new Map<string, BrandSpec>([['neutral', NEUTRAL_BRAND]])
  if (standalone) {
    for (const b of standalone.brands) map.set(b.id, b)
    return map
  }
  try {
    const res = await fetch(joinUrl(brandsUrl, 'index.json'))
    if (!res.ok) return map
    const list = await res.json() as string[]
    for (const name of list) {
      try {
        const spec = await fetchBrand(name, brandsUrl)
        map.set(spec.id, spec)
      } catch {
        // Ignore unreadable brand folders in dev runs.
      }
    }
  } catch {
    // No brand manifest available; neutral remains the default.
  }
  return map
}

async function init() {
  const index = standalone ? standalone.index : await fetchLibraryIndex(libraryUrl)
  const brands = await discoverBrands()
  const initialBrand = brands.get('neutral') ?? NEUTRAL_BRAND

  const sortedIds = Object.keys(index.exercises).sort((a, b) =>
    index.exercises[a].name.localeCompare(index.exercises[b].name))
  if (!sortedIds.length) throw new Error('Library contains no exercises')

  let galleryScroll = 0
  if (!standalone) history.scrollRestoration = 'manual'
  let inPlayer = false
  const openGallery = (updateUrl = true) => {
    if (standalone) return
    inPlayer = false
    player.close()
    playerView.hidden = true
    galleryView.hidden = false
    window.scrollTo(0, galleryScroll)
    applyTheme(darkQuery.matches, player.brand)
    if (updateUrl && location.hash && location.hash !== '#qa') {
      history.pushState(null, '', location.pathname + location.search)
    }
  }

  const player = createPlayer({
    index,
    sortedIds,
    brands,
    initialBrand,
    libraryUrl,
    brandsUrl,
    fallbackFontUrl,
    embeddedModels: standalone?.models,
    qaEnabled: location.hash === '#qa' || params.has('qa'),
    initialStudioParam: params.get('studio'),
    darkQuery,
    onBack: () => openGallery(true),
    onThemeChange: applyTheme,
    onError: fail,
  })

  const openPlayer = (exId: string, updateUrl = true) => {
    // Start at the top of the player, and come back to the same place in the gallery.
    if (!inPlayer) galleryScroll = window.scrollY
    inPlayer = true
    galleryView.hidden = true
    playerView.hidden = false
    window.scrollTo(0, 0)
    if (updateUrl && !standalone) {
      const nextHash = `#exercise=${index.exercises[exId].slug}`
      if (location.hash !== nextHash && location.hash !== '#qa') history.pushState(null, '', nextHash)
    }
    player.open(exId)
  }

  if (standalone) {
    backBtn.hidden = true
    const startId = (standalone.initialExercise && resolveExerciseId(index, standalone.initialExercise)) || sortedIds[0]
    openPlayer(startId, false)
    return
  }

  applyTheme(darkQuery.matches, initialBrand)
  const gallery = createGallery({
    container: get('gallery-grid'),
    searchInput: get<HTMLInputElement>('search'),
    countEl: get('gallery-count'),
    emptyEl: get('gallery-empty'),
    index,
    libraryUrl,
    getTheme: () => (darkQuery.matches ? 'dark' : 'light'),
    onSelect: exId => openPlayer(exId, true),
  })

  darkQuery.addEventListener('change', () => {
    gallery.refreshPosters()
    if (!inPlayer) applyTheme(darkQuery.matches, player.brand)
  })

  const hashRef = location.hash.startsWith('#exercise=')
    ? decodeURIComponent(location.hash.slice('#exercise='.length))
    : ''
  const initialId = resolveExerciseId(index, params.get('exercise') || hashRef)

  if (initialId) openPlayer(initialId, false)
  else if (location.hash === '#qa' || params.has('qa')) openPlayer(sortedIds[0], false)
  else openGallery(false)

  window.addEventListener('popstate', () => {
    const ref = location.hash.startsWith('#exercise=')
      ? decodeURIComponent(location.hash.slice('#exercise='.length))
      : ''
    const match = ref ? resolveExerciseId(index, ref) : undefined
    if (match) openPlayer(match, false)
    else openGallery(false)
  })
}

void init().catch(fail)
