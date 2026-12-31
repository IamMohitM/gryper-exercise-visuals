import {joinUrl, type ExerciseEntry, type LibraryIndex} from './config'

export type GalleryOptions = {
  container: HTMLElement
  searchInput: HTMLInputElement
  countEl: HTMLElement
  emptyEl: HTMLElement
  index: LibraryIndex
  libraryUrl: string
  getTheme: () => 'dark' | 'light'
  onSelect: (id: string) => void
}

function posterPath(item: ExerciseEntry, theme: 'dark' | 'light'): string | undefined {
  const athlete = item.athletes.male ?? item.athletes.female
  if (!athlete?.posters) return undefined
  return athlete.posters[theme] ?? athlete.posters.dark ?? athlete.posters.light
}

function makePlainTile(name: string, equipment: string) {
  const tile = document.createElement('div')
  tile.className = 'tile-plain'
  const title = document.createElement('span')
  title.className = 'tile-title'
  title.textContent = name
  tile.append(title)
  if (equipment && equipment !== 'None') {
    const sub = document.createElement('span')
    sub.className = 'tile-sub'
    sub.textContent = equipment
    tile.append(sub)
  }
  return tile
}

export function createGallery(opts: GalleryOptions) {
  const entries = Object.entries(opts.index.exercises)
    .sort(([, a], [, b]) => a.name.localeCompare(b.name))

  const cards = new Map<string, {el: HTMLButtonElement, item: ExerciseEntry, media: HTMLDivElement, searchText: string}>()

  function renderMedia(media: HTMLDivElement, item: ExerciseEntry) {
    media.replaceChildren()
    const rel = posterPath(item, opts.getTheme())
    if (!rel) {
      media.append(makePlainTile(item.name, item.equipment))
      return
    }
    const img = document.createElement('img')
    img.src = joinUrl(opts.libraryUrl, rel)
    img.alt = ''
    img.loading = 'lazy'
    img.decoding = 'async'
    img.onerror = () => {
      media.replaceChildren(makePlainTile(item.name, item.equipment))
    }
    media.append(img)
  }

  for (const [id, item] of entries) {
    const card = document.createElement('button')
    card.type = 'button'
    card.className = 'card'
    card.dataset.id = id
    card.dataset.slug = item.slug

    const media = document.createElement('div')
    media.className = 'card-media'
    renderMedia(media, item)

    const meta = document.createElement('div')
    meta.className = 'card-meta'
    const name = document.createElement('span')
    name.className = 'card-name'
    name.textContent = item.name
    const sub = document.createElement('span')
    sub.className = 'card-sub'
    sub.textContent = item.muscles.primary.join(', ')
    meta.append(name, sub)

    card.append(media, meta)
    card.onclick = () => opts.onSelect(id)
    opts.container.append(card)

    const searchText = [
      id,
      item.slug,
      item.name,
      item.category ?? '',
      item.equipment,
      ...item.muscles.primary,
      ...item.muscles.supporting,
    ].join(' ').toLowerCase()
    cards.set(id, {el: card, item, media, searchText})
  }

  function filter() {
    const terms = opts.searchInput.value.trim().toLowerCase().split(/\s+/).filter(Boolean)
    let shown = 0
    for (const entry of cards.values()) {
      const match = terms.every(t => entry.searchText.includes(t))
      entry.el.hidden = !match
      if (match) shown++
    }
    opts.countEl.textContent = shown === entries.length
      ? `${entries.length} exercises`
      : `${shown} of ${entries.length} exercises`
    opts.emptyEl.hidden = shown > 0
  }

  function refreshPosters() {
    for (const entry of cards.values()) renderMedia(entry.media, entry.item)
  }

  opts.searchInput.addEventListener('input', filter)
  filter()

  return {filter, refreshPosters}
}
