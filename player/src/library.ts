import {joinUrl, NEUTRAL_BRAND, type BrandSpec, type LibraryIndex} from './config'

const indexCache = new Map<string, Promise<LibraryIndex>>()
const brandCache = new Map<string, Promise<BrandSpec>>()

export function fetchLibraryIndex(libraryUrl: string, signal?: AbortSignal): Promise<LibraryIndex> {
  const url = joinUrl(libraryUrl, 'index.json')
  const cached = indexCache.get(url)
  if (cached) return cached
  const job = (async () => {
    const res = await fetch(url, {signal})
    if (!res.ok) throw new Error(`Could not load library index (${res.status}): ${url}`)
    return res.json() as Promise<LibraryIndex>
  })()
  indexCache.set(url, job)
  job.catch(() => indexCache.delete(url))
  return job
}

export function normalizeBrand(id: string, raw: Partial<BrandSpec>, baseUrl?: string): BrandSpec {
  return {
    ...NEUTRAL_BRAND,
    ...raw,
    id,
    name: raw.name || id,
    colors: {
      dark: {...NEUTRAL_BRAND.colors.dark, ...raw.colors?.dark},
      light: {...NEUTRAL_BRAND.colors.light, ...raw.colors?.light},
      ...(raw.colors?.equipment ? {equipment: raw.colors.equipment} : {}),
    },
    show: {...NEUTRAL_BRAND.show, ...raw.show},
    garments: {...NEUTRAL_BRAND.garments, ...raw.garments},
    wallLogo: raw.wallLogo ?? null,
    baseUrl,
  }
}

export function fetchBrand(
  brandRef: string | null | undefined,
  brandsBaseUrl = '/brands/',
  signal?: AbortSignal,
): Promise<BrandSpec> {
  const clean = (brandRef ?? 'neutral').trim()
  if (!clean || clean === 'neutral') return Promise.resolve(NEUTRAL_BRAND)
  const direct = clean.endsWith('.json') || /^(?:https?:|\/)/.test(clean)
  const url = direct ? clean : joinUrl(brandsBaseUrl, `${clean}/brand.json`)
  const baseUrl = url.slice(0, url.lastIndexOf('/') + 1)
  const id = direct ? clean.split('/').slice(-2, -1)[0] || 'custom' : clean
  const cached = brandCache.get(url)
  if (cached) return cached
  const job = (async () => {
    const res = await fetch(url, {signal})
    if (!res.ok) throw new Error(`Could not load brand (${res.status}): ${url}`)
    const data = await res.json() as Partial<BrandSpec>
    return normalizeBrand(id, data, baseUrl)
  })()
  brandCache.set(url, job)
  job.catch(() => brandCache.delete(url))
  return job
}
