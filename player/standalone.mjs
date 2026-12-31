// Build one self-contained offline HTML player for selected exercises.
// Usage: npm run standalone -- bodyweight-squat push-up [--brand example] [--out dist/standalone.html]
import {build} from 'esbuild'
import {existsSync, mkdirSync, readFileSync, writeFileSync} from 'node:fs'
import {dirname, join, resolve} from 'node:path'
import {fileURLToPath} from 'node:url'

const ROOT = fileURLToPath(new URL('.', import.meta.url))
const libraryDir = resolve(process.env.LIBRARY ?? join(ROOT, '../library'))
const brandsDir = resolve(process.env.BRANDS ?? join(ROOT, '../brands'))

const args = process.argv.slice(2)
let outPath = join(ROOT, 'dist/standalone.html')
const requestedBrands = ['neutral']
const requestedExercises = []

for (let i = 0; i < args.length; i++) {
  if (args[i] === '--out' && args[i + 1]) { outPath = resolve(args[++i]); continue }
  if (args[i] === '--brand' && args[i + 1]) { requestedBrands.push(args[++i]); continue }
  if (args[i] === '--library' && args[i + 1]) continue
  requestedExercises.push(args[i])
}

const indexPath = join(libraryDir, 'index.json')
if (!existsSync(indexPath)) {
  throw new Error(`Library index not found at ${indexPath}. Set LIBRARY=<dir> or build the library first.`)
}
const fullIndex = JSON.parse(readFileSync(indexPath, 'utf8'))

function findId(ref) {
  if (fullIndex.exercises[ref]) return ref
  const clean = ref.trim().toLowerCase()
  for (const [id, item] of Object.entries(fullIndex.exercises)) {
    if (id.toLowerCase() === clean || item.slug.toLowerCase() === clean) return id
  }
  return null
}

const pickedIds = (!requestedExercises.length || requestedExercises.includes('all'))
  ? Object.keys(fullIndex.exercises)
  : requestedExercises.map(ref => {
      const id = findId(ref)
      if (!id) throw new Error(`Unknown exercise: ${ref}`)
      return id
    })

const exercises = {}
const models = {}
for (const id of pickedIds) {
  const entry = fullIndex.exercises[id]
  exercises[id] = entry
  for (const [athlete, data] of Object.entries(entry.athletes)) {
    const file = join(libraryDir, data.model.file)
    if (!existsSync(file)) throw new Error(`Missing model file: ${file}`)
    models[`${id}-${athlete}`] = readFileSync(file).toString('base64')
  }
}

function loadBrand(name) {
  if (name === 'neutral') {
    return {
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
  }
  const dir = existsSync(join(name, 'brand.json')) ? resolve(name) : join(brandsDir, name)
  const file = join(dir, 'brand.json')
  if (!existsSync(file)) throw new Error(`Brand file not found: ${file}`)
  const raw = JSON.parse(readFileSync(file, 'utf8'))
  const wallLogo = {}
  if (raw.wallLogo) {
    for (const theme of ['dark', 'light']) {
      if (raw.wallLogo[theme]) {
        const logoFile = join(dir, raw.wallLogo[theme])
        if (existsSync(logoFile)) {
          wallLogo[theme] = 'data:image/png;base64,' + readFileSync(logoFile).toString('base64')
        }
      }
    }
  }
  let font = null
  if (raw.font && existsSync(join(dir, raw.font))) {
    font = 'data:font/ttf;base64,' + readFileSync(join(dir, raw.font)).toString('base64')
  }
  return {
    ...raw,
    id: name,
    wallLogo: Object.keys(wallLogo).length ? wallLogo : null,
    font,
    baseUrl: '',
  }
}

const brands = [...new Set(requestedBrands)].map(loadBrand)
const fontFile = join(ROOT, 'fonts/SpaceGrotesk_700Bold.ttf')
const font = existsSync(fontFile)
  ? 'data:font/ttf;base64,' + readFileSync(fontFile).toString('base64')
  : undefined

const bundle = {
  index: {...fullIndex, exercises},
  models,
  brands,
  font,
  initialExercise: pickedIds[0],
}

const {outputFiles} = await build({
  entryPoints: [join(ROOT, 'src/main.ts')],
  bundle: true,
  write: false,
  minify: true,
  target: 'es2022',
})

const css = readFileSync(join(ROOT, 'src/style.css'), 'utf8')
const script = outputFiles[0].text.replaceAll('</script', '<\\/script')
const payload = JSON.stringify(bundle).replaceAll('</script', '<\\/script')

const html = readFileSync(join(ROOT, 'src/index.html'), 'utf8')
  .replace('<link rel="stylesheet" href="/app.css">', () => `<style>${css}</style>`)
  .replace(
    '<script type="module" src="/app.js"></script>',
    () => `<script>window.__EV_STANDALONE__=${payload};</script><script type="module">${script}</script>`,
  )

mkdirSync(dirname(outPath), {recursive: true})
writeFileSync(outPath, html)
const kb = Math.round(Buffer.byteLength(html) / 1024)
console.log(`Wrote ${outPath} (${pickedIds.length} exercises, ${Object.keys(models).length} models, ${kb} KB)`)
