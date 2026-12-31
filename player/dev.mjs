import {build} from 'esbuild'
import {createServer} from 'node:http'
import {existsSync, readdirSync, readFileSync, statSync} from 'node:fs'
import {extname, join, resolve} from 'node:path'
import {fileURLToPath} from 'node:url'

const ROOT = fileURLToPath(new URL('.', import.meta.url))

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.glb': 'model/gltf-binary',
  '.webp': 'image/webp',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.svg': 'image/svg+xml',
  '.ttf': 'font/ttf',
  '.woff2': 'font/woff2',
  '.txt': 'text/plain; charset=utf-8',
}

function safeFile(baseDir, relPath) {
  const clean = decodeURIComponent(relPath).replace(/^\/+/, '')
  const full = resolve(baseDir, clean)
  const base = resolve(baseDir)
  if (full !== base && !full.startsWith(base + '/')) return null
  return existsSync(full) && statSync(full).isFile() ? full : null
}

function listBrands(brandsDir) {
  const names = new Set(['neutral'])
  if (existsSync(brandsDir)) {
    for (const entry of readdirSync(brandsDir, {withFileTypes: true})) {
      if (entry.isDirectory() && existsSync(join(brandsDir, entry.name, 'brand.json'))) {
        names.add(entry.name)
      }
    }
  }
  return [...names]
}

async function bundleEntry(entryPoint) {
  const result = await build({
    entryPoints: [join(ROOT, entryPoint)],
    bundle: true,
    write: false,
    format: 'esm',
    target: 'es2022',
  })
  return result.outputFiles[0].text
}

function componentDemoHtml(exercise = 'bodyweight-squat', studio = 'light', athlete = 'female') {
  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Exercise Player Web Component</title>
<link rel="icon" href="data:,">
<style>
  *{box-sizing:border-box}
  body{margin:0;padding:28px;font:14px/1.5 -apple-system,BlinkMacSystemFont,sans-serif;background:#f6f7f8;color:#161f27}
  .card{max-width:720px;margin:0 auto;background:#fff;border:1px solid #dce1e5;border-radius:16px;overflow:hidden}
  .head{padding:16px 20px;border-bottom:1px solid #dce1e5;display:flex;align-items:center;justify-content:space-between;gap:12px}
  .head h1{margin:0;font-size:18px;letter-spacing:-.3px}
  .head span{color:#586675;font-size:13px}
  exercise-player{width:100%;aspect-ratio:4/3}
  .foot{padding:12px 20px;border-top:1px solid #dce1e5;color:#586675;font-size:13px;display:flex;justify-content:space-between}
</style>
</head>
<body>
  <div class="card">
    <div class="head">
      <h1>&lt;exercise-player&gt;</h1>
      <span>Light studio · Muscles on</span>
    </div>
    <exercise-player id="player" exercise="${exercise}" athlete="${athlete}" studio="${studio}" view="diag" muscles autoplay library="/library/" brands="/brands/"></exercise-player>
    <div class="foot">
      <span id="meta">Loading...</span>
      <span id="frame-info">Frame 1</span>
    </div>
  </div>
  <script type="module" src="/dist/exercise-player.js"></script>
  <script type="module">
    const el = document.getElementById('player')
    el.addEventListener('ready', e => {
      document.getElementById('meta').textContent = e.detail.slug + ' (' + e.detail.athlete + ')'
    })
    el.addEventListener('frame', e => {
      document.getElementById('frame-info').textContent = 'Frame ' + e.detail.frame + ' / ' + e.detail.frames
    })
  </script>
</body>
</html>`
}

export async function startServer(options = {}) {
  const libraryDir = resolve(options.libraryDir ?? process.env.LIBRARY ?? join(ROOT, '../library'))
  const brandsDir = resolve(options.brandsDir ?? process.env.BRANDS ?? join(ROOT, '../brands'))
  const fontsDir = join(ROOT, 'fonts')
  const port = options.port ?? Number(process.env.PORT || 4173)
  const host = options.host ?? '127.0.0.1'

  let appBundle = await bundleEntry('src/main.ts')
  let elementBundle = await bundleEntry('src/element.ts')
  const watchMode = options.watch ?? false

  const server = createServer(async (req, res) => {
    try {
      const url = new URL(req.url || '/', `http://${host}`)
      const path = url.pathname

      if (path === '/favicon.ico') {
        res.writeHead(204)
        res.end()
        return
      }
      if (path === '/' || path === '/index.html') {
        res.writeHead(200, {'Content-Type': MIME['.html']})
        res.end(readFileSync(join(ROOT, 'src/index.html')))
        return
      }
      if (path === '/app.css') {
        res.writeHead(200, {'Content-Type': MIME['.css']})
        res.end(readFileSync(join(ROOT, 'src/style.css')))
        return
      }
      if (path === '/app.js') {
        if (watchMode) appBundle = await bundleEntry('src/main.ts')
        res.writeHead(200, {'Content-Type': MIME['.js']})
        res.end(appBundle)
        return
      }
      if (path === '/dist/exercise-player.js') {
        if (watchMode) elementBundle = await bundleEntry('src/element.ts')
        res.writeHead(200, {'Content-Type': MIME['.js']})
        res.end(elementBundle)
        return
      }
      if (path === '/component.html') {
        const ex = url.searchParams.get('exercise') || 'bodyweight-squat'
        const st = url.searchParams.get('studio') || 'light'
        const ath = url.searchParams.get('athlete') || 'female'
        res.writeHead(200, {'Content-Type': MIME['.html']})
        res.end(componentDemoHtml(ex, st, ath))
        return
      }
      if (path === '/brands/index.json') {
        res.writeHead(200, {'Content-Type': MIME['.json']})
        res.end(JSON.stringify(listBrands(brandsDir)))
        return
      }
      if (path.startsWith('/library/')) {
        const file = safeFile(libraryDir, path.slice('/library/'.length))
        if (file) {
          res.writeHead(200, {'Content-Type': MIME[extname(file)] || 'application/octet-stream'})
          res.end(readFileSync(file))
          return
        }
      }
      if (path.startsWith('/brands/')) {
        const file = safeFile(brandsDir, path.slice('/brands/'.length))
        if (file) {
          res.writeHead(200, {'Content-Type': MIME[extname(file)] || 'application/octet-stream'})
          res.end(readFileSync(file))
          return
        }
      }
      if (path.startsWith('/fonts/')) {
        const file = safeFile(fontsDir, path.slice('/fonts/'.length))
        if (file) {
          res.writeHead(200, {'Content-Type': MIME[extname(file)] || 'application/octet-stream'})
          res.end(readFileSync(file))
          return
        }
      }

      res.writeHead(404, {'Content-Type': MIME['.txt']})
      res.end('Not found')
    } catch (error) {
      res.writeHead(500, {'Content-Type': MIME['.txt']})
      res.end(String(error))
    }
  })

  await new Promise(resolveListen => server.listen(port, host, resolveListen))
  const addr = server.address()
  const actualPort = typeof addr === 'object' && addr ? addr.port : port
  return {
    server,
    port: actualPort,
    url: `http://${host}:${actualPort}`,
    libraryDir,
    brandsDir,
    close: () => new Promise(done => server.close(() => done())),
  }
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const srv = await startServer({watch: true})
  console.log(`Exercise Visuals player running at ${srv.url}`)
  console.log(`  Library:   ${srv.libraryDir}`)
  console.log(`  Brands:    ${srv.brandsDir}`)
  console.log(`  Component: ${srv.url}/component.html`)
}
