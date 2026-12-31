import {build} from 'esbuild'
import {copyFileSync, mkdirSync} from 'node:fs'

mkdirSync('dist', {recursive: true})

// Self-contained web component bundle for direct <script type="module"> use in any HTML page.
await build({
  entryPoints: ['src/element.ts'],
  outfile: 'dist/exercise-player.js',
  bundle: true,
  format: 'esm',
  minify: true,
  target: 'es2022',
})

// ESM library entry for Three.js and bundler users (Three.js stays external).
await build({
  entryPoints: ['src/index.ts'],
  outfile: 'dist/index.js',
  bundle: true,
  format: 'esm',
  external: ['three', 'three/*'],
  target: 'es2022',
})

// Gallery and full player app bundle.
await build({
  entryPoints: ['src/main.ts'],
  outfile: 'dist/app.js',
  bundle: true,
  format: 'esm',
  minify: true,
  target: 'es2022',
})

copyFileSync('src/style.css', 'dist/app.css')
copyFileSync('src/index.html', 'dist/index.html')

console.log('Built dist/exercise-player.js, dist/index.js, and dist/index.html')
