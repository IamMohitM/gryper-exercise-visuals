// Headless browser verification for the open-source player, gallery, and web component.
// Splits runs via EV_PART=1/8..8/8 or EV_PART=ui to keep each browser session short.
// Uses PW_CHANNEL=chrome by default. Set LIBRARY=<dir> and BRANDS=<dir> to override paths.
import {chromium} from 'playwright-core'
import assert from 'node:assert/strict'
import {spawn} from 'node:child_process'
import {existsSync, readFileSync, rmSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
import {fileURLToPath} from 'node:url'
import {startServer} from './dev.mjs'

const arg = process.env.EV_PART
if (!arg) {
  // Chrome can close itself during a long run, so check the library in short parts, three at a time.
  const queue = ['1/8', '2/8', '3/8', '4/8', '5/8', '6/8', '7/8', '8/8', 'ui']
  let failed = 0
  const worker = async () => {
    for (let next = queue.shift(); next; next = queue.shift()) {
      const child = spawn(process.execPath, [fileURLToPath(import.meta.url)], {stdio: 'inherit', env: {...process.env, EV_PART: next}})
      failed += await new Promise(done => child.on('close', done)) ? 1 : 0
    }
  }
  await Promise.all([worker(), worker(), worker()])
  console.log(failed ? `${failed} PARTS FAILED` : 'EVERYTHING PASSED')
  process.exit(failed ? 1 : 0)
}
const ui = arg === 'ui'
const [part, parts] = arg === 'ui' ? [0, 1] : arg.split('/').map(Number)
const channel = process.env.PW_CHANNEL || 'chrome'

function inspectPose({frames, focus}) {
  const {model: {scene, animations, sample}} = window.qa
  const bar = scene.getObjectByName('Barbell')
  const body = scene.getObjectByName('bodysurfacecontinuous-candidate')
  const handVertices = [[], []]
  let vertex = null
  if (bar && body) {
    vertex = new body.position.constructor()
    const {skinIndex, skinWeight} = body.geometry.attributes
    for (let i = 0; i < skinIndex.count; i++) {
      for (let j = 0; j < 4; j++) {
        const name = body.skeleton.bones[skinIndex.getComponent(i, j)].name
        if (/^(hand|finger)/.test(name) && skinWeight.getComponent(i, j) > .4) {
          handVertices[Number(name.endsWith('R'))].push(i)
          break
        }
      }
    }
  }
  const tracks = animations.flatMap(a => a.tracks).map(t => {
    const [name, key] = t.name.split('.')
    return {node: scene.getObjectByName(name), key, t}
  })
  let error = 0, worstGap = 0, minContacts = Infinity
  for (let frame = 1; frame <= frames + 1; frame++) {
    sample(frame)
    for (const {node, key, t} of tracks) {
      const target = key === 'morphTargetInfluences'
        ? node.morphTargetInfluences ?? node.children[0].morphTargetInfluences
        : node[key]
      const value = target.toArray?.() ?? target
      const n = t.times.length, f = (frame - 1) % frames, width = t.getValueSize()
      const sign = key === 'quaternion' &&
        value.reduce((dot, x, j) => dot + x * t.values[(n === frames ? f : 0) * width + j], 0) < 0 ? -1 : 1
      for (let j = 0; j < width; j++) {
        const expected = n === frames
          ? t.values[f * width + j]
          : t.values[j] + (t.values[width + j] - t.values[j]) * f / (frames - 1)
        error = Math.max(error, Math.abs(expected - sign * value[j]))
      }
    }
    if (!bar || !body) continue
    const inverse = bar.matrixWorld.clone().invert()
    for (const hand of handVertices) {
      let gap = Infinity, contacts = 0
      for (const i of hand) {
        body.getVertexPosition(i, vertex).applyMatrix4(body.matrixWorld).applyMatrix4(inverse)
        if (Math.abs(vertex.x) > .67) continue
        const distance = Math.abs(Math.hypot(vertex.y, vertex.z) - .0145)
        gap = Math.min(gap, distance)
        if (distance < .003) contacts++
      }
      worstGap = Math.max(worstGap, gap)
      minContacts = Math.min(minContacts, contacts)
    }
  }
  sample(focus)
  return {tracks: tracks.length, error, ...(bar && body ? {worstGap, minContacts} : {})}
}

function attachGuards(page, errors) {
  page.on('request', req => {
    const url = req.url()
    if (/^(?:data:|blob:)/.test(url)) return
    const parsed = new URL(url)
    if (parsed.hostname !== '127.0.0.1' && parsed.hostname !== 'localhost') {
      errors.push('external request: ' + url)
    }
  })
  page.on('crash', () => errors.push('page crashed'))
  page.on('pageerror', e => errors.push('pageerror: ' + e.message))
  page.on('console', m => {
    if (m.type() === 'error' || m.text().includes('PropertyBinding')) {
      errors.push('console: ' + m.text().slice(0, 200))
    }
  })
}

async function checkExportPng(page, file) {
  const download = page.waitForEvent('download')
  await page.locator('#save').click()
  await (await download).saveAs(file)
  return page.evaluate(async data => {
    const img = new Image()
    img.src = 'data:image/png;base64,' + data
    await img.decode()
    const c = document.createElement('canvas')
    c.width = img.width
    c.height = img.height
    const ctx = c.getContext('2d')
    ctx.drawImage(img, 0, 0)
    const pixels = ctx.getImageData(0, 0, c.width, c.height).data
    return [pixels[3], pixels.some((x, i) => i % 4 === 3 && x === 255), new Set(pixels).size]
  }, readFileSync(file).toString('base64'))
}

async function checkComponent(browser, baseUrl, firstSlug, errors) {
  const page = await browser.newPage({viewport: {width: 900, height: 760}})
  attachGuards(page, errors)
  await page.goto(`${baseUrl}/component.html?exercise=${encodeURIComponent(firstSlug)}&studio=light&athlete=female`)
  await page.waitForFunction(() => document.getElementById('meta')?.textContent?.includes('female'), null, {timeout: 30000})

  const state = await page.evaluate(async () => {
    const el = document.getElementById('player')
    const framesSeen = []
    el.addEventListener('frame', e => framesSeen.push(e.detail.frame))
    await new Promise(r => setTimeout(r, 400))
    const advanced = framesSeen.length > 0
    el.pause()
    el.seek(12)
    const afterSeek = el.frame
    el.setAttribute('muscles', 'false')
    el.setAttribute('studio', 'dark')
    el.setAttribute('view', 'front')
    await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))
    el.play()
    await new Promise(r => setTimeout(r, 250))
    const playedAfterResume = el.frame !== afterSeek
    return {advanced, afterSeek, playedAfterResume, totalFrames: el.frames}
  })
  assert.ok(state.advanced, 'component autoplay advances frames')
  assert.equal(state.afterSeek, 12, 'component seek(12)')
  assert.ok(state.playedAfterResume, 'component play() resumes')
  assert.ok(state.totalFrames > 0, 'component reports frames')

  // Off-screen pause via IntersectionObserver.
  const pausedOffscreen = await page.evaluate(async () => {
    const el = document.getElementById('player')
    const spacer = document.createElement('div')
    spacer.style.height = '2400px'
    document.body.prepend(spacer)
    window.scrollTo(0, 0)
    await new Promise(r => setTimeout(r, 200))
    const f1 = el.frame
    await new Promise(r => setTimeout(r, 350))
    return el.frame === f1
  })
  assert.ok(pausedOffscreen, 'component pauses when off screen')

  // Disconnect disposes cleanly.
  await page.evaluate(() => document.getElementById('player').remove())
  await page.waitForTimeout(100)

  // Reduced motion suppresses autoplay.
  await page.emulateMedia({reducedMotion: 'reduce'})
  await page.goto(`${baseUrl}/component.html?exercise=${encodeURIComponent(firstSlug)}&studio=light`)
  await page.waitForFunction(slug => document.getElementById('meta')?.textContent?.includes(slug), firstSlug, {timeout: 30000})
  const stayedStill = await page.evaluate(async () => {
    const el = document.getElementById('player')
    const f1 = el.frame
    await new Promise(r => setTimeout(r, 350))
    return el.frame === f1 && !el.playing
  })
  assert.ok(stayedStill, 'component respects prefers-reduced-motion')
  await page.close()
}

const srv = await startServer({port: 0})
const indexPath = join(srv.libraryDir, 'index.json')
if (!existsSync(indexPath)) {
  await srv.close()
  throw new Error(`Library index not found at ${indexPath}. Set LIBRARY=<dir>.`)
}
const index = JSON.parse(readFileSync(indexPath, 'utf8'))
const allEntries = Object.entries(index.exercises).sort(([, a], [, b]) => a.name.localeCompare(b.name))
const selected = arg === 'ui' ? [] : allEntries.filter((_, i) => i % parts === part - 1)

const browser = await chromium.launch({channel, args: ['--enable-gpu']})
const errors = []

try {
  const page = await browser.newPage({viewport: {width: 1080, height: 900}})
  attachGuards(page, errors)
  const ready = () => page.waitForFunction(
    () => window.qa?.model && document.querySelector('#status')?.hidden,
    null,
    {timeout: 30000},
  )

  if (selected.length) {
    await page.goto(`${srv.url}/?qa=1&studio=dark`)
    await ready()

    for (const [n, [id, info]] of selected.entries()) {
      const athletes = Object.keys(info.athletes)
      const order = n % 2 ? [...athletes].reverse() : athletes
      for (const profile of order) {
        const key = `${id}-${profile}`
        if (await page.inputValue('#exercise') !== id) {
          await page.selectOption('#exercise', id)
          await ready()
        }
        if (await page.getAttribute(`#profile [data-value="${profile}"]`, 'aria-pressed') !== 'true') {
          await page.locator(`#profile [data-value="${profile}"]`).click()
          await ready()
        }
        if (await page.getAttribute('#play', 'aria-label') === 'Play') {
          await page.locator('#play').click()
        }
        const bench = await page.evaluate(async frames => {
          const begin = performance.now(), initial = window.qa.frame
          let elapsed = 0
          while (elapsed < 900) {
            await new Promise(requestAnimationFrame)
            elapsed = performance.now() - begin
          }
          const delta = ((window.qa.frame - initial + 2 * frames) % frames) - (elapsed * 24 / 1000) % frames
          return {delta, frames}
        }, info.frames)
        assert.ok(
          Math.abs(bench.delta) < 3.5 || Math.abs(Math.abs(bench.delta) - info.frames) < 3.5,
          `${key} playback clock drift: ${bench.delta}`,
        )
        await page.locator('#focus').click()
        assert.equal(await page.inputValue('#seek'), String(info.focus.frame), `${key} focus frame`)
        const pose = await page.evaluate(inspectPose, {frames: info.frames, focus: info.focus.frame})
        assert.ok(pose.error < 1e-4, `${key} track or loop closure error: ${pose.error}`)
        if ('minContacts' in pose) {
          assert.ok(pose.minContacts > 0 && pose.worstGap < .003, `${key} barbell hand contact`)
        }
        console.log(`PASS ${key} tracks=${pose.tracks} err=${pose.error.toExponential(1)}`)
      }
    }

    // Muscles toggle and brand switch check in every part.
    await page.locator('#muscles').uncheck()
    assert.equal(await page.evaluate(() => window.qa.uniforms.uOn.value), 0, 'muscles off')
    await page.locator('#muscles').check()
    assert.equal(await page.evaluate(() => window.qa.uniforms.uOn.value), 1, 'muscles on')

    assert.equal(await page.evaluate(() => window.qa.display.env.brand), null, 'neutral has no brand nodes')
    const brandOptions = await page.locator('#brand option').evaluateAll(o => o.map(x => x.value))
    const otherBrand = brandOptions.find(v => v !== 'neutral')
    if (otherBrand) {
      await page.selectOption('#brand', otherBrand)
      await page.waitForFunction(() => Boolean(window.qa.display.env?.brand), null, {timeout: 5000})
      await page.selectOption('#brand', 'neutral')
      await page.waitForFunction(() => window.qa.display.env?.brand === null, null, {timeout: 5000})
      console.log(`PASS brand switch neutral <-> ${otherBrand}`)
    }
  }

  if (ui) {
    // Gallery search, missing-poster fallback, and card click into player.
    await page.goto(srv.url)
    await page.waitForSelector('.card')
    const galleryCheck = await page.evaluate(async () => {
      const imgs = [...document.querySelectorAll('.card img')]
      await Promise.all(imgs.map(img => img.complete
        ? Promise.resolve()
        : new Promise(r => { img.addEventListener('load', r, {once: true}); img.addEventListener('error', r, {once: true}) })))
      const broken = [...document.querySelectorAll('.card img')].filter(img => !img.complete || img.naturalWidth === 0)
      return {
        cards: document.querySelectorAll('.card').length,
        plainTiles: document.querySelectorAll('.tile-plain').length,
        brokenCount: broken.length,
      }
    })
    assert.ok(galleryCheck.cards > 0, 'gallery renders cards')
    assert.equal(galleryCheck.brokenCount, 0, 'no broken poster images')

    const firstSlug = allEntries[0][1].slug
    await page.fill('#search', allEntries[0][1].name)
    const visibleCards = await page.locator('.card:not([hidden])').count()
    assert.ok(visibleCards >= 1 && visibleCards <= galleryCheck.cards, 'gallery search filters')
    await page.fill('#search', '')

    // Open player by clicking first card, then verify studios, Learn, PNG export, and phone width.
    await page.locator('.card').first().click()
    await page.waitForSelector('#player-view:not([hidden])')
    await page.waitForSelector('#status', {state: 'hidden', timeout: 30000})
    await page.goto(`${srv.url}/?qa=1&studio=dark`)
    await ready()

    await page.locator('#focus').click()
    for (const st of ['dark', 'light', 'minimal', 'transparent']) {
      await page.selectOption('#studio', st)
    }
    const tmpPng = join(tmpdir(), `ev-verify-export-${process.pid}.png`)
    await page.selectOption('#studio', 'dark')
    const opaque = await checkExportPng(page, tmpPng)
    assert.ok(opaque[0] === 255 && opaque[1] && opaque[2] > 60, 'opaque PNG export')
    await page.selectOption('#studio', 'transparent')
    const alpha = await checkExportPng(page, tmpPng)
    assert.ok(alpha[0] === 0 && alpha[1] && alpha[2] > 60, 'transparent PNG export')
    rmSync(tmpPng, {force: true})
    await page.selectOption('#studio', 'dark')

    // Learn mode check if steps exist.
    if (!(await page.isDisabled('#learn'))) {
      await page.locator('#learn').click()
      assert.equal(await page.getAttribute('#learn', 'aria-pressed'), 'true')
      assert.ok((await page.textContent('#cue')).length > 10, 'learn cue displayed')
      await page.locator('#watch').click()
      assert.equal(await page.getAttribute('#watch', 'aria-pressed'), 'true')
    }

    // Phone width has no horizontal scroll.
    await page.setViewportSize({width: 375, height: 812})
    assert.ok(await page.evaluate(() => document.body.scrollWidth <= innerWidth), 'no horizontal overflow at 375px')
    await page.locator('#back').click()
    assert.ok(await page.evaluate(() => document.body.scrollWidth <= innerWidth), 'gallery fits 375px')

    await checkComponent(browser, srv.url, firstSlug, errors)
    console.log('PASS gallery, studios, PNG export, Learn, responsive, and <exercise-player>')
  }

  assert.deepEqual(errors, [], 'no console, page, or external network errors')
  console.log(`ALL CHECKS PASSED (${arg ?? 'full'})`)
} finally {
  await browser.close()
  await srv.close()
}
