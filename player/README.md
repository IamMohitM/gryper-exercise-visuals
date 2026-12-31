# Exercise Visuals Player

The player code is MIT. The visuals it shows need a [credit line](../CREDIT.md).

Interactive Three.js player, web component, and local gallery for Exercise Visuals GLB models.

## HTML embed

Include the built web component (`dist/exercise-player.js`) and point `library` at your generated `library/` folder:

```html
<script type="module" src="./dist/exercise-player.js"></script>

<exercise-player
  exercise="bodyweight-squat"
  athlete="female"
  studio="dark"
  view="diag"
  muscles
  autoplay
  library="/library/"
></exercise-player>
```

Attributes are reactive: `exercise`, `athlete` (`male` | `female`), `studio` (`dark` | `light` | `minimal` | `transparent`), `view` (`diag` | `front` | `side` | `rear`), `muscles`, `autoplay`, `library`, `brand`, and `speed`.

Methods and events:

```js
const player = document.querySelector('exercise-player')
player.addEventListener('ready', e => console.log('Ready', e.detail))
player.addEventListener('frame', e => console.log('Frame', e.detail.frame))
player.addEventListener('error', e => console.error(e.detail.message))

player.pause()
player.seek(24)
player.play()
```

Playback pauses automatically when off screen or in a background tab, respects `prefers-reduced-motion`, and disposes GPU resources on disconnect.

## React usage

Import the side-effect element registration once and render `<exercise-player>` with a ref for imperative playback:

```tsx
import {useEffect, useRef} from 'react'
import 'exercise-visuals-player/element'

export function ExerciseCard({slug}: {slug: string}) {
  const ref = useRef<HTMLElement & {play(): void; pause(): void; seek(frame: number): void}>(null)

  useEffect(() => {
    const el = ref.current
    if (!el) return
    const onReady = (e: Event) => console.log('Loaded', (e as CustomEvent).detail)
    el.addEventListener('ready', onReady)
    return () => el.removeEventListener('ready', onReady)
  }, [])

  return (
    <exercise-player
      ref={ref}
      exercise={slug}
      athlete="female"
      studio="light"
      view="diag"
      muscles
      autoplay
      library="/library/"
      style={{width: '100%', aspectRatio: '4 / 3'}}
    />
  )
}
```

## Three.js usage

Use the exported helpers directly in your own Three.js scene:

```js
import * as THREE from 'three'
import {loadModel, setMuscleColors, seekModel} from 'exercise-visuals-player'

const scene = new THREE.Scene()
const model = await loadModel('/library/models/ev0042-male.glb')
scene.add(model.scene)

setMuscleColors(model, {enabled: true, primary: '#db5549', supporting: '#17877d'})
seekModel(model, 47)

// Call model.dispose() when finished.
```

## Local gallery, build, and standalone HTML

```sh
npm install
npm start                                        # local gallery and player at http://localhost:4173
npm run build                                    # builds dist/exercise-player.js and dist/index.js
npm run standalone -- bodyweight-squat push-up   # one self-contained offline HTML file
```

Set `LIBRARY=/path/to/library` or `BRANDS=/path/to/brands` to point `npm start`, `npm run standalone`, or `verify.mjs` at another folder.

```sh
PW_CHANNEL=chrome EV_PART=1/8 node verify.mjs
```
