# Use it in an app

Copy what you need out of `library/`. It is plain files, so any host or app bundle works.

**Add the credit line** to your About or Credits screen. It is in `index.json` as `credit`, and explained in
[CREDIT.md](../CREDIT.md).

| File | Good for |
| --- | --- |
| `posters/*.webp` | Lists and thumbnails. They show the key position, not the first frame |
| `loops/*.mp4` | Silent, seamless demos. 720 x 720, about 200 KB each. From the releases page |
| `models/*.glb` | A demo people can turn and zoom. About 1 MB each |
| `index.json` | Names, muscles, cues, steps, camera and file paths |

A good order for a phone: show the poster, play the loop, and load the model only when someone asks to look around.

## Read the index

```js
const {exercises} = await (await fetch('/library/index.json')).json()
const squat = Object.values(exercises).find(e => e.slug === 'bodyweight-squat')
const {posters, loops, model} = squat.athletes.female
```

On back exercises, the loops with muscles are filmed from behind (`muscleView` is `rear-diag`), so the angle changes when
you switch between the two loops.

`status` is `reviewed` or `draft`. Show only reviewed lifts to your users.

## Web component

```html
<script type="module" src="/player/dist/exercise-player.js"></script>
<exercise-player exercise="bodyweight-squat" athlete="female" studio="dark" muscles autoplay library="/library/"></exercise-player>
```

The script is `player.zip` on the releases page, or `npm run build` in `player/`. The paths above work when you serve the
repository's main folder, for example with `python3 -m http.server`.

See [the player](../player/README.md) for every attribute, plus React and three.js examples.

## Your own 3D viewer

- The GLBs use meshopt compression. In three.js: `loader.setMeshoptDecoder(MeshoptDecoder)`.
- Play all animation clips together from the same clock. The body, equipment and clothing each have one.
- Vertex colours are data, not paint: red is the primary muscles, green the supporting ones and blue marks skin hidden
  under clothing. Use them in your material, or turn vertex colours off.
- Camera values are in Blender axes. For three.js, `(x, y, z)` becomes `(x, z, -y)`.

## Coaching steps

`learn` splits a rep into short steps. Each has a title, a cue, first and last frame, and a camera view. When the first
and last frame are the same, hold that pose.

The text is general coaching, not medical advice.
