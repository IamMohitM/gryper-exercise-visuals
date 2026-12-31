# Working in this repository

Animated 3D exercise demonstrations, made with Blender scripts. The output is GLB models, video loops, posters and
coaching text that anyone can put in an app.

Run `python3 visuals.py list` to see every lift, and `python3 visuals.py show bodyweight-squat` to see its
text and files.

## Where things are

| You want to | Go to |
| --- | --- |
| Use a lift in an app | `library/index.json` (all the data), `library/models/`, `docs/use-in-an-app.md` |
| Change text, cues or muscles | `exercises/<id>-<name>/exercise.json`, then `python3 visuals.py index` |
| Change a movement | `exercises/<id>-<name>/build.py` |
| Change logos or clothing colours | `brands/<name>/brand.json`, `docs/customise.md` |
| Change a room, camera or light | `engine/studio/` |
| Change equipment | `engine/equipment/` |
| Change the body or clothing shape | `engine/body/`. This affects every lift, so read "Rules" first |
| Change the web player | `player/` |
| Add a lift | `docs/add-an-exercise.md` |

## Commands

```sh
python3 visuals.py doctor                     # is everything installed?
python3 visuals.py build 42 --quick           # rebuild one lift, check a few frames
python3 visuals.py build 42                   # rebuild and check all 81 frames
python3 visuals.py render 42 --still --athlete female --theme dark   # one picture (needs `build` first)
python3 visuals.py render 42 --theme dark     # the video loop
python3 visuals.py export 42                  # the GLB
python3 visuals.py check                      # hashes, text, no logos in the library
python3 -m unittest discover -s tests         # fast tests, no Blender needed
npm --prefix player test                      # the player
blender -b --factory-startup --python-exit-code 1 -P tests/blender_contact_check.py   # after changing contact_checks.py
```

`42`, `ev0042`, `bodyweight-squat` and `all` all work as a lift name.

## How a lift is made

`build.py` poses the athlete for each of 80 frames, saves `sources/<id>/<athlete>/<name>.blend`, opens it again and
checks every frame. `render` and `export` read that saved file. They never change it.

## Rules

1. **Passing the checks doesn't mean the form is right.** The checks catch hands off the bar, limbs through the body
   and loops that jump. They can't tell a good rep from a bad one. Compare the start, middle and end with real coaching
   videos, look at the pictures, and say which sources you used.
2. Never loosen a check to make a lift pass. Fix the pose. If a check is wrong, prove it, and add a test showing it
   still catches the real fault.
3. Generated files (`library/`, `sources/`) are never edited by hand.
4. Text about a lift lives only in its `exercise.json`.
5. `library/` has no logos. Branded output goes to `out/<brand>/`.
6. A new or changed lift has `"status": "draft"` until a person has reviewed it.
7. A change in `engine/body/` or `engine/motion/` can alter every lift. Rebuild the ones it touches and compare.
8. Keep files under 400 lines. Use plain words in comments, and explain why, not what.
9. Export with meshopt, never Draco. Draco reorders vertices and breaks the clothing correction.
10. Keep the credit: `CREDIT` in `engine/paths.py` goes into the index, models and loops. See `CREDIT.md`.

## Conventions

- Metres. In Blender, Z is up and the athlete faces -Y. `.L` is the athlete's left (+X).
- Frames count from 1 at 24 fps. Frame 81 equals frame 1, so an 80-frame loop has no seam. The plank has 48.
- Camera values in `index.json` use Blender axes. For three.js, `(x, y, z)` becomes `(x, z, -y)`.
