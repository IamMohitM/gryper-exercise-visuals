# Make it yours

You can add your logo, recolour the clothing or remove everything but the athlete, without touching any movement code.

## Your own brand

```sh
cp -r brands/example brands/mygym
```

Edit `brands/mygym/brand.json`:

| Field | What it does |
| --- | --- |
| `wordmark` | The text on plates, pads, machines and walls. Long names shrink to fit. `null` for none |
| `mark` | A small symbol made of rounded rectangles. `null` for none |
| `font` | A `.ttf` in your brand folder. `null` uses Space Grotesk Bold |
| `colors.dark`, `colors.light` | Logo colours in each room |
| `colors.equipment` | Logo colours on the equipment |
| `show` | Turn `equipment`, `walls` and `floor` logos on or off |
| `wallLogo` | Your own 2048 x 512 transparent PNGs for the walls. `null` draws them from the mark and wordmark |
| `garments` | Colours for `shorts`, `top` and `plates`. `null` keeps the original |

Then make your files. They go to `out/mygym/`, so the original library is never overwritten.

Rendering needs the lift's Blender file. Unzip `sources.zip` from the releases page into this folder, or make the file once
with the first command.

```sh
python3 visuals.py build barbell-squat --athlete female --quick    # 1 to 2 minutes, only without sources.zip
python3 visuals.py render barbell-squat --athlete female --theme light --brand mygym --still   # check one picture first
python3 visuals.py render all --brand mygym                        # every loop
python3 visuals.py export all --brand mygym                        # every GLB
```

Leave out `--athlete` and `--theme` to get both athletes and both rooms.

The default brand is `brands/neutral`, which draws nothing.

## Rooms

The Dark gym and Light studio are in `engine/studio/`. The player also has a plain and a transparent background, which
need no rendering.

## Edit by hand in Blender

Every lift is also a normal `.blend` file. Download `sources.zip` from the releases page, or make one with
`python3 visuals.py build <lift>`. The body, clothing and equipment are separate objects, and the movement is ordinary
keyframes on one armature. Save your copy somewhere else, because a rebuild replaces the files in `sources/`.
