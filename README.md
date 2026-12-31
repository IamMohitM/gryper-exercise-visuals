# Exercise Visuals by Gryper

Free, open source 3D exercise demos for your app. Every lift comes as a 3D model, a looping video and a still, with
coaching text and the muscles it trains.

<p align="center"><img src="docs/media/lifts.webp" width="860" alt="Six exercise demos playing side by side"></p>

- A male and a female athlete for every lift
- A dark gym and a light studio
- Muscles you can switch on and off
- No logos. You can add your own in one file
- Free for commercial use. Just [credit Gryper](CREDIT.md)

## Use it

**Just the files.** Take what you need from [`library/`](library): models in `models/`, stills in `posters/`, and all the
names, cues and steps in `index.json`. The loops are on the [releases page](../../releases).

**On a web page.**

```html
<script type="module" src="/player/dist/exercise-player.js"></script>
<exercise-player exercise="barbell-squat" athlete="female" studio="dark" muscles autoplay library="/library/"></exercise-player>
```

Get `exercise-player.js` from the releases page, or make it with `cd player && npm install && npm run build`. To try this
page, run `python3 -m http.server` in the repository's main folder.

**See everything on your computer.** You need [Node](https://nodejs.org).

```sh
cd player && npm install && npm start
```

<p align="center"><img src="docs/media/player.webp" width="860" alt="The gallery and the 3D player"></p>

More: [use it in an app](docs/use-in-an-app.md) · [the player, with React and three.js examples](player/README.md)

## See the muscles

Red is the main muscle, teal is helping. The colours are data in the model, so you can use your own or turn them off.

<p align="center"><img src="docs/media/muscles.webp" width="860" alt="Three lifts with the working muscles highlighted"></p>

## Make it yours

Copy `brands/example`, change the name and colours, and every plate, machine and wall gets your logo. The left picture
is the default. The right one is the example brand.

<p align="center"><img src="docs/media/brands.webp" width="860" alt="The same lift without logos and with an example brand"></p>

```sh
python3 visuals.py build barbell-squat --athlete female --quick     # once per lift, 1 to 2 minutes
python3 visuals.py render barbell-squat --athlete female --theme light --brand example --still
```

Every lift is also a normal Blender file you can open and edit. See [make it yours](docs/customise.md).

## The lifts

<!-- lifts -->
<table>
<tr><td align="center" width="25%"><a href="exercises/ev0001-barbell-bench-press"><img src="library/posters/ev0001-male-dark.webp" width="170" alt="Barbell Bench Press"></a><br>Barbell Bench Press</td><td align="center" width="25%"><a href="exercises/ev0003-barbell-deadlift"><img src="library/posters/ev0003-female-dark.webp" width="170" alt="Barbell Deadlift"></a><br>Barbell Deadlift</td><td align="center" width="25%"><a href="exercises/ev0010-barbell-overhead-press"><img src="library/posters/ev0010-male-dark.webp" width="170" alt="Barbell Overhead Press"></a><br>Barbell Overhead Press</td><td align="center" width="25%"><a href="exercises/ev0015-barbell-row"><img src="library/posters/ev0015-female-dark.webp" width="170" alt="Barbell Row"></a><br>Barbell Row</td></tr>
<tr><td align="center" width="25%"><a href="exercises/ev0019-barbell-squat"><img src="library/posters/ev0019-male-dark.webp" width="170" alt="Barbell Squat"></a><br>Barbell Squat</td><td align="center" width="25%"><a href="exercises/ev0042-bodyweight-squat"><img src="library/posters/ev0042-female-dark.webp" width="170" alt="Bodyweight Squat"></a><br>Bodyweight Squat</td><td align="center" width="25%"><a href="exercises/ev0110-bulgarian-split-squat"><img src="library/posters/ev0110-male-dark.webp" width="170" alt="Bulgarian Split Squat"></a><br>Bulgarian Split Squat</td><td align="center" width="25%"><a href="exercises/ev0079-cable-crunch"><img src="library/posters/ev0079-female-dark.webp" width="170" alt="Cable Crunch"></a><br>Cable Crunch</td></tr>
<tr><td align="center" width="25%"><a href="exercises/ev0092-cable-triceps-pushdown"><img src="library/posters/ev0092-male-dark.webp" width="170" alt="Cable Triceps Pushdown"></a><br>Cable Triceps Pushdown</td><td align="center" width="25%"><a href="exercises/ev0113-dumbbell-bench-press"><img src="library/posters/ev0113-female-dark.webp" width="170" alt="Dumbbell Bench Press"></a><br>Dumbbell Bench Press</td><td align="center" width="25%"><a href="exercises/ev0115-dumbbell-curl"><img src="library/posters/ev0115-male-dark.webp" width="170" alt="Dumbbell Curl"></a><br>Dumbbell Curl</td><td align="center" width="25%"><a href="exercises/ev0119-dumbbell-lateral-raise"><img src="library/posters/ev0119-female-dark.webp" width="170" alt="Dumbbell Lateral Raise"></a><br>Dumbbell Lateral Raise</td></tr>
<tr><td align="center" width="25%"><a href="exercises/ev0128-dumbbell-shoulder-press"><img src="library/posters/ev0128-male-dark.webp" width="170" alt="Dumbbell Shoulder Press"></a><br>Dumbbell Shoulder Press</td><td align="center" width="25%"><a href="exercises/ev0137-goblet-squat"><img src="library/posters/ev0137-female-dark.webp" width="170" alt="Goblet Squat"></a><br>Goblet Squat</td><td align="center" width="25%"><a href="exercises/ev0138-hammer-curl"><img src="library/posters/ev0138-male-dark.webp" width="170" alt="Hammer Curl"></a><br>Hammer Curl</td><td align="center" width="25%"><a href="exercises/ev0099-lat-pulldown"><img src="library/posters/ev0099-female-dark.webp" width="170" alt="Lat Pulldown"></a><br>Lat Pulldown</td></tr>
<tr><td align="center" width="25%"><a href="exercises/ev0169-leg-extension"><img src="library/posters/ev0169-male-dark.webp" width="170" alt="Leg Extension"></a><br>Leg Extension</td><td align="center" width="25%"><a href="exercises/ev0170-leg-press"><img src="library/posters/ev0170-female-dark.webp" width="170" alt="Leg Press"></a><br>Leg Press</td><td align="center" width="25%"><a href="exercises/ev0172-lying-leg-curl"><img src="library/posters/ev0172-male-dark.webp" width="170" alt="Lying Leg Curl"></a><br>Lying Leg Curl</td><td align="center" width="25%"><a href="exercises/ev0173-machine-chest-press"><img src="library/posters/ev0173-female-dark.webp" width="170" alt="Machine Chest Press"></a><br>Machine Chest Press</td></tr>
<tr><td align="center" width="25%"><a href="exercises/ev0176-machine-hip-thrust"><img src="library/posters/ev0176-male-dark.webp" width="170" alt="Machine Hip Thrust"></a><br>Machine Hip Thrust</td><td align="center" width="25%"><a href="exercises/ev0180-machine-row"><img src="library/posters/ev0180-female-dark.webp" width="170" alt="Machine Row"></a><br>Machine Row</td><td align="center" width="25%"><a href="exercises/ev0063-plank"><img src="library/posters/ev0063-male-dark.webp" width="170" alt="Plank"></a><br>Plank</td><td align="center" width="25%"><a href="exercises/ev0064-pull-up"><img src="library/posters/ev0064-female-dark.webp" width="170" alt="Pull-Up"></a><br>Pull-Up</td></tr>
<tr><td align="center" width="25%"><a href="exercises/ev0065-push-up"><img src="library/posters/ev0065-male-dark.webp" width="170" alt="Push-Up"></a><br>Push-Up</td><td align="center" width="25%"><a href="exercises/ev0102-seated-cable-row"><img src="library/posters/ev0102-female-dark.webp" width="170" alt="Seated Cable Row"></a><br>Seated Cable Row</td><td align="center" width="25%"><a href="exercises/ev0196-standing-calf-raise"><img src="library/posters/ev0196-male-dark.webp" width="170" alt="Standing Calf Raise"></a><br>Standing Calf Raise</td></tr>
</table>
<!-- /lifts -->

Is something missing or wrong? [Open an issue](../../issues) with the lift and what should change.

## Build it

You only need this to change a movement or render with your own logo.

1. Install [Blender 5.2](https://www.blender.org/download/), Python 3.11 or newer, Node and ffmpeg.
2. Run `python3 visuals.py doctor`. It tells you what's missing and how to fix it.
3. Run `python3 visuals.py build barbell-squat --quick`, then `python3 visuals.py render barbell-squat --still`.

| Folder | What's inside |
| --- | --- |
| `library/` | The finished files |
| `exercises/` | One folder per lift: the text and the script that moves it |
| `brands/` | Logos and colours |
| `player/` | The 3D player |
| `engine/` | The body, equipment, rooms and checks every lift shares |
| `docs/` | Guides |

[How it works](docs/how-it-works.md) · [Add a lift](docs/add-an-exercise.md) · [Contributing](CONTRIBUTING.md)

**Using a coding agent?** Point it at this repository. [AGENTS.md](AGENTS.md) tells it where everything is, which commands
to run and what to check.

## Credit

Use the visuals anywhere, including paid apps, and put this line on your About or Credits screen, website or video:

> Exercise visuals by [Gryper](https://gryper.fit), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

The code is under the [MIT licence](LICENSE-CODE). [CREDIT.md](CREDIT.md) says which is which.

These visuals were made for [Gryper](https://gryper.fit), a workout tracker for iPhone and Android. The app itself isn't
open source.

## Good to know

- The coaching text is general guidance, not medical advice.
- Muscle colours show what a lift trains. They don't measure muscle activity.
- The athletes are built from the CC0 [MakeHuman](http://www.makehumancommunity.org) mesh. Every movement was made for this
  project, without motion capture or stock clips. See [third-party material](THIRD_PARTY.md).
