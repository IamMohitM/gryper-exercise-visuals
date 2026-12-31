# Contributing

Useful help, easiest first:

1. **Tell us about bad form.** Open an issue with the lift, the frame number and what should change. A link to a good
   coaching video helps a lot.
2. **Improve the text.** Edit `exercise.json`, run `python3 visuals.py index`, and open a pull request.
3. **Add a brand option, room or piece of equipment.**
4. **Add a lift.** Follow [docs/add-an-exercise.md](docs/add-an-exercise.md). Please open an issue first so two people
   don't build the same one.

## Before you open a pull request

```sh
python3 visuals.py check
python3 -m unittest discover -s tests
npm --prefix player test        # if you changed the player
```

For a new or changed movement, add pictures of the start, middle and end from the front and the side, plus the sources
you compared it with. New lifts stay marked `draft` until someone has reviewed the form.

Only add material you made yourself or that is CC0. Don't trace or import motion, models or video from other libraries.

By contributing you agree that your code is released under the [MIT licence](LICENSE-CODE) and your visuals and text under
[CC BY 4.0](LICENSE-VISUALS), credited as described in [CREDIT.md](CREDIT.md).
