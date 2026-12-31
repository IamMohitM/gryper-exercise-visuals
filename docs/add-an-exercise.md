# Add a lift

You need Blender 5.2. Run `python3 visuals.py doctor` first.

1. **Find good references.** Pick two or three coaching videos from people you trust. Write down where the hands, elbows,
   hips and knees are at the start, middle and end.
2. **Copy the closest lift.**

   ```sh
   python3 visuals.py new ev0500 front-squat --from barbell-squat
   ```

3. **Write `exercise.json`.** Name, muscles, cues, coaching steps and timing. `status` stays `draft`. If the main muscles
   are on the back, add `"muscleView": "rear-diag"` to film the muscle loop from behind.
4. **Change `build.py`.** Set the start and end poses. The timing curve blends between them.
5. **Check quickly, then look.**

   ```sh
   python3 visuals.py build front-squat --quick
   python3 visuals.py render front-squat --still --view side
   ```

   Compare your pictures with the references. Range of motion and hand position are what people notice first.
6. **Check everything**, for both athletes.

   ```sh
   python3 visuals.py build front-squat
   python3 visuals.py render front-squat --muscles
   python3 visuals.py export front-squat
   python3 visuals.py index
   ```

7. **Open a pull request** with your pictures and sources.

## Helpers worth knowing

| Helper | Use it for |
| --- | --- |
| `pose_torso` | Hips, spine, head and shoulder blades |
| `place_leg`, `flat_feet` | Feet that stay flat on the floor |
| `grip_arm` | A hand wrapped round a handle, with the arm solved behind it |
| `asymmetric_cycle_wave` | A fast lift, a short hold and a slow return, ending where it started |
| `verify_source` | Saves the file and checks every frame |

## Common problems

- **"Wrist deviation exceeds the limit"**: the elbow is in the wrong place. Move the elbow before changing the hand.
- **Skin shows through the shorts** in very deep or wide positions: see `engine/motion/shorts_clearance.py`, used by the goblet squat.
- **An arm reads as inside the body but looks fine**: look closely first. If the check is really wrong, fix it in
  `engine/motion/contact_checks.py` and extend `tests/blender_contact_check.py`.
- **The loop jumps**: the pose at frame 81 must equal frame 1.
