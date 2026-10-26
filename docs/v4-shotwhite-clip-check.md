# ShotWhite local clip check: results (maths 3aeef02)

Ran `experiments/v3_reference/path_to_white.py` (`scene_white` + `ShotWhite`) on the two local clips.

## Three issues with `check_shotwhite_clips.py` as written
1. **Wrong transfer function.** It decodes with PQ → linear, but these trailer sources are **SDR BT.709 gamma**. The correct decode is limited → full range, then ^2.4 (as in `render_ab`), then BT.709→BT.2020, scaled so 1 = 203 nit.
2. **Wrong file.** `--media` only searches the top level and takes the first filename containing the key. The trailers sit in subfolders, and there are several per title. The intended sources are:
   - `G:\trailers\A Minecraft Movie\A MINECRAFT MOVIE (2025) - Final Trailer [4K Ultra HD].mkv` at 80.5 s;
   - `G:\trailers\the_hunger_games_sunrise_on_the_reaping-4k_trailer\THE HUNGER GAMES - SUNRISE ON THE REAPING (2026) - Trailer #2 [4K Ultra HD].mkv` at 17.27 s.
3. **Windows assumed to be one shot, but they aren't.** The 3 s windows contain real cuts (inventory cut lists):
   - Minecraft: 81.415, 82.291, 82.332 s.
   - Hunger Games: 17.517, 18.06, 18.602, 19.144, 19.77 s.

## Results
Run with the correct SDR decode and the correct files, 64×36 as in the script, `cut=True` at the real cuts, and steps across cuts excluded:

| Clip | Within-shot steps | Raw white max / median (log-LMS) | Held white max / median | held < 0.25 × raw | held max < 0.01 |
|---|---:|---|---|---|---|
| Minecraft 80.5 s | 69 | 0.0777 / 0.0027 | 0.0144 / 0.0007 | ✓ (0.19) | ✗ |
| Hunger Games 17.27 s | 67 | 0.0531 / 0.0017 | 0.0124 / 0.0010 | ✓ (0.23) | ✗ |

ShotWhite smooths the raw white 4–5× and keeps the median step at about 0.001. The largest single-frame held step is still **0.012–0.014**, just above the 0.01 pass threshold.

Two questions for maths:
- Is 0.01 the right visibility bound?
- Should ShotWhite's update rate or slew limit be tightened?

For comparison, running as written (PQ decode, cuts ignored) gives Hunger Games a raw max of 0.337 (a jump across a cut) and a held max of 0.046. That is the cut effect, not ShotWhite instability.
