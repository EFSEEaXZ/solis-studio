# Pelagos · Free dive

Run `python3 -m http.server 8047 --directory examples/pelagos` from the repository root and open `http://localhost:8047/` in a WebGL 2 browser. For an offline, double-clickable copy, run `python3 examples/pelagos/pack.py Pelagos-2.html`. The HTTP version uses separate local assets; opening the source `index.html` over `file:` can block texture access. No external services or package installation are required.

Click the water for mouse look (drag when pointer lock is unavailable). WASD swims; Shift accelerates; Space and C ascend and descend. Esc releases the pointer. Tab opens dive sites. F toggles a lamp, E scans, P captures a frame, H hides the HUD, M toggles audio and R returns to the reef. On touch screens use the joystick, drag to look and press the vertical arrows. Audio needs a user gesture. Time advances through a 20-minute cycle while active, pausing in the tablet and in hidden tabs.

`ocean.js` owns the WebGL context, mesh builder, optical shaders, texture units and animated surface. `habitat.js` builds terrain patches, a spatial collision grid and a cached sunlight shadow map. `fish.js` generates fin and body meshes; `life.js` supplies larger animal models and local steering. `effects.js` draws particles, thermal plumes, droplets and first-person gloves. `dive.js` handles the 438 × 438 m world boundary, movement, HUD, audio and render loop. The three graphics presets change resolution, viewing distance and particle count. Economy also skips the shadow pass. This is a stylized exploration prototype, not a scientific ecological or fluid simulation.

## Media

- CC0 photographic textures from Poly Haven, 1K diffuse and OpenGL normals, converted to WebP: [Coast Sand 02](https://polyhaven.com/a/coast_sand_02), [Coral Gravel](https://polyhaven.com/a/coral_gravel), [Coral Ground 02](https://polyhaven.com/a/coral_ground_02) by Rob Tuytel; [Coast Land Rocks 01](https://polyhaven.com/a/coast_land_rocks_01) by Rob Tuytel and Rico Cilliers.
- [Deeper Sea](https://opengameart.org/content/deeper-sea), Umplix, CC0, stereo MP3 conversion.
- [Glacier Bay hydrophone recording](https://www.nps.gov/glba/learn/nature/soundclips.htm), NPS / C. Gabriele, 22 June 2020, possible humpback whale mother/calf vocals with harbor seal, MP3 transcode. An atmospheric recording, not a claim of a local species census.
- [Ocean, Olympic National Park](https://www.nps.gov/subjects/sound/sounds-ocean.htm), NPS field recording, MP3 with short fades for looping at the surface.
