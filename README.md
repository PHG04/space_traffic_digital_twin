# Space Traffic Digital Twin

A digital twin of low Earth orbit: a software copy of the real satellite population,
synchronised with public tracking data, that can run ahead of the wall clock to find
close approaches before they happen and rehearse the maneuver that avoids them.

The repo contains **two implementations sharing one architecture**:

| | Where | Stack | Role |
|---|---|---|---|
| **Browser twin** | [`web/`](web/) | satellite.js (SGP4), Three.js, no build step | The demo, with live data. |
| **Research sim** | [`src/`](src/) + [`dashboard/`](dashboard/) | Python, NumPy/SciPy, Poliastro, Dash | The original prototype the twin grew from. |

**▶ Try it: [pierregathy.com/projects/space-traffic-digital-twin](https://pierregathy.com/projects/space-traffic-digital-twin.html)**

## The demo in five steps

1. **The sky.** Every active satellite in low Earth orbit that CelesTrak publishes, about
   15,000, placed with SGP4 in your browser.
2. **Copy it.** The globe gets its own clock, so it can run up to three hours ahead.
3. **Predict.** The browser compares every satellite with every other for the next three
   hours. It marks each pass closer than 5 km and lists the closest five, which you can watch.
4. **Act.** Change one satellite's speed by a few centimeters per second and see the new miss
   distance, the rough odds, and whether the new path comes close to anything else.
5. **Explore.** Change the playback speed, find a satellite by name, set the warning distance,
   and add tracking error to see which warnings the copy would miss or invent. That is the
   question the Python project started with.

## Running the browser twin locally

```bash
cd web
python -m http.server 8000   # any static server works; file:// won't (ES modules)
# open http://localhost:8000
```

There is no build step, and the libraries are in `web/js/vendor/`.

### Where the orbits come from

The page downloads the catalog from CelesTrak itself. CelesTrak allows one download per
address after each update, every two hours, so the browser keeps its copy for that long.
If CelesTrak refuses, the page tries these in order:

1. a cached copy at `pierregathy.com/api/orbits`
2. the visitor's last copy or `web/data/orbits.csv`, whichever is newer

CelesTrak can take 15 seconds to answer. After 1.5 seconds the page starts with its newest copy
and switches when the live orbits arrive. The line under the globe says how old the orbits are. To refresh the bundled copy:

```bash
curl --compressed --fail https://pierregathy.com/api/orbits -o web/data/orbits.csv
```

The CSV format matters. Satellites launched since mid-2026 have catalog numbers above 99999,
which do not fit in the older two-line format, so a two-line feed leaves them out.

### Two copies of these files

`web/js`, `web/css/digital-twin.css` and `web/data` are also in the website repo under
`assets/js`, `assets/css` and `assets/data`. Change them in one place and copy them to the other.

## Architecture

| Python | Browser | Job |
|---|---|---|
| `src/orbital_mechanics/` | `twin-core.js`: `parseCatalog`, `stateAt` | Kepler and J2 in Python, SGP4 in the browser |
| `src/conjunction_detection/` | `twin-core.js`: `findPasses`, `closest` | KD-tree in Python, 3D grid in the browser. The browser solves for the closest approach between time steps, so a fast crossing is not skipped |
| `src/risk_assessment/` | `twin-core.js`: `odds` | Rough collision odds from the miss distance and the time ahead |
| `src/sensor_simulation/` | `digital-twin.js`: `showWarnings` | Tracking error and the warnings it changes |
| | `twin-core.js`: `push` | Avoidance maneuvers with the Clohessy–Wiltshire equations |
| | `twin-worker.js` | Runs the math on up to three background threads |
| `dashboard/app.py` | `digital-twin.js` | The view and the controls |

### Accuracy

Checked on December 26, 2026 against the Python `sgp4` package and a KD-tree search, over ten
minutes and 15,585 satellites. Both found the same 239 passes closer than 5 km. Distances
differed by at most 2.2 m and times by at most 6 ms. For a push of 15 cm/s, the shift after two
hours was within 0.4% of a numerical integration with J2 for 95% of 300 satellites.

## Running the Python sim

```bash
pip install -r requirements.txt
python demo.py                 # console walkthrough on synthetic satellites, offline
python dashboard/app.py        # Dash dashboard at http://localhost:8050
```

The dashboard can enrich the view with live positions for a handful of well-known
satellites via the N2YO API — set `N2YO_API_KEY` in your environment (see
`.env.example`, free tier at n2yo.com). Without a key it falls back to simulated
positions. Configuration knobs (thresholds, fleet size, time step) live in
`config/config.yaml`.

## Data sources

- **CelesTrak GP elements** (https://celestrak.org), as CSV. The demo keeps satellites that
  make 11 to 17 orbits a day.
- **SGP4** via [satellite.js](https://github.com/shashwatak/satellite-js) — the
  standard propagator for exactly this data.
- **Natural Earth 110m** coastlines (public domain), drawn onto the globe texture.

## Honest limitations

This is a working prototype built to demonstrate the architecture, not an
operational screening system:

- Screening uses point estimates; an operational system propagates full covariance
  and computes Pc from the joint uncertainty ellipsoid (Foster, Chan, Alfano…).
  The probabilities shown are order-of-magnitude indicators on a deliberately
  conservative ~km-scale sigma, which is honest for public GP data.
- The catalog covers active satellites only. Debris and dead satellites are left out.
- Pairs that move slower than 0.15 km/s relative to each other are skipped, because they are
  docked or flying in formation.
- GP elements are themselves km-accurate and degrade over days; the demo shows the
  data age rather than pretending otherwise.
- The Python sim's propagators are Kepler/J2 on osculating elements — fine for
  conjunction-rate studies on synthetic fleets, not for flying real TLEs (that's
  what SGP4 is for, which is why the browser twin uses it).
