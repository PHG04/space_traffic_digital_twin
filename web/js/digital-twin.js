// Space traffic digital twin: the page side. Draws the globe and runs the five steps.
//
// The same files are kept in two repositories, so change one and copy it to the other:
//   PHG04/space_traffic_digital_twin   web/js, web/css, web/data
//   PHG04/website                      assets/js, assets/css, assets/data
//
//   twin-core.js     orbits, close passes, pushes and odds. No page access.
//   twin-worker.js   runs twin-core.js in the background.
//   digital-twin.js  this file.
import * as THREE from "./vendor/three.module.min.js";
import { gstime } from "./vendor/satellite.js";
import { R_EARTH, SCREEN_KM, GROUPS, makeSat, stateAt, push, closest, odds } from "./twin-core.js";

const CELESTRAK = "https://celestrak.org/NORAD/elements/gp.php?GROUP=active&FORMAT=csv";
const HOUR = 36e5, SPAN = 3 * HOUR, FRAME = 60000;   // positions are calculated once a minute and joined by curves
const EARTH = R_EARTH / 1000;                        // scene units are 1,000 km
const FAMOUS = { 25544: "ISS", 48274: "Tiangong", 20580: "Hubble" };
const STEPS = { sky: "The sky", copy: "Copy it", predict: "Predict", act: "Act", explore: "Explore" };
const BLUE = 0x7fa6ff, PALE = 0xe4edff, AMBER = 0xf2ae55, ROSE = 0xff7078;

const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const ease = k => 1 - (1 - k) ** 3;
const count = n => Math.round(n).toLocaleString("en-US");
const text = s => String(s).replace(/[&<>"]/g, c => `&#${c.charCodeAt(0)};`);
const clock = (t, seconds) => new Date(t).toISOString().slice(11, seconds ? 19 : 16);
const distance = km => km < 1 ? `${count(km * 1000)} m` : `${km.toFixed(1)} km`;
function duration(ms) {
  const m = Math.round(Math.abs(ms) / 60000), h = Math.floor(m / 60);
  return h ? `${h} h${m % 60 ? ` ${m % 60} min` : ""}` : m ? `${m} min` : "under a minute";
}
function chance(p) {
  if (p < 1e-9) return "under 1 in a billion";
  const n = 1 / p, round = 10 ** Math.floor(Math.log10(n) - 1);
  const v = Math.round(n / round) * round;
  return v >= 1e6 ? `1 in ${+(v / 1e6).toPrecision(2)} million` : `1 in ${count(v)}`;
}
// SGP4's axes to the scene's axes.
const toScene = (s, v = new THREE.Vector3()) => v.set(s[0] / 1000, s[2] / 1000, -s[1] / 1000);

// ---- Catalog ----------------------------------------------------------------

async function get(url, wait) {
  const r = await fetch(url, { signal: AbortSignal.timeout(wait) });
  if (!r.ok) throw new Error(`${r.status} from ${url}`);
  const body = await r.text();
  if (!body.includes("NORAD_CAT_ID")) throw new Error(`no catalog at ${url}`);
  return body;
}
const stamp = body => Date.parse(body.slice(10, body.indexOf("\n")));

// CelesTrak allows one download per address after each update, every 2 hours, so a fresh copy is reused.
// If it refuses, the site's own copy is next. CelesTrak can also be very slow, so after 1.5 seconds the page
// starts with the newer of the visitor's last copy and the bundled one, and `late` gets the live one.
async function loadCatalog({ feed, snapshot, late }) {
  const shelf = await globalThis.caches?.open("orbits").catch(() => null);
  const saved = await shelf?.match(CELESTRAK).then(r => r?.text()).catch(() => null);
  if (saved && Date.now() - stamp(saved) < 2 * HOUR) return { body: saved, live: true };
  const fresh = (async () => {
    for (const [url, wait] of [[CELESTRAK, 30000], [feed, 55000]]) {
      if (!url) continue;
      try {
        let body = await get(url, wait);
        if (!body.startsWith("# fetched")) body = `# fetched ${new Date().toISOString()}\n${body}`;
        shelf?.put(CELESTRAK, new Response(body)).catch(() => {});
        return { body, live: Date.now() - stamp(body) < 24 * HOUR };
      } catch (error) { console.info("[digital twin]", error.message); }
    }
    return null;
  })();
  let arrived = null;
  fresh.then(got => { arrived = got; });
  const first = await Promise.race([fresh, new Promise(done => setTimeout(done, 1500))]);
  if (first) return first;
  const bundled = await get(snapshot, 30000).catch(() => null);
  const body = [saved, bundled].filter(Boolean).sort((a, b) => stamp(b) - stamp(a))[0];
  if (arrived || !body) return arrived || fresh;
  fresh.then(got => late(got && stamp(got.body) > stamp(body) ? got : null));
  return { body, live: false };
}

// ---- Scene ------------------------------------------------------------------

// Direction of the sun in SGP4's axes. Good to a hundredth of a degree.
function sunAt(t) {
  const d = t / 864e5 + 2440587.5 - 2451545, rad = Math.PI / 180;
  const g = (357.529 + 0.98560028 * d) * rad, l = (280.459 + 0.98564736 * d + 1.915 * Math.sin(g) + 0.02 * Math.sin(2 * g)) * rad, e = 23.439 * rad;
  return toScene([Math.cos(l), Math.cos(e) * Math.sin(l), Math.sin(e) * Math.sin(l)]).normalize();
}

// White is land. The shader smooths the pixels and draws the coast.
function landTexture(polys) {
  const c = document.createElement("canvas"), g = c.getContext("2d");
  c.width = 4096; c.height = 2048;
  g.fillStyle = "#000"; g.fillRect(0, 0, c.width, c.height);
  g.fillStyle = "#fff";
  for (const poly of polys) {
    g.beginPath();
    for (let k = 0; k < poly.length; k += 2) g.lineTo((poly[k] + 180) / 360 * c.width, (90 - poly[k + 1]) / 180 * c.height);
    g.closePath(); g.fill();
  }
  const map = new THREE.CanvasTexture(c);
  map.anisotropy = 8;
  return map;
}

function makeScene(canvas) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(38, 1, 0.1, 100);
  const sun = { value: new THREE.Vector3(1, 0, 0) }, dpr = { value: 1 };

  const blank = new THREE.DataTexture(new Uint8Array([0, 0, 0, 255]), 1, 1); blank.needsUpdate = true;
  const earth = new THREE.Mesh(new THREE.SphereGeometry(EARTH, 128, 96), new THREE.ShaderMaterial({
    uniforms: { sun, land: { value: blank } },
    vertexShader: `varying vec2 at; varying vec3 n, eye;
      void main() { at = uv; vec4 w = modelMatrix * vec4(position, 1.); n = normalize(w.xyz); eye = normalize(cameraPosition - w.xyz); gl_Position = projectionMatrix * viewMatrix * w; }`,
    fragmentShader: `uniform sampler2D land; uniform vec3 sun; varying vec2 at; varying vec3 n, eye;
      float smoothLand() {
        vec2 size = vec2(4096., 2048.), p = at * size - .5, f = fract(p), i = p - f;
        vec2 w0 = (1. - f) * (1. - f) * (1. - f) / 6., w1 = (4. - 6. * f * f + 3. * f * f * f) / 6., w3 = f * f * f / 6., w2 = 1. - w0 - w1 - w3;
        vec2 a = w0 + w1, b = w2 + w3, u = (i - .5 + w1 / a) / size, v = (i + 1.5 + w3 / b) / size;
        return a.y * (a.x * texture2D(land, u).r + b.x * texture2D(land, vec2(v.x, u.y)).r) + b.y * (a.x * texture2D(land, vec2(u.x, v.y)).r + b.x * texture2D(land, v).r);
      }
      void main() {
        float s = smoothLand(), w = max(fwidth(s), .02), m = smoothstep(.5 - w, .5 + w, s), coast = m * (1. - smoothstep(.5, .5 + 2.5 * w, s));
        float day = smoothstep(-.12, .9, dot(normalize(n), sun));
        vec3 sea = mix(vec3(.030, .043, .070), vec3(.085, .155, .330), day);
        vec3 ground = mix(vec3(.080, .112, .185), vec3(.245, .390, .720), day);
        vec3 c = mix(sea, ground, m) + vec3(.10, .15, .26) * coast * (.25 + .55 * day);
        c += vec3(.20, .33, .66) * pow(1. - max(dot(normalize(n), normalize(eye)), 0.), 3.5) * (.10 + .55 * day);
        gl_FragColor = vec4(c, 1.);
      }`,
  }));
  scene.add(earth);

  // A thin layer of air, brighter on the day side.
  const air = new THREE.Mesh(new THREE.SphereGeometry(EARTH * 1.09, 96, 64), new THREE.ShaderMaterial({
    uniforms: { sun }, transparent: true, depthWrite: false, side: THREE.BackSide, blending: THREE.AdditiveBlending,
    vertexShader: "varying vec3 w; void main() { w = (modelMatrix * vec4(position, 1.)).xyz; gl_Position = projectionMatrix * viewMatrix * vec4(w, 1.); }",
    fragmentShader: `uniform vec3 sun; varying vec3 w;
      void main() {
        vec3 d = normalize(w - cameraPosition), p = cameraPosition + d * max(0., -dot(cameraPosition, d));
        float up = max(0., length(p) - ${EARTH.toFixed(3)});
        float edge = 1. - smoothstep(.35, .55, up);
        gl_FragColor = vec4(.32, .50, 1., exp(-up * 9.) * edge * (.10 + .50 * smoothstep(-.4, .8, dot(normalize(p), sun))));
      }`,
  }));
  scene.add(air);

  // Every satellite. The graphics card joins the two nearest calculated positions with a cubic curve.
  const dots = new THREE.Points(new THREE.BufferGeometry(), new THREE.ShaderMaterial({
    uniforms: { sun, dpr, k: { value: 0 }, only: { value: -1 }, faint: { value: 1 } }, transparent: true, depthWrite: false,
    vertexShader: `attribute vec3 pa, va, pb, vb; attribute float kind; uniform vec3 sun; uniform float k, dpr, only, faint; varying vec4 c;
      void main() {
        float k2 = k * k, k3 = k2 * k, h = ${(FRAME / 1000).toFixed(1)};
        vec3 p = (2. * k3 - 3. * k2 + 1.) * pa + (k3 - 2. * k2 + k) * h * va + (3. * k2 - 2. * k3) * pb + (k3 - k2) * h * vb;
        vec4 v = viewMatrix * vec4(p, 1.);
        gl_Position = projectionMatrix * v;
        bool shown = only < -.5 || abs(kind - only) < .5;
        float along = dot(p, sun);
        float shade = along < 0. && length(p - along * sun) < ${EARTH.toFixed(3)} ? .5 : 1.;
        c = vec4(kind < .5 ? vec3(.50, .66, 1.) : vec3(.90, .94, 1.), (shown ? .92 : .10) * shade * faint);
        gl_PointSize = dpr * clamp(46. / -v.z, 1.9, 5.);
      }`,
    fragmentShader: "varying vec4 c; void main() { float r = length(gl_PointCoord - .5); gl_FragColor = vec4(c.rgb, c.a * smoothstep(.5, .3, r)); }",
  }));
  dots.frustumCulled = false; dots.visible = false;
  scene.add(dots);

  // Where the close passes happen. One grows as the copy reaches its time.
  const spots = new THREE.Points(new THREE.BufferGeometry(), new THREE.ShaderMaterial({
    uniforms: { dpr, now: { value: 0 }, within: { value: 5 }, base: { value: .8 }, reach: { value: 20 } }, transparent: true, depthWrite: false,
    vertexShader: `attribute float at, km, mark; uniform float now, within, base, reach, dpr; varying vec4 c;
      void main() {
        vec4 v = viewMatrix * vec4(position, 1.);
        gl_Position = projectionMatrix * v;
        float near = 1. - smoothstep(0., reach, abs(at - now));
        bool shown = km < within || mark > 1.5;
        c = vec4(mark > 1.5 ? vec3(.77, .80, .85) : mark > .5 ? vec3(1., .44, .47) : vec3(.95, .68, .33), shown ? max(base, near) : 0.);
        gl_PointSize = shown ? dpr * (clamp(34. / -v.z, 1.8, 4.) + 7. * near) : 0.;
      }`,
    fragmentShader: "varying vec4 c; void main() { float r = length(gl_PointCoord - .5); gl_FragColor = vec4(c.rgb, c.a * smoothstep(.5, .3, r)); }",
  }));
  spots.frustumCulled = false; spots.visible = false;
  scene.add(spots);

  // One close pass, drawn around its own origin so that meters stay exact.
  const pass = new THREE.Group(); pass.visible = false; scene.add(pass);
  const line = (color, opacity, points, dashed) => {
    const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(points * 3), 3));
    const l = new THREE.Line(g, dashed ? new THREE.LineDashedMaterial({ color, opacity, transparent: true, dashSize: 1, gapSize: 1 }) : new THREE.LineBasicMaterial({ color, opacity, transparent: true }));
    l.frustumCulled = false; return l;
  };
  const before = line(PALE, .4, 97, true), pathA = line(BLUE, .8, 97), pathB = line(PALE, .8, 97), gap = line(AMBER, 1, 2);
  const pairGeo = new THREE.BufferGeometry(); pairGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(6), 3));
  pairGeo.setAttribute("color", new THREE.BufferAttribute(new Float32Array([...new THREE.Color(BLUE).toArray(), ...new THREE.Color(PALE).toArray()]), 3));
  const pair = new THREE.Points(pairGeo, new THREE.ShaderMaterial({
    uniforms: { dpr }, transparent: true, depthTest: false,
    vertexShader: "attribute vec3 color; uniform float dpr; varying vec3 c; void main() { c = color; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); gl_PointSize = 13. * dpr; }",
    fragmentShader: "varying vec3 c; void main() { float r = length(gl_PointCoord - .5); gl_FragColor = vec4(pow(c, vec3(.4545)), smoothstep(.5, .42, r)); }",
  }));
  pair.frustumCulled = false;
  pass.add(before, pathA, pathB, gap, pair);

  // The orbit of a satellite someone picked, and how far the ISS moves when the copy runs ahead.
  const orbit = line(PALE, .55, 181), trail = line(AMBER, .9, 121);
  orbit.visible = trail.visible = false;
  scene.add(orbit, trail);
  return { renderer, scene, camera, earth, dots, spots, pass, before, pathA, pathB, gap, pair, orbit, trail, sun, dpr };
}

// ---- Camera -----------------------------------------------------------------

function makeCamera(camera, canvas, still) {
  const c = { target: new THREE.Vector3(), away: 26, az: 0, el: 0.35, move: null, touched: false };
  const limits = () => c.target.lengthSq() > 1 ? [0.0004, 30] : [8.4, 60];
  const place = () => {
    const e = Math.cos(c.el);
    camera.position.set(c.target.x + c.away * e * Math.sin(c.az), c.target.y + c.away * Math.sin(c.el), c.target.z + c.away * e * Math.cos(c.az));
    camera.near = Math.max(c.away * 0.02, 1e-5); camera.far = Math.max(c.away * 4, 40);
    camera.updateProjectionMatrix(); camera.lookAt(c.target);
  };
  c.angles = d => [Math.atan2(d.x, d.z), Math.asin(clamp(d.y / d.length(), -1, 1))];
  c.go = (target, away, dir, ms = 1100) => {
    const [az, el] = dir ? c.angles(dir) : [c.az, c.el], turn = Math.atan2(Math.sin(az - c.az), Math.cos(az - c.az));
    c.move = { from: [c.target.clone(), c.away, c.az, c.el], to: [target.clone(), away, c.az + turn, clamp(el, -1.4, 1.4)], start: performance.now(), ms: still ? 1 : ms };
  };
  c.tick = now => {
    if (c.move) {
      const { from, to, start, ms } = c.move, k = clamp((now - start) / ms, 0, 1), s = k * k * (3 - 2 * k);
      c.target.lerpVectors(from[0], to[0], s);
      c.away = from[1] * (to[1] / from[1]) ** s;
      c.az = from[2] + (to[2] - from[2]) * s; c.el = from[3] + (to[3] - from[3]) * s;
      if (k === 1) c.move = null;
    }
    place();
  };
  c.zoom = by => { c.move = null; const [a, b] = limits(); c.away = clamp(c.away * by, a, b); };
  c.turn = (x, y) => { c.move = null; c.az -= x; c.el = clamp(c.el + y, -1.4, 1.4); };

  // One finger turns sideways and still lets the page scroll. Two fingers zoom.
  const fingers = new Map(); let spread = 0, moved = 0;
  canvas.addEventListener("pointerdown", e => { fingers.set(e.pointerId, [e.clientX, e.clientY]); canvas.setPointerCapture(e.pointerId); moved = fingers.size > 1 ? 99 : 0; spread = 0; });
  canvas.addEventListener("pointermove", e => {
    const was = fingers.get(e.pointerId); if (!was) return;
    const dx = e.clientX - was[0], dy = e.clientY - was[1]; moved += Math.abs(dx) + Math.abs(dy);
    fingers.set(e.pointerId, [e.clientX, e.clientY]);
    if (fingers.size === 1 && moved > 4) c.turn(dx * 0.006, dy * 0.006);
    if (fingers.size === 2) { const [a, b] = [...fingers.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]); if (spread) c.zoom(spread / d); spread = d; }
  });
  canvas.addEventListener("pointerup", e => { if (fingers.delete(e.pointerId) && moved < 5) c.onpick?.(e); });
  canvas.addEventListener("pointercancel", e => fingers.delete(e.pointerId));
  // A plain wheel scrolls the page. Pinching a trackpad, or Ctrl and the wheel, zooms.
  canvas.addEventListener("wheel", e => { if (!e.ctrlKey && !e.metaKey) return; e.preventDefault(); c.zoom(Math.exp(e.deltaY * 0.004)); }, { passive: false });
  canvas.addEventListener("keydown", e => {
    const act = { ArrowLeft: () => c.turn(-0.12, 0), ArrowRight: () => c.turn(0.12, 0), ArrowUp: () => c.turn(0, 0.1), ArrowDown: () => c.turn(0, -0.1), "+": () => c.zoom(0.8), "=": () => c.zoom(0.8), "-": () => c.zoom(1.25) }[e.key];
    if (act) { e.preventDefault(); act(); }
  });
  return c;
}

// ---- Page -------------------------------------------------------------------

const PAGE = `
  <div class="twin__steps" role="group" aria-label="Steps">${Object.entries(STEPS).map(([id, name]) => `<button type="button" data-step="${id}">${name}</button>`).join("")}</div>
  <div class="twin__stage">
    <div class="twin__view">
      <canvas tabindex="0" role="img" aria-label="Globe with every active satellite in low Earth orbit. Arrow keys turn it, plus and minus zoom."></canvas>
      <div class="twin__names" aria-hidden="true"></div>
      <p class="twin__wait" role="status">Getting today’s orbits</p>
      <div class="twin__zoom"><button type="button" data-zoom="0.7" aria-label="Zoom in">+</button><button type="button" data-zoom="1.4" aria-label="Zoom out">−</button><button type="button" data-home hidden>Whole Earth</button></div>
    </div>
    <div class="twin__panel" tabindex="-1"></div>
    <div class="twin__time">
      <p><span data-clock></span> <span class="twin__soft" data-ahead></span></p>
      <label class="twin__ahead"><span class="twin__hide">Minutes ahead of now</span><input type="range" min="0" max="180" step="any" value="0" data-time></label>
      <button type="button" data-now>Back to now</button>
    </div>
  </div>
  <p class="twin__foot"></p>`;

export function startDigitalTwin(root) {
  const feed = root.dataset.twinFeed || "", data = root.dataset.twinData;
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  root.classList.add("twin");
  root.innerHTML = PAGE;
  const $ = q => root.querySelector(q), $$ = q => [...root.querySelectorAll(q)];
  const canvas = $("canvas"), panel = $(".twin__panel"), names = $(".twin__names"), wait = $(".twin__wait"), slider = $("[data-time]");

  let gl;
  try { gl = makeScene(canvas); } catch (error) {
    wait.textContent = "This demo needs WebGL, which your browser has turned off.";
    console.info("[digital twin]", error);
    return;
  }
  const cam = makeCamera(gl.camera, canvas, still);
  { const s = sunAt(Date.now()); cam.az = Math.atan2(s.x, s.z) + 0.7; }
  fetch(`${data}land-110m.json`).then(r => r.json()).then(land => { gl.earth.material.uniforms.land.value = landTexture(land.polys); }).catch(() => {});

  const S = {
    step: "sky", t: Date.now(), speed: 1, only: -1, within: 5, error: 0,
    cat: null, live: false, passes: null, scan: null, pick: null, chosen: null, burn: null, after: null, play: null,
  };
  const now = () => Date.now();

  const frames = new Map();
  // ---- Workers: the first also calculates the positions, the others only share the search.
  const crew = Array.from({ length: clamp((navigator.hardwareConcurrency || 4) - 1, 1, 3) }, () => new Worker(new URL("./twin-worker.js", import.meta.url), { type: "module" }));
  const asks = new Map(); let askId = 0, ready = 0;
  const orbitsOf = index => new Promise(done => { asks.set(++askId, done); crew[0].postMessage({ type: "orbits", ask: askId, index }); });
  crew.forEach((worker, w) => {
    worker.onmessage = ({ data: m }) => {
      if (m.type === "loaded") { if (w === 0) onCatalog(m); if (++ready === crew.length) search(); }
      if (m.type === "failed") wait.textContent = "The orbits could not be read. Reload the page to try again.";
      if (m.type === "frame") onFrame(m);
      if (m.type === "orbits") { asks.get(m.ask)(m.omms.map(makeSat)); asks.delete(m.ask); }
      if (m.type === "progress" && m.id === S.scan?.id) { S.scan.done[m.part] = m.done; S.scan.found[m.part] = m.found; showProgress(); }
      if (m.type === "passes" && m.id === S.scan?.id) onPasses(m);
    };
    worker.onerror = () => { wait.hidden = false; wait.textContent = "This demo needs a newer browser."; };
  });

  async function boot() {
    const got = await loadCatalog({ feed, snapshot: `${data}orbits.csv`, late });
    if (!got) { wait.textContent = "The orbits did not load. Check your connection and reload the page."; return; }
    use(got);
  }
  function use(got) {
    S.live = got.live; S.scan = null; S.passes = null; ready = 0;
    crew.forEach(w => w.postMessage({ type: "load", text: got.body }));
  }
  // Live orbits that arrive after the page has started. Someone already looking at a pass gets to choose.
  function late(got) {
    if (got && (S.step === "sky" || S.step === "copy")) return use(got);
    S.newer = got; S.refused = !got;
    if (S.cat) showSource();
  }

  function onCatalog(m) {
    const n = m.names.length, g = gl.dots.geometry;
    S.cat = { ...m, n, famous: Object.keys(FAMOUS).map(id => m.ids.indexOf(+id)).filter(i => i >= 0) };
    S.cat.sizes = GROUPS.map((_, k) => m.groups.reduce((sum, v) => sum + (v === k), 0));
    for (const a of ["pa", "va", "pb", "vb"]) g.setAttribute(a, new THREE.BufferAttribute(new Float32Array(n * 3), 3).setUsage(THREE.DynamicDrawUsage));
    g.setAttribute("position", g.attributes.pa);
    g.setAttribute("kind", new THREE.BufferAttribute(Float32Array.from(m.groups), 1));
    tags.forEach((el, key) => { if (key.startsWith("f")) { el.remove(); tags.delete(key); } });
    S.cat.famous.forEach(i => label(`f${i}`, FAMOUS[m.ids[i]]));
    orbitsOf(S.cat.famous).then(sats => { S.famous = sats; });
    frames.clear(); drawn = null; unpick();
    showSource();
    show(S.step);
  }
  function showSource() {
    const m = S.cat, age = now() - m.fetchedAt;
    $(".twin__foot").innerHTML = `${S.live ? `Orbits from <a href="https://celestrak.org">CelesTrak</a>, downloaded ${age < 90000 ? "just now" : `${duration(age)} ago`}.`
      : `${S.newer ? "These" : `CelesTrak ${S.refused ? "was not available" : "has not answered yet"}, so these`} orbits are a copy from ${new Date(m.fetchedAt).toLocaleDateString("en-US", { month: "long", day: "numeric", year: "numeric" })}.`} Debris and inactive satellites are not included.${S.newer ? ' <button type="button" data-newer>Use the live orbits, which have just arrived</button>' : ""}`;
  }

  // ---- Positions
  let busy = null, drawn = null;
  function onFrame(m) { busy = null; if (m.pos.length !== S.cat.n * 3) return; frames.set(m.k, m); for (const k of frames.keys()) if (Math.abs(k - Math.floor(S.t / FRAME)) > 4) frames.delete(k); }
  function positions() {
    const k = Math.floor(S.t / FRAME), a = frames.get(k), b = frames.get(k + 1);
    if (!busy) for (const want of [k, k + 1, k + 2, k + 3]) if (!frames.has(want)) { busy = want; crew[0].postMessage({ type: "frame", k: want, t: want * FRAME }); break; }
    if (a && b && drawn !== k) {
      const g = gl.dots.geometry.attributes;
      for (const [name, from] of [["pa", a.pos], ["va", a.vel], ["pb", b.pos], ["vb", b.vel]]) { g[name].array = from; g[name].needsUpdate = true; }
      drawn = k; gl.dots.visible = true; wait.hidden = true;
    }
    gl.dots.material.uniforms.k.value = clamp(S.t / FRAME - drawn, 0, 1);
  }
  // One satellite's drawn position, for names and picking.
  function dotAt(i, v) {
    const g = gl.dots.geometry.attributes, k = gl.dots.material.uniforms.k.value, k2 = k * k, k3 = k2 * k, h = FRAME / 1000, o = i * 3;
    const f = [2 * k3 - 3 * k2 + 1, (k3 - 2 * k2 + k) * h, 3 * k2 - 2 * k3, (k3 - k2) * h], at = q => f[0] * g.pa.array[q] + f[1] * g.va.array[q] + f[2] * g.pb.array[q] + f[3] * g.vb.array[q];
    return v.set(at(o), at(o + 1), at(o + 2));
  }

  // ---- Close passes
  let scanId = 0;
  function search() {
    const t0 = now();
    S.passes = null; S.chosen = null; S.burn = null; gl.spots.visible = false; gl.pass.visible = false; S.play = null;
    S.scan = { id: ++scanId, t0, done: crew.map(() => 0), found: crew.map(() => 0), parts: [] };
    crew.forEach((w, part) => w.postMessage({ type: "scan", id: scanId, part, t0: t0 + part * SPAN / crew.length, span: SPAN / crew.length }));
    if (S.step === "predict") show("predict");
  }
  function onPasses(m) {
    S.scan.parts.push(m);
    if (S.scan.parts.length < crew.length) return;
    const all = S.scan.parts.flatMap(part => part.passes.map((p, k) => ({ ...p, spot: part.spots.subarray(k * 3, k * 3 + 3) }))).sort((a, b) => a.km - b.km);
    const g = gl.spots.geometry, u = Math.sqrt(2);
    const bell = () => Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());
    all.forEach(p => { p.e1 = bell() * u; p.e2 = bell() * u; });
    g.setAttribute("position", new THREE.BufferAttribute(Float32Array.from(all.flatMap(p => [...p.spot])), 3));
    g.setAttribute("at", new THREE.BufferAttribute(Float32Array.from(all, p => (p.t - S.scan.t0) / 1000), 1));
    g.setAttribute("km", new THREE.BufferAttribute(Float32Array.from(all, p => p.km), 1));
    g.setAttribute("mark", new THREE.BufferAttribute(new Float32Array(all.length), 1));
    S.passes = all;
    if (S.step !== "sky" && S.step !== "copy") show(S.step);
  }
  const within = km => { let k = 0; while (k < S.passes.length && S.passes[k].km < km) k++; return k; };
  // The closest pass of each pair, nearest first.
  function best(limit, least = 0) {
    const seen = new Set(), out = [];
    for (const p of S.passes) {
      const key = `${p.i}-${p.j}`;
      if (seen.has(key) || p.t - now() < least) continue;
      seen.add(key); out.push(p);
      if (out.length === limit) break;
    }
    return out;
  }

  // ---- One pass, up close
  async function choose(p, { replay } = {}) {
    if (S.chosen?.p !== p) {
      S.chosen = null; S.burn = null; S.after = null;
      const mates = S.passes.filter(q => q !== p && (q.i === p.i || q.j === p.i)).map(q => ({ t: q.t, k: q.i === p.i ? q.j : q.i }));
      const [a, b, ...others] = await orbitsOf([p.i, p.j, ...mates.map(q => q.k)]);
      S.chosen = { p, a, b, mates: mates.map((q, k) => ({ ...q, sat: others[k] })), burnAt: now() };
    }
    unpick();
    drawPass();
    if (replay !== false) playPass();
  }
  const state = new Float64Array(6), other = new Float64Array(6);
  function drawPass() {
    const { p, a, b } = S.chosen, hit = S.after || { t: p.t, km: p.km };
    stateAt(a, p.t, state); stateAt(b, p.t, other);
    const origin = [0, 1, 2].map(k => (state[k] + other[k]) / 2);
    const seconds = clamp(100 / p.speed, 6, 90), n = 97;
    S.chosen.origin = origin; S.chosen.seconds = seconds;
    toScene(origin, gl.pass.position);
    const write = (line, sat, burn) => {
      const at = line.geometry.attributes.position;
      for (let k = 0; k < n; k++) {
        // Points crowd together around the pass, where the camera goes closest.
        const q = k / (n - 1) * 2 - 1, t = hit.t + q ** 3 * seconds * 1000;
        stateAt(sat, t, state); push(state, t, burn);
        at.setXYZ(k, (state[0] - origin[0]) / 1000, (state[2] - origin[2]) / 1000, -(state[1] - origin[1]) / 1000);
      }
      at.needsUpdate = true;
    };
    write(gl.pathA, a, S.burn); write(gl.pathB, b, null);
    gl.before.visible = !!S.burn;
    if (S.burn) {
      write(gl.before, a, null); gl.before.computeLineDistances();
      gl.before.material.dashSize = gl.before.material.gapSize = Math.max(hit.km, p.km) / 1000 * 0.12;
    }
    gl.pass.visible = true;
  }
  function pairNow() {
    const { a, b, origin } = S.chosen;
    stateAt(a, S.t, state); push(state, S.t, S.burn); stateAt(b, S.t, other);
    const at = gl.pair.geometry.attributes.position, link = gl.gap.geometry.attributes.position;
    [state, other].forEach((s, k) => { const v = [(s[0] - origin[0]) / 1000, (s[2] - origin[2]) / 1000, -(s[1] - origin[1]) / 1000]; at.setXYZ(k, ...v); link.setXYZ(k, ...v); });
    at.needsUpdate = link.needsUpdate = true;
    return Math.hypot(state[0] - other[0], state[1] - other[1], state[2] - other[2]);
  }
  // Look across the gap, not along it, and from the side away from Earth.
  function viewOf(t) {
    const { a, b } = S.chosen;
    stateAt(a, t, state); push(state, t, S.burn); stateAt(b, t, other);
    const pa = toScene(state), pb = toScene(other), up = pa.clone().normalize(), gap = pb.clone().sub(pa).normalize();
    const side = new THREE.Vector3().crossVectors(gap, up); if (side.lengthSq() < 0.01) side.crossVectors(gap, toScene([state[3], state[4], state[5]]).normalize()); side.normalize();
    const dir = up.clone().multiplyScalar(0.75).addScaledVector(side, 0.65);
    return { middle: pa.add(pb).multiplyScalar(0.5), dir: dir.addScaledVector(gap, -dir.dot(gap)).normalize() };
  }
  const closeUp = km => Math.max(km, 0.05) / 1000 * 4.2;
  function playPass() {
    const { p, seconds } = S.chosen, hit = S.after || p, v = viewOf(hit.t);
    S.speed = 0;
    if (still) { S.t = hit.t; cam.go(v.middle, closeUp(hit.km), v.dir); S.play = null; return; }
    S.play = { start: performance.now() + 1100, t: hit.t, from: hit.t - seconds * 1000, zoomed: false };
    S.t = S.play.from;
    cam.go(v.middle, clamp(p.speed * seconds / 1000 * 2.4, 0.05, 0.6), v.dir);
  }
  function runPlay(time) {
    const { start, t, from } = S.play, k = clamp((time - start) / 3800, 0, 1);
    S.t = from + (t - from) * (1 - (1 - k) ** 2.2);
    if (k > 0.62 && !S.play.zoomed) { S.play.zoomed = true; const v = viewOf(t); cam.go(v.middle, closeUp((S.after || S.chosen.p).km), v.dir, 2400); }
    if (k === 1) S.play = null;
  }
  function wholeEarth() { cam.go(new THREE.Vector3(), 26, cam.target.lengthSq() > 1 ? gl.camera.position.clone() : null); }

  function setPush(cms) {
    const { p, a, b, mates, burnAt } = S.chosen;
    S.play = null;
    S.burn = cms ? { t: burnAt, dv: cms / 1e5 } : null;
    S.after = cms ? closest(a, b, p.t, S.burn) : null;
    // Every other pass of this satellite within 10 km is known, and the push moves it by less than 6 km.
    S.next = cms ? mates.filter(q => q.t > burnAt).map(q => ({ ...closest(a, q.sat, q.t, S.burn), name: q.sat.name })).sort((x, y) => x.km - y.km)[0] : null;
    const hit = S.after || p;
    S.t = hit.t; drawPass();
    const v = viewOf(hit.t);
    cam.target.copy(v.middle); cam.away = closeUp(Math.max(hit.km, p.km)); cam.move = null;
    [cam.az, cam.el] = cam.angles(v.dir);
  }

  // ---- Names and picking
  const tags = new Map();
  function label(key, words, soft) {
    let el = tags.get(key);
    if (!el) { el = document.createElement("span"); el.hidden = true; names.append(el); tags.set(key, el); }
    if (el.textContent !== words) el.textContent = words;
    el.classList.toggle("twin__soft", !!soft);
    return el;
  }
  const v1 = new THREE.Vector3(), v2 = new THREE.Vector3(), v3 = new THREE.Vector3();
  function project(p) {
    // Hidden when Earth is in the way.
    v2.copy(p).sub(gl.camera.position); const far = v2.length(); v2.divideScalar(far);
    const along = -gl.camera.position.dot(v2), miss = v3.copy(gl.camera.position).addScaledVector(v2, along).length();
    if (along > 0 && along < far && miss < EARTH) return null;
    v3.copy(p).project(gl.camera);
    return v3.z > 1 || Math.abs(v3.x) > 1 || Math.abs(v3.y) > 1 ? null : [(v3.x + 1) / 2 * W, (1 - v3.y) / 2 * H];
  }
  function put(el, p, left) {
    const at = p && project(p);
    el.hidden = !at;
    if (!at) return;
    const w = el.offsetWidth, x = left || at[0] > W - w - 16 ? at[0] - 12 - w : at[0] + 12;
    el.style.transform = `translate(${clamp(x, 4, W - w - 4)}px, ${at[1] - 12}px)`;
  }
  async function pick(i) {
    const [sat] = await orbitsOf([i]), at = gl.orbit.geometry.attributes.position, period = 864e5 / +sat.omm.MEAN_MOTION;
    for (let k = 0; k < 181; k++) { stateAt(sat, S.t + (k / 180 - 0.5) * period, state); at.setXYZ(k, state[0] / 1000, state[2] / 1000, -state[1] / 1000); }
    at.needsUpdate = true; gl.orbit.visible = true; S.pick = { i, sat };
    stateAt(sat, S.t, state);
    return { up: Math.hypot(state[0], state[1], state[2]) - R_EARTH, speed: Math.hypot(state[3], state[4], state[5]) };
  }
  function unpick() { S.pick = null; gl.orbit.visible = false; const el = tags.get("pick"); if (el) el.hidden = true; }
  async function pickAndSay(i) {
    const s = await pick(i);
    label("pick", `${S.cat.names[i]}, ${count(s.up)} km up, ${s.speed.toFixed(1)} km/s`);
  }
  cam.onpick = e => {
    if (!S.cat || drawn === null || S.chosen && gl.pass.visible) return;
    const r = canvas.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top; let near = 18, hit = -1;
    for (let i = 0; i < S.cat.n; i++) {
      if (S.only >= 0 && S.cat.groups[i] !== S.only) continue;
      const at = project(dotAt(i, v1)); if (!at) continue;
      const d = Math.hypot(at[0] - x, at[1] - y); if (d < near) { near = d; hit = i; }
    }
    if (hit >= 0) pickAndSay(hit); else unpick();
  };

  // ---- Steps
  const groupButtons = () => `<div class="twin__groups" role="group" aria-label="Show one group">${GROUPS.map((g, k) =>
    `<button type="button" data-group="${k}" aria-pressed="${S.only === k}">${g} <span>${count(S.cat.sizes[k])}</span></button>`).join("")}</div>`;
  const row = (p, k) => `<li><button type="button" data-pass="${k}" aria-pressed="${S.chosen?.p === p}"><b>${distance(p.km)}</b><span>${text(S.cat.names[p.i])} and ${text(S.cat.names[p.j])}</span>
    <span class="twin__soft">${p.t > now() ? `in ${duration(p.t - now())}` : "passed"}, crossing at ${p.speed.toFixed(1)} km/s</span></button></li>`;
  const progress = () => S.scan ? S.scan.done.reduce((a, b) => a + b, 0) / S.scan.done.length : 0;
  let rows = [];

  const panels = {
    sky: () => `<h2>The sky right now</h2>
      <p>Each dot is an active satellite in low orbit. There are ${count(S.cat.n)}, and your browser works out where each one is with SGP4, the standard model for this data. The dimmer ones are in Earth’s shadow.</p>
      ${groupButtons()}
      <button type="button" class="twin__go" data-go="copy">Make a copy</button>`,
    copy: () => `<h2>A copy that runs ahead</h2>
      <p>The globe is now a copy of the sky with its own clock. Drag the time slider. The amber line shows how far the ISS will travel by then.</p>
      <p class="twin__soft">It circles Earth about every 93 minutes.</p>
      <button type="button" class="twin__go" data-go="predict">Look for close passes</button>`,
    predict: () => {
      if (!S.passes) return `<h2>The next three hours</h2>
        <p>Your browser is running every orbit forward and checking all ${count(S.cat.n * (S.cat.n - 1) / 2e6)} million pairs.</p>
        <div class="twin__bar" role="progressbar" aria-label="Search progress" aria-valuemin="0" aria-valuemax="100"><i></i></div><p class="twin__soft" data-found></p>`;
      rows = best(5);
      const n = within(5), star = S.passes.slice(0, n).filter(p => !S.cat.groups[p.i] && !S.cat.groups[p.j]).length;
      return `<h2>The next three hours</h2>
        <p>Your browser checked ${count(S.cat.n * (S.cat.n - 1) / 2e6)} million pairs and found ${count(n)} passes closer than 5 km. Each amber dot is one of them. In ${count(star / n * 100)} percent, both satellites are Starlinks.</p>
        <p class="twin__soft">The closest five. Select one to watch it.</p>
        <ol class="twin__rows">${rows.map(row).join("")}</ol>
        <button type="button" class="twin__go" data-go="act">Move a satellite</button>`;
    },
    act: () => {
      if (!S.passes) return `<h2>Move a satellite</h2><p>The search for close passes is still running.</p><div class="twin__bar" role="progressbar" aria-label="Search progress"><i></i></div><p class="twin__soft" data-found></p>`;
      if (!S.chosen) return `<h2>Move a satellite</h2><p>Finding a pass to work on.</p>`;
      const { p, a, b, burnAt } = S.chosen, reach = 15;
      S.chosen.curve ||= Array.from({ length: 61 }, (_, k) => closest(a, b, p.t, { t: burnAt, dv: (k - 30) / 30 * reach / 1e5 }).km);
      const top = Math.max(...S.chosen.curve, 1) * 1.08, y = km => 96 - km / top * 92;
      return `<h2>Move a satellite</h2>
        <p>${text(a.name)} and ${text(b.name)} will pass ${distance(p.km)} apart ${p.t > now() ? `in ${duration(p.t - now())}` : "a moment ago"}. Give the first one a small push now and see what changes.</p>
        <p class="twin__soft">A push needs time to add up, so this is a pass more than an hour away.</p>
        <div class="twin__push">
          <svg viewBox="0 0 300 100" preserveAspectRatio="none" aria-hidden="true"><path d="${S.chosen.curve.map((km, k) => `${k ? "L" : "M"}${k * 5},${y(km).toFixed(1)}`).join("")}"/></svg><i></i>
          <label><span class="twin__hide">Push in centimeters per second</span><input type="range" min="-${reach}" max="${reach}" step="0.5" value="${S.burn ? S.burn.dv * 1e5 : 0}" data-push></label>
          <p class="twin__soft"><span>slower</span><span data-pushed></span><span>faster</span></p>
        </div>
        <dl><div><dt>Distance</dt><dd>${distance(p.km)}</dd><dd data-after></dd></div><div><dt>Rough collision odds</dt><dd>${chance(odds(p.km, p.t - now()))}</dd><dd data-odds></dd></div></dl>
        <p class="twin__soft" data-next></p>
        <div class="twin__pair"><button type="button" class="twin__go" data-go="explore">Explore on your own</button><button type="button" data-replay>Watch again</button></div>`;
    },
    explore: () => `<h2>Explore</h2>
      <div class="twin__speeds" role="group" aria-label="Speed of the copy">${[[0, "Pause"], [1, "1×"], [60, "60×"], [600, "600×"]].map(([v, name]) => `<button type="button" data-speed="${v}" aria-pressed="${S.speed === v}">${name}</button>`).join("")}</div>
      ${groupButtons()}
      <label class="twin__field">Find a satellite<input type="search" data-find autocomplete="off" spellcheck="false" placeholder="ISS, Hubble, Starlink-1007"></label><div class="twin__hits" aria-live="polite"></div>
      ${S.passes ? `<label class="twin__field"><span>Warn within <b data-within></b></span><input type="range" min="0.5" max="5" step="0.1" value="${S.within}" data-limit></label>
      <label class="twin__field"><span>Tracking error <b data-error></b></span><input type="range" min="0" max="1000" step="50" value="${S.error * 1000}" data-noise></label>
      <p class="twin__soft" data-warned></p><button type="button" data-again>Search again from now</button>` : `<div class="twin__bar" role="progressbar" aria-label="Search progress"><i></i></div><p class="twin__soft" data-found></p>`}`,
  };

  function show(step) {
    const same = S.step === step;
    S.step = step; root.dataset.step = step;
    $$("[data-step]").forEach(b => b.dataset.step === step ? b.setAttribute("aria-current", "step") : b.removeAttribute("aria-current"));
    if (!S.cat) return;
    if (!same) {
      S.play = null; unpick();
      if (step === "sky" || step === "copy") { S.t = now(); S.speed = 1; }
      if (step === "sky" || step === "copy" || step === "predict" || step === "explore") { S.chosen = null; S.burn = null; S.after = null; gl.pass.visible = false; if (cam.target.lengthSq() > 1) wholeEarth(); }
      if (step === "predict" || step === "explore") { S.t = Math.max(now(), Math.min(S.t, now() + SPAN)); S.speed = step === "explore" && !still ? 60 : 1; }
      if (step === "predict" && S.passes && now() - S.scan.t0 > 30 * 60000) search();
      if (step !== "sky" && step !== "explore") { S.only = -1; }
      if (step !== "explore") { S.error = 0; S.within = 5; }
    }
    panel.innerHTML = panels[step]();
    gl.spots.material.uniforms.base.value = step === "explore" ? 0.28 : 0.85;
    if (step === "act" && S.passes) {
      // A small push needs time to add up, so take a pass more than an hour away.
      if (!S.chosen || S.chosen.p.t - now() < HOUR && !S.burn) choose(best(1, 70 * 60000)[0] || S.passes[0]).then(() => { if (S.step === "act") show("act"); });
      else showPush();
    }
    if (step === "explore" && S.passes) showWarnings();
    showProgress();
  }
  function showProgress() {
    const bar = $(".twin__bar"); if (!bar || !S.scan) return;
    bar.firstElementChild.style.transform = `scaleX(${progress()})`; bar.setAttribute("aria-valuenow", Math.round(progress() * 100));
    $("[data-found]").textContent = `${count(S.scan.found.reduce((a, b) => a + b, 0))} passes within ${SCREEN_KM} km so far`;
  }
  function showPush() {
    const { p } = S.chosen, hit = S.after, cms = S.burn ? S.burn.dv * 1e5 : 0, km = hit ? hit.km : p.km, top = Math.max(...S.chosen.curve, 1) * 1.08;
    $("[data-pushed]").textContent = cms ? `${Math.abs(cms)} cm/s ${cms > 0 ? "faster" : "slower"}` : "no push";
    const dot = $(".twin__push i"); dot.style.left = `calc(${(cms + 15) / 30 * 100}% - ${(cms / 15 * 10).toFixed(1)}px)`; dot.style.top = `${(96 - km / top * 92) * 0.96}px`;
    $("[data-after]").textContent = hit ? distance(km) : ""; $("[data-odds]").textContent = hit ? chance(odds(km, p.t - now())) : "";
    $("[data-next]").textContent = !hit ? ""
      : S.next && S.next.km < 4 ? `The next closest pass on the new path is ${S.next.name}, at ${distance(S.next.km)}.` : "The new path has no other pass closer than 4 km in these three hours.";
  }
  function showWarnings() {
    const marks = gl.spots.geometry.attributes.mark; let real = 0, missed = 0, invented = 0;
    S.passes.forEach((p, k) => {
      const seen = Math.hypot(p.km + p.e1 * S.error, p.e2 * S.error) < S.within, close = p.km < S.within;
      real += close; missed += close && !seen; invented += seen && !close;
      marks.array[k] = close && !seen ? 1 : seen && !close ? 2 : 0;
    });
    marks.needsUpdate = true; gl.spots.material.uniforms.within.value = S.within;
    $("[data-within]").textContent = `${S.within.toFixed(1)} km`; $("[data-error]").textContent = S.error ? `${count(S.error * 1000)} m` : "none";
    $("[data-warned]").innerHTML = S.error ? `Of ${count(real)} true warnings, the copy would miss <b class="twin__missed">${count(missed)}</b> and raise <b>${count(invented)}</b> false ones.`
      : `${count(real)} passes in these three hours. Add tracking error to see which warnings the copy would get wrong.`;
  }

  root.addEventListener("click", e => {
    const b = e.target.closest("button"); if (!b) return;
    const d = b.dataset;
    if (d.step) show(d.step);
    if (d.go) { show(d.go); panel.focus({ preventScroll: true }); if (panel.getBoundingClientRect().top < 0 || innerWidth <= 860) root.scrollIntoView({ block: "start", behavior: still ? "auto" : "smooth" }); }
    if (d.group) { S.only = S.only === +d.group ? -1 : +d.group; $$("[data-group]").forEach(x => x.setAttribute("aria-pressed", S.only === +x.dataset.group)); unpick(); }
    if (d.pass) { const p = rows[+d.pass]; $$("[data-pass]").forEach(x => x.setAttribute("aria-pressed", x === b)); choose(p); if (innerWidth <= 860) $(".twin__view").scrollIntoView({ block: "center", behavior: still ? "auto" : "smooth" }); }
    if (d.zoom) cam.zoom(+d.zoom);
    if ("home" in d) { S.play = null; if (S.step === "act") cam.go(new THREE.Vector3(), 26, gl.camera.position.clone()); else { S.chosen = null; S.burn = null; S.after = null; gl.pass.visible = false; S.speed = 1; wholeEarth(); $$("[data-pass]").forEach(x => x.setAttribute("aria-pressed", false)); } }
    if ("now" in d) { S.t = now(); S.speed = 1; S.play = null; $$("[data-speed]").forEach(x => x.setAttribute("aria-pressed", x.dataset.speed === "1")); }
    if ("replay" in d) playPass();
    if (d.speed) { S.speed = +d.speed; $$("[data-speed]").forEach(x => x.setAttribute("aria-pressed", x === b)); }
    if (d.hit) { pickAndSay(+d.hit); const at = dotAt(+d.hit, new THREE.Vector3()); cam.go(new THREE.Vector3(), cam.away, at); }
    if ("newer" in d) { use(S.newer); S.newer = null; show("sky"); }
    if ("again" in d) { search(); show("predict"); }
  });
  root.addEventListener("input", e => {
    const d = e.target.dataset, v = +e.target.value;
    if ("time" in d) { S.t = now() + v * 60000; S.speed = 1; S.play = null; }
    if ("push" in d) { setPush(v); showPush(); }
    if ("limit" in d) { S.within = v; showWarnings(); }
    if ("noise" in d) { S.error = v / 1000; showWarnings(); }
    if ("find" in d) {
      const q = e.target.value.trim().toUpperCase(), alias = Object.keys(FAMOUS).find(id => FAMOUS[id].toUpperCase() === q), hits = [];
      if (alias && S.cat.ids.includes(+alias)) hits.push(S.cat.ids.indexOf(+alias));
      if (q.length > 1) for (let i = 0; i < S.cat.n && hits.length < 4; i++) if (!hits.includes(i) && (S.cat.names[i].includes(q) || String(S.cat.ids[i]) === q)) hits.push(i);
      $(".twin__hits").innerHTML = hits.map(i => `<button type="button" data-hit="${i}">${text(S.cat.names[i])}</button>`).join("") || (q.length > 1 ? '<p class="twin__soft">No active satellite in low orbit has that name.</p>' : "");
    }
  });
  root.addEventListener("keydown", e => { if (e.key === "Enter" && "find" in e.target.dataset) $("[data-hit]")?.click(); });

  // ---- Every frame
  let W = 1, H = 1, last = 0, seen = true, tick = 0;
  const size = () => {
    W = canvas.clientWidth; H = canvas.clientHeight; if (!W) return;
    gl.dpr.value = Math.min(devicePixelRatio || 1, 2); gl.renderer.setPixelRatio(gl.dpr.value); gl.renderer.setSize(W, H, false);
    gl.camera.aspect = W / H; gl.camera.fov = W < H * 1.05 ? 44 : 38;
  };
  new ResizeObserver(size).observe(canvas); size();
  new IntersectionObserver(([e]) => { seen = e.isIntersecting; }).observe(canvas);

  function trail() {
    const iss = S.famous?.[0], ahead = S.t - now(), on = S.step === "copy" && iss && ahead > 30000;
    gl.trail.visible = !!on;
    const tag = label("iss", "ISS now", true);
    if (!on) { tag.hidden = true; return; }
    const at = gl.trail.geometry.attributes.position, from = S.t - Math.min(ahead, 92 * 60000);
    for (let k = 0; k < 121; k++) { stateAt(iss, from + (S.t - from) * k / 120, state); at.setXYZ(k, state[0] / 1000, state[2] / 1000, -state[1] / 1000); }
    at.needsUpdate = true;
    stateAt(iss, now(), state); put(tag, toScene(state, v1));
  }

  function draw(time) {
    requestAnimationFrame(draw);
    const dt = Math.min(100, time - last); last = time;
    if (!seen || document.hidden) return;
    const real = now();
    if (S.step === "sky") S.t = real;
    else if (S.play) runPlay(time);
    else if (S.speed) S.t = Math.min(S.t + dt * S.speed, (S.scan?.t0 || real) + SPAN);
    cam.tick(time);
    gl.sun.value.copy(sunAt(S.t));
    gl.earth.rotation.y = gstime(new Date(S.t));
    if (S.cat) positions();
    if (S.cat && drawn === null) return;
    gl.dots.material.uniforms.only.value = S.only;
    gl.spots.visible = !!S.passes && (S.step === "predict" || S.step === "explore") && cam.away > 1;
    gl.dots.material.uniforms.faint.value = gl.pass.visible && cam.away < 1 ? 0.35 : S.step === "predict" && S.passes ? 0.4 : 1;
    if (S.scan) { gl.spots.material.uniforms.now.value = (S.t - S.scan.t0) / 1000; gl.spots.material.uniforms.reach.value = clamp(S.speed * 0.5, 20, 200); }
    let apart = null;
    if (S.chosen && gl.pass.visible) apart = pairNow();
    if (S.cat && gl.dots.visible) {
      const close = gl.pass.visible && cam.away < 4;
      S.cat.famous.forEach(i => put(tags.get(`f${i}`), close || S.pick?.i === i || S.only >= 0 && S.cat.groups[i] !== S.only ? null : dotAt(i, v1)));
      if (S.pick && tags.has("pick")) put(tags.get("pick"), dotAt(S.pick.i, v1));
      trail();
      const g = gl.pair.geometry.attributes.position, near = apart !== null && cam.away < 1;
      const at = k => v1.fromBufferAttribute(g, k).add(gl.pass.position);
      // Each name goes on its satellite's outer side, so the gap stays clear for the distance.
      const first = near && project(at(0)), second = near && project(at(1)), aLeft = first && second && first[0] < second[0];
      put(label("a", near ? S.chosen.a.name : ""), near ? at(0) : null, aLeft);
      put(label("b", near ? S.chosen.b.name : ""), near ? at(1) : null, first && second && !aLeft);
      const mid = near && cam.away < Math.max(apart, 0.05) / 1000 * 14 ? at(0).lerp(v2.fromBufferAttribute(g, 1).add(gl.pass.position), 0.5).clone() : null;
      const tag = label("gap", mid ? distance(apart) : ""); tag.classList.add("twin__gap");
      const spot = mid && project(mid); tag.hidden = !spot;
      if (spot) tag.style.transform = `translate(${spot[0] - tag.offsetWidth / 2}px, ${spot[1] - 34}px)`;
    }
    gl.renderer.render(gl.scene, gl.camera);
    if ((tick += dt) > 200) {
      tick = 0;
      const ahead = S.t - real;
      $("[data-clock]").textContent = `${clock(S.t, true)} UTC`;
      $("[data-ahead]").textContent = Math.abs(ahead) < 30000 ? "now" : `${duration(ahead)} ${ahead > 0 ? "ahead" : "ago"}`;
      if (document.activeElement !== slider || S.speed > 1 || S.play) slider.value = clamp(ahead / 60000, 0, 180);
      slider.style.setProperty("--at", `${clamp(ahead / SPAN, 0, 1) * 100}%`);
      $("[data-home]").hidden = cam.target.lengthSq() < 1 && !cam.move;
    }
  }
  show("sky"); requestAnimationFrame(draw); boot();
  return { S, cam, gl };
}
