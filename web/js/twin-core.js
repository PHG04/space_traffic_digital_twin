// Orbit math for the space traffic digital twin. No drawing and no page access, so the worker,
// the page and the tests all use the same code. Units: km, km/s and milliseconds of UTC.
import { json2satrec, sgp4 } from "./vendor/satellite.js";

export const R_EARTH = 6378.137;
export const SCREEN_KM = 10;          // passes closer than this are recorded
const MU = 398600.4418;
const VREL_MAX = 16;                  // the fastest two low orbits can close, km/s
const VREL_MIN = 0.15;                // slower pairs are docked or flying in formation
export const GROUPS = ["Starlink", "OneWeb", "Kuiper", "Others"];

// ---- Catalog ---------------------------------------------------------------

function splitCSV(line) {
  if (!line.includes('"')) return line.split(",");
  return [...line.matchAll(/("(?:[^"]|"")*"|[^,]*)(?:,|$)/g)].map(m => m[1].replace(/^"|"$/g, "").replace(/""/g, '"'));
}

// Reads CelesTrak's CSV. Keeps low Earth orbit, 11 to 17 orbits a day.
export function parseCatalog(text) {
  const lines = text.split(/\r?\n/);
  let first = 0, fetchedAt = null;
  if (lines[0].startsWith("# fetched ")) { fetchedAt = Date.parse(lines[0].slice(10)); first = 1; }
  const head = lines[first].split(",");
  if (!head.includes("NORAD_CAT_ID")) throw new Error("not a catalog");
  const sats = [];
  for (let k = first + 1; k < lines.length; k++) {
    if (!lines[k]) continue;
    const cells = splitCSV(lines[k]);
    const omm = { MEAN_MOTION_DOT: 0, MEAN_MOTION_DDOT: 0 };
    head.forEach((name, i) => { omm[name] = cells[i]; });
    const perDay = +omm.MEAN_MOTION;
    if (!(perDay >= 11 && perDay <= 17)) continue;
    sats.push(makeSat(omm));
  }
  if (sats.length < 1000) throw new Error("catalog too small");
  return { sats, fetchedAt };
}

export function makeSat(omm) {
  const rec = json2satrec(omm);
  const name = omm.OBJECT_NAME;
  const group = name.startsWith("STARLINK") ? 0 : name.startsWith("ONEWEB") ? 1 : name.startsWith("KUIPER") ? 2 : 3;
  return { omm, rec, name, group, id: +omm.NORAD_CAT_ID, epoch: (rec.jdsatepoch - 2440587.5) * 864e5 + (rec.jdsatepochF || 0) * 864e5 };
}

// ---- Orbits ----------------------------------------------------------------

// Writes [x, y, z, vx, vy, vz] at time t. Returns false when SGP4 says the satellite has come down.
export function stateAt(sat, t, out) {
  const s = sgp4(sat.rec, (t - sat.epoch) / 60000);
  if (!s || !s.position || !Number.isFinite(s.position.x)) { out.fill(0); return false; }
  out[0] = s.position.x; out[1] = s.position.y; out[2] = s.position.z;
  out[3] = s.velocity.x; out[4] = s.velocity.y; out[5] = s.velocity.z;
  return true;
}

// A push along the direction of flight, by the Clohessy–Wiltshire equations. The sideways drift grows
// as 3 × push × time, which is why a few centimeters per second is enough when it is early.
export function push(state, t, burn) {
  if (!burn || t <= burn.t || !burn.dv) return;
  const [x, y, z, vx, vy, vz] = state;
  const r = Math.hypot(x, y, z), n = Math.sqrt(MU * (2 / r - (vx * vx + vy * vy + vz * vz) / MU) ** 3), dt = (t - burn.t) / 1000;
  const up = 2 * burn.dv / n * (1 - Math.cos(n * dt)), along = 4 * burn.dv / n * Math.sin(n * dt) - 3 * burn.dv * dt;
  let wx = y * vz - z * vy, wy = z * vx - x * vz, wz = x * vy - y * vx;
  const w = Math.hypot(wx, wy, wz); wx /= w; wy /= w; wz /= w;
  state[0] += (up * x + along * (wy * z - wz * y)) / r;
  state[1] += (up * y + along * (wz * x - wx * z)) / r;
  state[2] += (up * z + along * (wx * y - wy * x)) / r;
}

// The exact closest approach near time t, by repeating "how long until they stop getting closer?"
export function closest(a, b, t, burn) {
  const p = new Float64Array(6), q = new Float64Array(6);
  for (let i = 0; i < 6; i++) {
    if (!stateAt(a, t, p) || !stateAt(b, t, q)) return null;
    push(p, t, burn);
    for (let k = 0; k < 6; k++) q[k] -= p[k];
    const v2 = q[3] ** 2 + q[4] ** 2 + q[5] ** 2, wait = -(q[0] * q[3] + q[1] * q[4] + q[2] * q[5]) / v2;
    t += wait * 1000;
    if (Math.abs(wait) < 1e-4) break;
  }
  return { t, km: Math.hypot(q[0], q[1], q[2]), speed: Math.hypot(q[3], q[4], q[5]) };
}

// ---- Looking for close passes ----------------------------------------------

// Checks every satellite against every other from t0 for `span` ms. Each step covers the time from half
// a step before to half a step after, so a pass cannot fall between two steps. A grid of cells as wide as
// the farthest two satellites can travel toward each other in that time keeps the comparisons few.
export async function findPasses(sats, t0, span, { step = 40, onProgress, pause } = {}) {
  const n = sats.length, half = step / 2, reach = SCREEN_KM + VREL_MAX * half, reach2 = reach * reach;
  const pos = new Float64Array(n * 3), vel = new Float64Array(n * 3), s = new Float64Array(6);
  const cell = new Int32Array(n * 3), next = new Int32Array(n), SIZE = 1 << 16, head = new Int32Array(SIZE);
  const hash = (x, y, z) => (Math.imul(x, 73856093) ^ Math.imul(y, 19349663) ^ Math.imul(z, 83492791)) >>> 16;
  // Half of the 26 cells around each one. The other half is covered from the other side.
  const near = [[0, 0, 0]];
  for (let x = -1; x <= 1; x++) for (let y = -1; y <= 1; y++) for (let z = -1; z <= 1; z++) if (x * 9 + y * 3 + z > 0) near.push([x, y, z]);
  const last = new Map(), found = [], steps = Math.round(span / 1000 / step);

  for (let k = 0; k <= steps; k++) {
    const t = t0 + k * step * 1000;
    head.fill(-1);
    for (let i = 0; i < n; i++) {
      const o = i * 3;
      if (!stateAt(sats[i], t, s)) { cell[o] = 1e6 + i * 2; next[i] = -1; continue; }
      pos[o] = s[0]; pos[o + 1] = s[1]; pos[o + 2] = s[2]; vel[o] = s[3]; vel[o + 1] = s[4]; vel[o + 2] = s[5];
      cell[o] = Math.floor(s[0] / reach); cell[o + 1] = Math.floor(s[1] / reach); cell[o + 2] = Math.floor(s[2] / reach);
      const h = hash(cell[o], cell[o + 1], cell[o + 2]);
      next[i] = head[h]; head[h] = i;
    }
    for (const [dx, dy, dz] of near) {
      const own = dx === 0 && dy === 0 && dz === 0;
      for (let i = 0; i < n; i++) {
        const o = i * 3, cx = cell[o] + dx, cy = cell[o + 1] + dy, cz = cell[o + 2] + dz;
        if (cx >= 1e6) continue;
        for (let j = own ? next[i] : head[hash(cx, cy, cz)]; j >= 0; j = next[j]) {
          const q = j * 3;
          if (cell[q] !== cx || cell[q + 1] !== cy || cell[q + 2] !== cz) continue;
          const x = pos[q] - pos[o], y = pos[q + 1] - pos[o + 1], z = pos[q + 2] - pos[o + 2];
          if (x * x + y * y + z * z > reach2) continue;
          const u = vel[q] - vel[o], v = vel[q + 1] - vel[o + 1], w = vel[q + 2] - vel[o + 2], v2 = u * u + v * v + w * w;
          const dot = x * u + y * v + z * w;
          if (Math.abs(dot) > (half + 1) * v2 || v2 < VREL_MIN * VREL_MIN) continue;
          const wait = -dot / v2, km = Math.hypot(x + u * wait, y + v * wait, z + w * wait);
          if (km > SCREEN_KM) continue;
          const at = t + wait * 1000, lo = Math.min(i, j), hi = Math.max(i, j), key = lo * n + hi, prev = last.get(key);
          if (prev && at - prev.t < 10000) { if (km < prev.km) { prev.km = km; prev.t = at; } continue; }
          const pass = { i: lo, j: hi, t: at, km, speed: Math.sqrt(v2) };
          last.set(key, pass); found.push(pass);
        }
      }
    }
    if (pause && k % 4 === 3) { onProgress?.(k / steps, found.length); if (await pause()) return null; }
  }
  const inside = found.filter(p => p.t >= t0 && p.t <= t0 + span).sort((a, b) => a.km - b.km);
  for (const p of inside) {
    if (p.km > 2) break;
    const exact = closest(sats[p.i], sats[p.j], p.t);
    if (exact) Object.assign(p, exact);
  }
  return inside.sort((a, b) => a.km - b.km);
}

// ---- Risk ------------------------------------------------------------------

// Rough odds that two satellites with a combined radius of 10 m touch, for a predicted miss distance.
// Public orbits are good to about half a kilometer now and get worse the further ahead you look.
export function odds(km, aheadMs) {
  const s = 0.5 + 0.15 * Math.max(0, aheadMs) / 36e5, two = 2 * s * s;
  return Math.min(1, 0.01 ** 2 / two * Math.exp(-(km * km) / two));
}
