// Runs the orbit math away from the page, so scrolling and dragging stay smooth.
import { parseCatalog, stateAt, findPasses } from "./twin-core.js";

let sats = [], scanId = 0;
const breathe = () => new Promise(done => { const c = new MessageChannel(); c.port1.onmessage = () => { c.port1.close(); done(); }; c.port2.postMessage(0); });

onmessage = async ({ data: m }) => {
  if (m.type === "load") {
    try {
      const catalog = parseCatalog(m.text);
      sats = catalog.sats;
      postMessage({ type: "loaded", fetchedAt: catalog.fetchedAt, names: sats.map(s => s.name), ids: sats.map(s => s.id), groups: Uint8Array.from(sats, s => s.group) });
    } catch (error) { postMessage({ type: "failed", reason: String(error.message || error) }); }
  }
  // Every position and velocity at one moment, in the scene's axes and thousands of km.
  if (m.type === "frame") {
    const pos = new Float32Array(sats.length * 3), vel = new Float32Array(sats.length * 3), s = new Float64Array(6);
    sats.forEach((sat, i) => {
      if (!stateAt(sat, m.t, s)) return;
      pos[i * 3] = s[0] / 1000; pos[i * 3 + 1] = s[2] / 1000; pos[i * 3 + 2] = -s[1] / 1000;
      vel[i * 3] = s[3] / 1000; vel[i * 3 + 1] = s[5] / 1000; vel[i * 3 + 2] = -s[4] / 1000;
    });
    postMessage({ type: "frame", k: m.k, pos, vel }, [pos.buffer, vel.buffer]);
  }
  if (m.type === "orbits") postMessage({ type: "orbits", ask: m.ask, omms: m.index.map(i => sats[i].omm) });
  if (m.type === "scan") {
    const mine = scanId = m.id;
    const passes = await findPasses(sats, m.t0, m.span, {
      onProgress: (done, found) => postMessage({ type: "progress", id: mine, part: m.part, done, found }),
      pause: async () => { await breathe(); return scanId !== mine; },
    });
    if (!passes) return;
    // Where each pass happens, halfway between the two satellites.
    const spots = new Float32Array(passes.length * 3), a = new Float64Array(6), b = new Float64Array(6);
    passes.forEach((p, k) => {
      stateAt(sats[p.i], p.t, a); stateAt(sats[p.j], p.t, b);
      spots[k * 3] = (a[0] + b[0]) / 2000; spots[k * 3 + 1] = (a[2] + b[2]) / 2000; spots[k * 3 + 2] = -(a[1] + b[1]) / 2000;
    });
    postMessage({ type: "passes", id: mine, part: m.part, passes, spots }, [spots.buffer]);
  }
};
