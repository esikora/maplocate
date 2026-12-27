// Node tests for geometry.js: node tools/fragment_capture/test_geometry.js (exit code 1 on failure)
const G = require(process.argv[2] || require("path").join(__dirname, "geometry.js"));
const assert = (c, m) => { if (!c) { console.error("FAIL", m); process.exitCode = 1; } else console.log("ok  ", m); };
// 1. tile math matches maplocate: z15 tile 17437/11371 for Munich, Marienplatz
const [x, y] = G.lonLatToWorld(11.57549, 48.13743, 15);
assert(Math.floor(x / 256) === 17437 && Math.floor(y / 256) === 11371, `tile ${x/256} ${y/256}`);
const [lo, la] = G.worldToLonLat(x, y, 15);
assert(Math.abs(lo - 11.57549) < 1e-9 && Math.abs(la - 48.13743) < 1e-9, "roundtrip lon/lat");
assert(Math.abs(G.metersPerWorldPx(48.13743, 15) - 3.188) < 0.002, "m/px z15 " + G.metersPerWorldPx(48.13743, 15));
// 2. frag<->world roundtrip incl. mirror
for (const mir of [false, true]) {
  const p = G.poseFromView(11.57549, 48.13743, 14.4, 1.25, 16, 33.3, mir, 500, 488);
  const [wx, wy] = G.fragToWorld(123, 456, p);
  const [u, v] = G.worldToFrag(wx, wy, p);
  assert(Math.abs(u - 123) < 1e-6 && Math.abs(v - 456) < 1e-6, "roundtrip frag/world mirror=" + mir);
  // canvas transform maps world rel origin to frag
  const [a, b, c, d, e, f] = G.canvasTransform(p, 1000, 2000);
  const fu = a * (wx - 1000) + c * (wy - 2000) + e, fv = b * (wx - 1000) + d * (wy - 2000) + f;
  assert(Math.abs(fu - 123) < 1e-6 && Math.abs(fv - 456) < 1e-6, "canvasTransform mirror=" + mir);
  // fit from pairs recovers pose
  const pts = [[10, 20], [480, 30], [250, 470], [60, 400]].map(([u, v]) => ({ f: [u, v], w: G.fragToWorld(u, v, p) }));
  const q = G.poseFromPairs(pts, 500, 488, mir, 16);
  assert(Math.abs(q.angle - 33.3) < 1e-6 && Math.abs(q.s - p.s) < 1e-9 && Math.hypot(q.cx - p.cx, q.cy - p.cy) < 1e-6 && q.rms_world_px < 1e-6, "poseFromPairs mirror=" + mir);
}
// 3. semantics: angle 90 CCW -> map north (up, -y) appears at fragment left (-u)?
// OpenCV CCW rotation by 90 maps image "up" direction to "left".
const p = G.poseFromView(10, 49, 15, 1, 15, 90, false, 100, 100);
const north = G.worldToFrag(p.cx, p.cy - 10, p); // a point north of center
assert(north[0] < 50 && Math.abs(north[1] - 50) < 1e-9, "angle 90: north points left in fragment " + north);
const d = G.describe(G.poseFromView(11.57549, 48.13743, 15, 1, 15, 0, false, 500, 488));
assert(Math.abs(d.scale_z15 - 1) < 1e-12 && Math.abs(d.center.lat - 48.13743) < 1e-9, "describe z15 scale 1");
const d2 = G.describe(G.poseFromView(11.57549, 48.13743, 14, 1.5, 15, 0, false, 500, 488));
assert(Math.abs(d2.scale_z15 - 4 / 3) < 1e-12, "z14 @150% -> scale 1.333 " + d2.scale_z15);
// 4. composeOutput + imageTransform consistent: world via derived pose == world via original pose of the source pixel
for (const m1 of [false, true]) for (const m2 of [false, true]) for (const t2 of [0, 37, 90, 180, 251]) {
  const p = G.poseFromView(11.5, 48.2, 15.3, 1.25, 16, 12.5, m1, 640, 400);
  const [Wo, Ho] = G.rotatedOutputSize(640, 400, t2);
  const q = G.composeOutput(p, t2, m2, Wo, Ho);
  const [a, b, c, d, e, f] = G.imageTransform(640, 400, t2, m2, Wo, Ho);
  let worst = 0;
  for (const [u, v] of [[100, 50], [320, 200], [500, 380]]) {
    const gu = a * u + c * v + e, gv = b * u + d * v + f; // output pixel of source pixel (u,v)
    const w1 = G.fragToWorld(u, v, p), w2 = G.fragToWorld(gu, gv, q);
    worst = Math.max(worst, Math.hypot(w1[0] - w2[0], w1[1] - w2[1]));
  }
  assert(worst < 1e-6, `compose m1=${m1} m2=${m2} t2=${t2} (size ${Wo}x${Ho})`);
}
// inscribed rectangle really inside
{ const [Wo, Ho] = G.rotatedOutputSize(640, 400, 37); const p = G.poseFromView(0, 0, 10, 1, 10, 0, false, 640, 400);
  const q = G.composeOutput(p, 37, false, Wo, Ho); let inside = true;
  for (const [u, v] of [[0, 0], [Wo, 0], [Wo, Ho], [0, Ho]]) { const w = G.fragToWorld(u, v, q); const f = G.worldToFrag(w[0], w[1], p);
    if (f[0] < -1e-6 || f[1] < -1e-6 || f[0] > 640 + 1e-6 || f[1] > 400 + 1e-6) inside = false; }
  assert(inside && Wo / Ho > 1.59 && Wo / Ho < 1.61, `inscribed ${Wo}x${Ho} inside, aspect kept`); }
// 5. link parsing
const L = (s) => JSON.stringify(G.parseMapLink(s));
assert(L("https://www.google.com/maps/@48.1374300,11.5754900,16z") === '{"source":"google","lat":48.13743,"lon":11.57549,"zoom":16}', "google z " + L("https://www.google.com/maps/@48.1374300,11.5754900,16z"));
const g2 = G.parseMapLink("https://www.google.com/maps/@48.14,11.58,1234m/data=!3m1!1e3");
assert(g2.meters === 1234 && !g2.zoom, "google m");
const g3 = G.parseMapLink("https://www.google.com/maps/@48.14,11.58,3a,75y,90h,45t/data=");
assert(g3 && g3.source === "coordinates" && g3.lat === 48.14, "street view link falls back to coordinates");
const g4 = G.parseMapLink("https://www.google.com/maps/@48.14,11.58,800m,35y,120h,0t/data=!3m1!1e3");
assert(g4.heading === 120 && g4.tilt === 0 && g4.meters === 800, "google heading " + JSON.stringify(g4));
assert(L("https://www.openstreetmap.org/#map=15/48.13743/11.57549") === '{"source":"osm","zoom":15,"lat":48.13743,"lon":11.57549}', "osm");
assert(G.parseMapLink("https://www.bing.com/maps?cp=48.13743%7E11.57549&lvl=15.0&style=a").zoom === 15, "bing");
assert(G.parseMapLink("https://maps.apple.com/?ll=48.13743,11.57549&z=16&t=k").zoom === 16, "apple");
const c = G.parseMapLink("München Marienplatz 48,13743 11,57549");
assert(c && c.lat === 48.13743 && c.lon === 11.57549, "decimal comma " + JSON.stringify(c));
assert(G.parseMapLink("no coordinates here") === null, "no match");
// 6. scale groups vs the matcher range, zoom hint, angle grid (capture usability)
const R = { lo: 0.6, hi: 1.6, fine: 0.1 };
const sg = (s) => G.scaleGroup(s, R);
assert(sg(1.0).group === "in" && sg(0.6).group === "in" && sg(1.6).group === "in", "scaleGroup in (ends included)");
assert(sg(0.55).group === "edge" && Math.abs(sg(0.55).factor - 0.6 / 0.55) < 1e-12 && sg(1.65).group === "edge", "scaleGroup edge");
assert(sg(0.4).group === "finer" && Math.abs(sg(0.4).factor - 1.5) < 1e-12, "scaleGroup finer x1.5");
assert(sg(2.0).group === "coarser" && Math.abs(sg(2.0).factor - 1.25) < 1e-12, "scaleGroup coarser x1.25");
const zr = (s, r = R) => JSON.stringify(G.zoomToRange(s, r));
assert(zr(1.0) === '{"levels":0,"scale":1}', "zoomToRange inside: 0 " + zr(1.0));
assert(zr(0.4) === '{"levels":1,"scale":0.8}', "zoomToRange finer: zoom out 1 " + zr(0.4));
assert(zr(0.25) === '{"levels":2,"scale":1}', "zoomToRange zoom out 2 " + zr(0.25));
assert(zr(2.5) === '{"levels":-1,"scale":1.25}', "zoomToRange coarser: zoom in 1 " + zr(2.5));
assert(zr(0.65, { lo: 1.0, hi: 1.6, fine: 0.1 }) === '{"levels":1,"scale":1.3}', "zoomToRange narrow range");
assert(G.zoomToRange(0.65, { lo: 1.0, hi: 1.2, fine: 0.1 }) === null, "zoomToRange: no whole level fits");
assert(G.onAngleGrid(180) && G.onAngleGrid(359.9) && G.onAngleGrid(-10) && !G.onAngleGrid(178.5) && !G.onAngleGrid(5), "onAngleGrid");
