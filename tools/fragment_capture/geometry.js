/*
 * Geometry for the fragment capture tool (Web Mercator, 256-px tiles).
 *
 * Pose convention (same as maplocate's Match):
 *   world px w (at zoom zw)  <->  fragment px f (origin top-left, y down, size W x H)
 *     w = c + s * Rt * Mir * (f - f0),     f0 = (W/2, H/2)
 *     f = Mir * R * (w - c) / s + f0
 *   R  = [[cos t,  sin t], [-sin t, cos t]]   (OpenCV getRotationMatrix2D(t): CCW on screen)
 *   Rt = transpose(R),  Mir = diag(mirrored ? -1 : 1, 1)  (horizontal flip, applied last)
 *   t  = angle_deg: CCW rotation that turns the north-up map into the fragment orientation
 *   s  = world px (at zw) per fragment px
 * Works in browsers (window.MMGeo) and in Node (module.exports).
 */
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.MMGeo = api;
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";
  const TILE = 256;
  const MPP0 = (2 * Math.PI * 6378137) / TILE; // m per world px at z0, equator
  const D2R = Math.PI / 180;

  function lonLatToWorld(lon, lat, z) {
    const n = TILE * Math.pow(2, z);
    const sin = Math.sin(lat * D2R);
    return [((lon + 180) / 360) * n, (0.5 - Math.log((1 + sin) / (1 - sin)) / (4 * Math.PI)) * n];
  }

  function worldToLonLat(x, y, z) {
    const n = TILE * Math.pow(2, z);
    return [(x / n) * 360 - 180, Math.atan(Math.sinh(Math.PI * (1 - (2 * y) / n))) / D2R];
  }

  function metersPerWorldPx(lat, z) {
    return (MPP0 * Math.cos(lat * D2R)) / Math.pow(2, z);
  }

  /** pose = {cx, cy, zw, s, angle, mirrored, W, H} */
  function fragToWorld(u, v, pose) {
    const t = pose.angle * D2R, ca = Math.cos(t), sa = Math.sin(t);
    const gx = (pose.mirrored ? -1 : 1) * (u - pose.W / 2), gy = v - pose.H / 2;
    return [pose.cx + pose.s * (ca * gx - sa * gy), pose.cy + pose.s * (sa * gx + ca * gy)];
  }

  function worldToFrag(x, y, pose) {
    const t = pose.angle * D2R, ca = Math.cos(t), sa = Math.sin(t);
    const dx = x - pose.cx, dy = y - pose.cy;
    const rx = (ca * dx + sa * dy) / pose.s, ry = (-sa * dx + ca * dy) / pose.s;
    return [(pose.mirrored ? -1 : 1) * rx + pose.W / 2, ry + pose.H / 2];
  }

  /** Canvas setTransform(a,b,c,d,e,f) that draws world px (relative to origin ox,oy) into the fragment. */
  function canvasTransform(pose, ox, oy) {
    const t = pose.angle * D2R, ca = Math.cos(t), sa = Math.sin(t), m = pose.mirrored ? -1 : 1;
    const a = (m * ca) / pose.s, c = (m * sa) / pose.s, b = -sa / pose.s, d = ca / pose.s;
    const x = pose.cx - ox, y = pose.cy - oy;
    return [a, b, c, d, pose.W / 2 - (a * x + c * y), pose.H / 2 - (b * x + d * y)];
  }

  /** Pose for a fragment rendered at (fractional) source zoom z with device pixel ratio dpr, drawn from tiles at zw. */
  function poseFromView(lon, lat, z, dpr, zw, angle, mirrored, W, H) {
    const [cx, cy] = lonLatToWorld(lon, lat, zw);
    return { cx, cy, zw, s: Math.pow(2, zw - z) / dpr, angle, mirrored, W, H };
  }

  /**
   * Least-squares similarity fit from point pairs [{f:[u,v], w:[x,y]}] (w at zoom zw).
   * Returns the pose and the RMS residual in world px, or null for < 2 usable pairs.
   */
  function poseFromPairs(pairs, W, H, mirrored, zw) {
    const m = mirrored ? -1 : 1;
    const g = pairs.map((p) => [m * (p.f[0] - W / 2), p.f[1] - H / 2]);
    const w = pairs.map((p) => p.w);
    const n = pairs.length;
    if (n < 2) return null;
    let gx = 0, gy = 0, wx = 0, wy = 0;
    for (let i = 0; i < n; i++) { gx += g[i][0]; gy += g[i][1]; wx += w[i][0]; wy += w[i][1]; }
    gx /= n; gy /= n; wx /= n; wy /= n;
    let nr = 0, ni = 0, den = 0;
    for (let i = 0; i < n; i++) {
      const ax = g[i][0] - gx, ay = g[i][1] - gy, bx = w[i][0] - wx, by = w[i][1] - wy;
      nr += bx * ax + by * ay; // (b) * conj(a), real part
      ni += by * ax - bx * ay; // imaginary part
      den += ax * ax + ay * ay;
    }
    if (den <= 0) return null;
    const kr = nr / den, ki = ni / den; // k = s * e^{i t}
    const cx = wx - (kr * gx - ki * gy), cy = wy - (kr * gy + ki * gx);
    const pose = { cx, cy, zw, s: Math.hypot(kr, ki), angle: ((Math.atan2(ki, kr) / D2R) + 360) % 360, mirrored: !!mirrored, W, H };
    let sse = 0;
    for (let i = 0; i < n; i++) {
      const [px, py] = fragToWorld(pairs[i].f[0], pairs[i].f[1], pose);
      sse += (px - w[i][0]) ** 2 + (py - w[i][1]) ** 2;
    }
    pose.rms_world_px = Math.sqrt(sse / n);
    return pose;
  }

  /** Ground-truth description of a pose: center, corners, ground resolution, scale relative to z15. */
  function describe(pose) {
    const [lon, lat] = worldToLonLat(pose.cx, pose.cy, pose.zw);
    const corner = (u, v) => {
      const [x, y] = fragToWorld(u, v, pose);
      const [lo, la] = worldToLonLat(x, y, pose.zw);
      return { lat: la, lon: lo };
    };
    return {
      center: { lat, lon },
      corners: { tl: corner(0, 0), tr: corner(pose.W, 0), br: corner(pose.W, pose.H), bl: corner(0, pose.H) },
      m_per_px: metersPerWorldPx(lat, pose.zw) * pose.s,
      scale_z15: pose.s * Math.pow(2, 15 - pose.zw),
      angle_deg: ((pose.angle % 360) + 360) % 360,
      mirrored: !!pose.mirrored,
    };
  }

  /**
   * Pose of an output image derived from a registered image (pose, size W x H) by rotating it
   * CCW by theta2 about its center, then optionally flipping it horizontally; output size Wo x Ho
   * (centered). Derivation: w = c + s Rt(t) M1 Rt(t2) M2 (g - g0).
   */
  function composeOutput(pose, theta2, mirror2, Wo, Ho) {
    const m1 = !!pose.mirrored;
    return { ...pose, angle: (((m1 ? pose.angle - theta2 : pose.angle + theta2) % 360) + 360) % 360,
      mirrored: m1 !== !!mirror2, W: Wo, H: Ho };
  }

  /** Canvas transform drawing the source image (W x H) into the output (Wo x Ho): g = M2 R2 (f - f0) + g0. */
  function imageTransform(W, H, theta2, mirror2, Wo, Ho) {
    const t = theta2 * D2R, ca = Math.cos(t), sa = Math.sin(t), m = mirror2 ? -1 : 1;
    const a = m * ca, c = m * sa, b = -sa, d = ca;
    return [a, b, c, d, Wo / 2 - (a * W / 2 + c * H / 2), Ho / 2 - (b * W / 2 + d * H / 2)];
  }

  /** Output size after rotating W x H by theta: exact for multiples of 90 deg, else the largest same-aspect inscribed rectangle. */
  function rotatedOutputSize(W, H, theta) {
    const r = ((theta % 360) + 360) % 360;
    if (r === 0 || r === 180) return [W, H];
    if (r === 90 || r === 270) return [H, W];
    const c = Math.abs(Math.cos(r * D2R)), s = Math.abs(Math.sin(r * D2R));
    const k = Math.min(W / (W * c + H * s), H / (W * s + H * c));
    return [Math.floor(k * W), Math.floor(k * H)];
  }

  /**
   * Parse a map link or coordinate text. Returns {source, lat, lon, zoom?, meters?, heading?, tilt?} or null.
   * Google: .../@lat,lon,17z or ,1234m (+ ,35y,90h,45t); OSM: #map=z/lat/lon; Bing: cp=lat~lon&lvl=z;
   * Apple: ll=|center=|coordinate=lat,lon (&z=); otherwise the first "lat, lon" pair (decimal point or comma).
   */
  function parseMapLink(text) {
    if (!text) return null;
    const t = String(text).trim();
    const num = (s) => parseFloat(String(s).replace(",", "."));
    const ok = (o) => (o && isFinite(o.lat) && isFinite(o.lon) && Math.abs(o.lat) <= 90 && Math.abs(o.lon) <= 180 ? o : null);
    let m;
    if ((m = t.match(/@(-?\d+\.\d+),(-?\d+\.\d+),([\d.]+)([zm])((?:,[\d.]+[a-z])*)/i))) {
      const o = { source: "google", lat: num(m[1]), lon: num(m[2]) };
      if (m[4].toLowerCase() === "z") o.zoom = num(m[3]); else o.meters = num(m[3]);
      const h = m[5].match(/,([\d.]+)h/), tl = m[5].match(/,([\d.]+)t/);
      if (h) o.heading = num(h[1]);
      if (tl) o.tilt = num(tl[1]);
      return ok(o);
    }
    if ((m = t.match(/map=([\d.]+)\/(-?\d+\.\d+)\/(-?\d+\.\d+)/))) return ok({ source: "osm", zoom: num(m[1]), lat: num(m[2]), lon: num(m[3]) });
    if ((m = t.match(/cp=(-?\d+\.\d+)(?:~|%7E)(-?\d+\.\d+)/i))) {
      const o = { source: "bing", lat: num(m[1]), lon: num(m[2]) };
      const z = t.match(/lvl=([\d.]+)/i);
      if (z) o.zoom = num(z[1]);
      return ok(o);
    }
    if ((m = t.match(/[?&](?:ll|center|coordinate|sll|q)=(-?\d+\.\d+)(?:,|%2C)\s*(-?\d+\.\d+)/i))) {
      const o = { source: "apple", lat: num(m[1]), lon: num(m[2]) };
      const z = t.match(/[?&]z=([\d.]+)/i);
      if (z) o.zoom = num(z[1]);
      return ok(o);
    }
    if ((m = t.match(/(-?\d{1,2}[.,]\d+)[\s,;]+(-?\d{1,3}[.,]\d+)/))) return ok({ source: "coordinates", lat: num(m[1]), lon: num(m[2]) });
    return null;
  }

  /**
   * Where a scale (z15 px per fragment px) lies relative to the matcher's scale range r = {lo, hi, fine}:
   * "in" (searched), "edge" (only reached by the refinement, +-fine), "finer" / "coarser" (outside; factor = how far
   * beyond the range, >= 1).
   */
  function scaleGroup(s, r) {
    if (s >= r.lo && s <= r.hi) return { group: "in", factor: 1 };
    if (s >= r.lo - r.fine && s <= r.hi + r.fine) return { group: "edge", factor: s < r.lo ? r.lo / s : s / r.hi };
    return s < r.lo ? { group: "finer", factor: r.lo / s } : { group: "coarser", factor: s / r.hi };
  }

  /**
   * Whole zoom levels to change a screenshot by so its scale lands inside [r.lo, r.hi]: zooming out by one level
   * doubles the scale. Returns {levels, scale}: levels > 0 = zoom out, < 0 = zoom in, 0 = already inside; the smallest
   * change, ties going to the scale nearer the middle of the range. null if no whole level fits (range < factor 2).
   */
  function zoomToRange(s, r) {
    let best = null;
    for (let k = -8; k <= 8; k++) {
      const t = s * Math.pow(2, k);
      if (t < r.lo || t > r.hi) continue;
      const mid = Math.abs(Math.log(t / Math.sqrt(r.lo * r.hi)));
      if (!best || Math.abs(k) < Math.abs(best.levels) || (Math.abs(k) === Math.abs(best.levels) && mid < best.mid))
        best = { levels: k, scale: t, mid };
    }
    return best && { levels: best.levels, scale: best.scale };
  }

  /** Whether an angle lies on the 10-degree grid (within tol degrees), as the coarse stage's angles do. */
  function onAngleGrid(angle, step = 10, tol = 0.25) {
    const a = ((angle % step) + step) % step;
    return a <= tol || step - a <= tol;
  }

  return { TILE, lonLatToWorld, worldToLonLat, metersPerWorldPx, fragToWorld, worldToFrag, canvasTransform, poseFromView,
    poseFromPairs, describe, composeOutput, imageTransform, rotatedOutputSize, parseMapLink,
    scaleGroup, zoomToRange, onAngleGrid };
});
