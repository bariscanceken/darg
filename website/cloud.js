/* DARG hero: a generated piece of ground drawn as a point cloud, a fault running through it and a wave that starts
   on the fault and lights the points it passes. One open, level field is lit lime: the assembly area. The ground is
   representative, not measured data (the footer says so). The footer wordmark is drawn as points too.

   The renderer follows the Vantage theme of Hallmark (site/themes/vantage/scene.js),
   MIT licence, Copyright (c) 2026 Hallmark contributors. */
(() => {
  const root = document.documentElement;
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const DPR = Math.min(window.devicePixelRatio || 1, 2);
  const css = getComputedStyle(root);

  /* ---------- colour: the theme's OKLCH tokens as sRGB ---------- */
  function oklch(str) {
    const m = String(str).match(/oklch\(\s*([\d.]+)%\s+([\d.]+)\s+([\d.]+)/);
    if (!m) return [1, 1, 1];
    const L = +m[1] / 100, C = +m[2], h = (+m[3] * Math.PI) / 180;
    const a = C * Math.cos(h), b = C * Math.sin(h);
    const l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3;
    const mm = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3;
    const s = (L - 0.0894841775 * a - 1.291485548 * b) ** 3;
    return [
      4.0767416621 * l - 3.3077115913 * mm + 0.2309699292 * s,
      -1.2684380046 * l + 2.6097574011 * mm - 0.3413193965 * s,
      -0.0041960863 * l - 0.7034186147 * mm + 1.707614701 * s,
    ].map((v) => {
      v = Math.max(0, Math.min(1, v));
      return v <= 0.0031308 ? 12.92 * v : 1.055 * v ** (1 / 2.4) - 0.055;
    });
  }
  const tok = (name) => oklch(css.getPropertyValue(name));
  const COL = { lo: tok("--point-lo"), mid: tok("--point-mid"), hi: tok("--point-hi"), acc: tok("--color-accent") };
  const rgb = (c, a) => `rgba(${c.map((v) => Math.round(v * 255)).join(",")},${a})`;

  /* ---------- noise ---------- */
  let seed = 1127;
  const rnd = () => {
    seed |= 0; seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const P = new Uint8Array(512);
  {
    const p = [...Array(256).keys()];
    for (let i = 255; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [p[i], p[j]] = [p[j], p[i]]; }
    for (let i = 0; i < 512; i++) P[i] = p[i & 255];
  }
  const fade = (t) => t * t * (3 - 2 * t);
  const hash = (x, y) => P[(P[x & 255] + y) & 255] / 255;
  function vnoise(x, y) {
    const xi = Math.floor(x), yi = Math.floor(y), u = fade(x - xi), v = fade(y - yi);
    const a = hash(xi, yi), b = hash(xi + 1, yi), c = hash(xi, yi + 1), d = hash(xi + 1, yi + 1);
    return (a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v) * 2 - 1;
  }
  const fbm = (x, y) => vnoise(x, y) * 0.55 + vnoise(x * 2.1, y * 2.1) * 0.28 + vnoise(x * 4.3, y * 4.3) * 0.12;
  const smooth = (a, b, x) => { const t = Math.max(0, Math.min(1, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

  /* ---------- the ground (metres) ---------- */
  const W = 120, D = 90;
  const STRIKE = -0.42;                                   // the fault's direction on the plan
  const FD = [Math.cos(STRIKE), Math.sin(STRIKE)];         // along the fault
  const FN = [-Math.sin(STRIKE), Math.cos(STRIKE)];        // across it
  const SLIP = 10, THROW = 5;                              // sideways and vertical offset across the fault
  const along = (x, z) => x * FD[0] + z * FD[1];
  const across = (x, z) => x * FN[0] + z * FN[1];
  const FIELD = { x: 44, z: -46, hw: 16, hd: 10, r: 4 };   // the assembly area, south of the fault
  const EPI = [FD[0] * -40, FD[1] * -40];                  // where the wave starts, on the fault

  // the ground before the fault moved it: rolling relief, a ridge beside the fault, a stream valley across it
  function relief(x, z) {
    const a = along(x, z), b = across(x, z);
    let h = 41 + fbm(x * 0.013 + 5, z * 0.013 - 4) * 8 + fbm(x * 0.055 + 1.7, z * 0.055 - 0.3) * 1.2;
    h += 7 * Math.exp(-(((b - 52) / 24) ** 2));
    h -= 5.5 * Math.exp(-(((a + 6 + 7 * Math.sin(b * 0.045)) / 6.5) ** 2));
    return h;
  }
  // each side of the fault slid past the other and one side dropped; a sag follows the trace
  function faulted(x, z) {
    const b = across(x, z), k = b >= 0 ? 0.5 : -0.5;
    return relief(x - FD[0] * SLIP * k, z - FD[1] * SLIP * k) + THROW * k - 1.6 * Math.exp(-((b / 2.6) ** 2));
  }
  function fieldDist(x, z) {   // signed distance to the field's rounded rectangle
    const qx = Math.abs(x - FIELD.x) - FIELD.hw + FIELD.r, qz = Math.abs(z - FIELD.z) - FIELD.hd + FIELD.r;
    return Math.hypot(Math.max(qx, 0), Math.max(qz, 0)) + Math.min(Math.max(qx, qz), 0) - FIELD.r;
  }
  const LEVEL = faulted(FIELD.x, FIELD.z);
  function ground(x, z) {
    const h = faulted(x, z);
    return h + (LEVEL - h) * smooth(4, 0, fieldDist(x, z));
  }

  // lidar-like rows of points, shaded by a light from the north-west
  const small = innerWidth < 700;
  const ROW = small ? 1.25 : 0.8, STEP = small ? 0.42 : 0.3;
  const pos = [], cls = [], rr = [], sh = [];
  const shade = (x, z) => {
    const e = 0.6;
    const gx = (ground(x + e, z) - ground(x - e, z)) / (2 * e), gz = (ground(x, z + e) - ground(x, z - e)) / (2 * e);
    const n0 = -gx * 2.2, n2 = -gz * 2.2, l = Math.hypot(n0, 1, n2);
    return Math.max(0, (n0 * -0.55 + 0.62 + n2 * -0.56) / l);
  };
  for (let z = -D; z <= D; z += ROW) {
    const bend = Math.sin(z * 0.013) * 1.8;
    for (let x = -W; x <= W; x += STEP * (0.7 + rnd() * 0.6)) {
      const zz = z + bend * (x / W) + (rnd() - 0.5) * 0.18;
      if ((x / W) ** 2 + (zz / D) ** 2 > 1.04) continue;
      pos.push(x, ground(x, zz) + (rnd() - 0.5) * 0.06, zz);
      cls.push(fieldDist(x, zz) < 0 ? 3 : 0);
      rr.push(rnd());
      sh.push(shade(x, zz));
    }
  }
  // the scarp: the face the fault opened, scanned as a thin wall of points along the trace
  for (let a = -150; a <= 150; a += STEP * 1.6) {
    const x0 = FD[0] * a, z0 = FD[1] * a;
    if ((x0 / W) ** 2 + (z0 / D) ** 2 > 0.98) continue;
    const lowY = faulted(x0 - FN[0] * 0.05, z0 - FN[1] * 0.05), highY = faulted(x0 + FN[0] * 0.05, z0 + FN[1] * 0.05);
    for (let y = lowY; y < highY; y += small ? 0.5 : 0.32) {
      const j = (rnd() - 0.5) * 0.3;
      pos.push(x0 + FN[0] * j, y, z0 + FN[1] * j);
      cls.push(1);
      rr.push(rnd());
      sh.push(0.8 + 0.2 * rnd());
    }
  }
  const N = cls.length;
  const POS = new Float32Array(pos), CLS = new Float32Array(cls), RND = new Float32Array(rr), SHD = new Float32Array(sh);

  /* ---------- matrices ---------- */
  const persp = (fov, asp, n, f) => { const t = 1 / Math.tan(fov / 2); return [t / asp, 0, 0, 0, 0, t, 0, 0, 0, 0, (f + n) / (n - f), -1, 0, 0, (2 * f * n) / (n - f), 0]; };
  function lookAt(e, c) {
    let zx = e[0] - c[0], zy = e[1] - c[1], zz = e[2] - c[2];
    let l = Math.hypot(zx, zy, zz); zx /= l; zy /= l; zz /= l;
    let xx = zz, xz = -zx; l = Math.hypot(xx, xz); xx /= l; xz /= l;
    const yx = zy * xz, yy = zz * xx - zx * xz, yz = -zy * xx;
    return [xx, yx, zx, 0, 0, yy, zy, 0, xz, yz, zz, 0, -(xx * e[0] + xz * e[2]), -(yx * e[0] + yy * e[1] + yz * e[2]), -(zx * e[0] + zy * e[1] + zz * e[2]), 1];
  }
  const mul = (a, b) => { const o = new Array(16); for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) { let s = 0; for (let k = 0; k < 4; k++) s += a[k * 4 + j] * b[i * 4 + k]; o[i * 4 + j] = s; } return o; };

  /* ---------- the shaders: colour by height, the scarp a step lighter, the wave lifts and lights what it passes,
     the field stays lime. Classes: 0 ground, 1 the scarp, 3 the field. ---------- */
  const VS = `attribute vec3 p; attribute float c; attribute float r; attribute float sh;
uniform mat4 m; uniform vec2 off; uniform float dpr, size, wave, alpha, near, far;
uniform vec3 lo, mid, hi, acc; uniform vec2 hr, ext, epi;
varying vec4 col;
void main(){
  float dist = length(p.xz - epi);
  float d = wave - dist;
  float w = d >= 0. ? .6 * exp(-d / 2.4) + .4 * exp(-d / 22.) : exp(d / .8);
  vec3 q3 = p; q3.y += .9 * exp(-pow((dist - wave) / 2.2, 2.));
  vec4 q = m * vec4(q3, 1.); q.xy += off * q.w; gl_Position = q;
  float h = clamp((p.y - hr.x) / (hr.y - hr.x), 0., 1.);
  vec3 k = h < .5 ? mix(lo, mid, h * 2.) : mix(mid, hi, (h - .5) * 2.);
  k *= .56 + .62 * sh;
  if (c > .5 && c < 1.5) k = mix(k, hi, .45);
  k = mix(k, hi * 1.15, min(1., w * 1.1));
  float found = c > 2.5 ? 1. : 0.;
  if (found > .5) k = mix(acc, hi, min(.35, w * .35));
  float fd = clamp(1. - (q.w - near) / (far - near), .3, 1.);
  float edge = smoothstep(1., .74, length(p.xz / ext));
  gl_PointSize = clamp(size * dpr * 260. / q.w * (.8 + .4 * r) * (1. + .35 * w), 1. * dpr, 3.6 * dpr);
  col = vec4(k, mix(fd * edge * min(1., .74 + .5 * w), edge, found) * alpha);
}`;
  const FS = `precision mediump float; varying vec4 col;
void main(){ vec2 d = gl_PointCoord - .5; float e = dot(d, d); if (e > .25) discard; float a = col.a * smoothstep(.25, .12, e); gl_FragColor = vec4(col.rgb * a, a); }`;

  function Cloud(canvas, o) {
    const gl = canvas.getContext("webgl", { antialias: false, premultipliedAlpha: true, alpha: true });
    if (!gl) return null;
    const mk = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); return s; };
    const pr = gl.createProgram();
    gl.attachShader(pr, mk(gl.VERTEX_SHADER, VS)); gl.attachShader(pr, mk(gl.FRAGMENT_SHADER, FS)); gl.linkProgram(pr);
    if (!gl.getProgramParameter(pr, gl.LINK_STATUS)) return null;
    gl.useProgram(pr);
    const buf = (data, name, n) => {
      const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
      const l = gl.getAttribLocation(pr, name); gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, n, gl.FLOAT, false, 0, 0);
    };
    buf(POS, "p", 3); buf(CLS, "c", 1); buf(RND, "r", 1); buf(SHD, "sh", 1);
    const U = {};
    ["m", "off", "dpr", "size", "wave", "alpha", "near", "far", "lo", "mid", "hi", "acc", "hr", "ext", "epi"].forEach((n) => (U[n] = gl.getUniformLocation(pr, n)));
    gl.uniform3fv(U.lo, COL.lo); gl.uniform3fv(U.mid, COL.mid); gl.uniform3fv(U.hi, COL.hi); gl.uniform3fv(U.acc, COL.acc);
    gl.uniform2f(U.hr, 30, 56); gl.uniform2f(U.ext, W + 4, D + 4); gl.uniform2f(U.epi, EPI[0], EPI[1]); gl.uniform1f(U.dpr, DPR);
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA); gl.disable(gl.DEPTH_TEST);
    const st = { alpha: reduce ? 1 : 0, yaw: o.yaw, px: 0, py: 0, tpx: 0, tpy: 0, w: 0, h: 0, mvp: null, off: [0, 0] };
    function resize() {
      const r = canvas.getBoundingClientRect(); st.w = r.width; st.h = r.height;
      canvas.width = Math.max(1, Math.round(r.width * DPR)); canvas.height = Math.max(1, Math.round(r.height * DPR));
      gl.viewport(0, 0, canvas.width, canvas.height);
    }
    resize();
    function draw(t, dt) {
      const ease = (a, b, k) => a + (b - a) * Math.min(1, k * dt);
      st.alpha = ease(st.alpha, 1, 2.2);
      st.px = ease(st.px, st.tpx, 3); st.py = ease(st.py, st.tpy, 3);
      const lay = o.layout(st.w, st.h);
      const yaw = st.yaw + st.px * 0.07, pitch = lay.pitch + st.py * 0.05, R = lay.dist;
      const tg = [lay.tx || 0, 44, lay.tz || 0];
      const eye = [tg[0] + R * Math.cos(pitch) * Math.sin(yaw), tg[1] + R * Math.sin(pitch), tg[2] + R * Math.cos(pitch) * Math.cos(yaw)];
      st.mvp = mul(persp(lay.fov, st.w / st.h, 20, 900), lookAt(eye, tg)); st.off = lay.off;
      gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
      gl.uniformMatrix4fv(U.m, false, st.mvp); gl.uniform2fv(U.off, lay.off);
      gl.uniform1f(U.size, lay.size); gl.uniform1f(U.alpha, st.alpha);
      gl.uniform1f(U.near, R - 170); gl.uniform1f(U.far, R + 170);
      gl.uniform1f(U.wave, o.wave(t));
      gl.drawArrays(gl.POINTS, 0, N);
    }
    function project(p) {
      const m = st.mvp; if (!m) return null;
      const x = m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12], y = m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13], w = m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15];
      if (w <= 0) return null;
      return [((x / w + st.off[0]) * 0.5 + 0.5) * st.w, (1 - ((y / w + st.off[1]) * 0.5 + 0.5)) * st.h];
    }
    return { st, draw, resize, project, canvas };
  }

  /* the wave: leaves the fault every 7.5 s and crosses the ground in 5.6 s on an ease-in-out, then rests */
  const waveAt = (t) => {
    const k = (t % 7.5) / 5.6;
    if (k > 1) return 999;
    const e = k < 0.5 ? 4 * k * k * k : 1 - (-2 * k + 2) ** 3 / 2;
    return e * 200;
  };

  /* ---------- the hero ---------- */
  const heroCanvas = document.querySelector("[data-cloud]");
  const cloud = heroCanvas && Cloud(heroCanvas, {
    yaw: 1.27,   // the fault starts out crossing the view on a diagonal
    wave: waveAt,
    layout: (w) => w < 960
      ? { pitch: 0.55, dist: w < 700 ? 290 : 280, fov: 0.62, off: [0, -0.56], size: 1.2, tx: 30, tz: -24 }
      : { pitch: 0.44, dist: w > 1700 ? 238 : 250, fov: 0.6, off: [0.3, -0.08], size: 1.3, tx: 16, tz: -12 },
  });

  if (cloud) {
    const hero = heroCanvas.closest(".hero");
    const toggle = document.querySelector("[data-cloud-toggle]");
    const faultAt = 28;
    const anchors = {
      fault: [FD[0] * faultAt, ground(FD[0] * faultAt, FD[1] * faultAt) + 0.6, FD[1] * faultAt],
      field: [FIELD.x, LEVEL + 0.4, FIELD.z],
    };
    const callouts = [...document.querySelectorAll("[data-at]")]
      .map((el) => ({ el, p: anchors[el.dataset.at] }))
      .filter((c) => c.p);

    // on a narrow screen the cloud sits under the text, so a label must clear the text block
    const heroText = hero.querySelector(".hero__text");
    let textBottom = 0;
    const measure = () => { textBottom = heroText ? heroText.getBoundingClientRect().bottom - hero.getBoundingClientRect().top : 0; };
    measure();
    addEventListener("resize", measure);
    if (document.fonts) document.fonts.ready.then(measure);
    function placeCallouts() {
      const { w, h } = cloud.st;
      callouts.forEach(({ el, p }) => {
        const s = cloud.project(p);
        const ok = !!s && (w < 960
          ? s[1] - 104 > textBottom && s[1] < h - 30 && s[0] > 24 && s[0] < w - 24
          : s[0] > w * 0.46 && s[0] < w - 40 && s[1] > 120 && s[1] < h - 40);
        if (s) el.style.transform = `translate3d(${s[0].toFixed(1)}px, ${s[1].toFixed(1)}px, 0)`;
        el.classList.toggle("is-hidden", !ok);
        el.classList.toggle("is-flip", !!s && s[0] > w - 220);
      });
    }

    let clock = 0, last = 0, raf = 0, paused = false, seen = true;
    const running = () => !reduce && !paused && seen && !document.hidden;
    function frame(now) {
      raf = 0;
      const dt = last ? Math.min(0.05, (now - last) / 1000) : 0;
      last = now;
      clock += dt;
      if (!reduce) cloud.st.yaw += dt * ((Math.PI * 2) / 120);   // one turn every two minutes
      cloud.draw(reduce ? 3.1 : clock, reduce ? 1 : dt);
      placeCallouts();
      if (running()) raf = requestAnimationFrame(frame);
    }
    function kick() { if (!raf && running()) { last = 0; raf = requestAnimationFrame(frame); } }
    function still() { requestAnimationFrame((now) => { last = 0; frame(now); }); }

    new IntersectionObserver(([e]) => { seen = e.isIntersecting; kick(); }, { rootMargin: "80px" }).observe(heroCanvas);
    document.addEventListener("visibilitychange", kick);
    addEventListener("resize", () => { cloud.resize(); if (!running()) still(); });
    hero.addEventListener("pointermove", (e) => {
      const r = hero.getBoundingClientRect();
      cloud.st.tpx = ((e.clientX - r.left) / r.width - 0.5) * 2;
      cloud.st.tpy = ((e.clientY - r.top) / r.height - 0.5) * 2;
    });
    if (toggle) toggle.addEventListener("click", () => {
      paused = !paused;
      toggle.textContent = paused ? "Hareketi başlat" : "Hareketi durdur";
      kick();
    });

    root.classList.add("cloud-on");
    if (reduce) still(); else kick();
  }

  /* ---------- the footer wordmark, scanned once each time it comes into view ---------- */
  const fm = document.querySelector("[data-points-word]");
  if (fm) {
    const cv = fm.querySelector("canvas"), g = cv && cv.getContext("2d");
    let dots = [], start = 0, raf = 0;
    function build() {
      const w = fm.clientWidth, h = fm.clientHeight;
      cv.width = Math.round(w * DPR); cv.height = Math.round(h * DPR);
      const o = document.createElement("canvas"); o.width = w; o.height = h;
      const og = o.getContext("2d");
      const face = css.getPropertyValue("--font-display");
      og.font = `200 100px ${face}`;
      const fs = Math.min(h * 1.3, (100 * w) / og.measureText(fm.dataset.pointsWord).width);
      og.font = `200 ${fs}px ${face}`;
      if ("letterSpacing" in og) og.letterSpacing = `${(-0.04 * fs).toFixed(1)}px`;
      og.fillStyle = rgb(COL.hi, 1);
      og.textBaseline = "alphabetic";
      og.fillText(fm.dataset.pointsWord, -fs * 0.03, h * 0.94);
      const px = og.getImageData(0, 0, w, h).data, step = w < 700 ? 3.2 : 4.2;
      dots = []; seed = 77;
      for (let y = 0; y < h; y += step) {
        for (let x = 0; x < w; x += step * (0.8 + rnd() * 0.4)) {
          const jx = x + (rnd() - 0.5) * step * 0.5, jy = y + (rnd() - 0.5) * step * 0.3;
          if (px[(Math.floor(jy) * w + Math.floor(jx)) * 4 + 3] > 120) dots.push([jx, jy, rnd()]);
        }
      }
    }
    function paint(now) {
      raf = 0;
      const w = fm.clientWidth, h = fm.clientHeight;
      g.setTransform(DPR, 0, 0, DPR, 0, 0); g.clearRect(0, 0, w, h);
      const t = reduce ? 2 : (now - start) / 2600;
      const sx = t <= 1 ? -40 + t * (w + 80) : -1e6;
      for (const [x, y, r] of dots) {
        const k = 1 - y / h, d = sx - x;
        const lit = t > 1 ? 0 : d >= 0 ? 0.6 * Math.exp(-d / 6) + 0.4 * Math.exp(-d / 120) : Math.exp(d / 3);
        const base = COL.mid.map((v, j) => v + (COL.hi[j] - v) * k * 0.5);
        g.fillStyle = rgb(base.map((v, j) => v + (COL.hi[j] - v) * lit * 0.9), 0.6 + 0.4 * lit);
        g.fillRect(x, y, 1.3 + r * 0.6, 1.3 + r * 0.6);
      }
      if (t <= 1 && !reduce) raf = requestAnimationFrame(paint);
    }
    if (g) {
      const ready = document.fonts ? document.fonts.load(`200 100px ${css.getPropertyValue("--font-display")}`) : Promise.resolve();
      ready.catch(() => {}).then(() => {
        build();
        fm.classList.add("is-on");
        paint(performance.now() + 1e7);   // at rest until the word comes into view
        new IntersectionObserver(([e]) => {
          if (e.isIntersecting && !raf) { start = performance.now(); raf = requestAnimationFrame(paint); }
        }, { threshold: 0.4 }).observe(fm);
      });
      addEventListener("resize", () => { if (!dots.length) return; build(); paint(performance.now() + 1e7); });
    }
  }
})();
