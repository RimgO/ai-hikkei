// 画像 → 奥行き推定 → 3D筆致データ。すべて端末内で処理する。
let session = null;

async function getBytes(url, label) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(url + ' ' + r.status);
  const rd = r.body.getReader(), parts = [];
  let n = 0;
  for (;;) {
    const { done, value } = await rd.read();
    if (done) break;
    parts.push(value); n += value.length;
    postMessage({ type: 'progress', text: `${label} ${(n / 1048576).toFixed(1)}MB` });
  }
  const out = new Uint8Array(n);
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}

function fromBase64(a) {
  const t = new Uint8Array(128), n = a.length;
  [...'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/'].forEach((c, i) => t[c.charCodeAt(0)] = i);
  const out = new Uint8Array(n / 4 * 3 - (a[n - 1] === 61) - (a[n - 2] === 61));
  for (let i = 0, o = 0; i < n; i += 4) {
    const v = t[a[i]] << 18 | t[a[i + 1]] << 12 | t[a[i + 2]] << 6 | t[a[i + 3]];
    out[o++] = v >> 16; out[o++] = v >> 8; out[o++] = v;
  }
  return out;
}

async function loadModel() {
  if (session) return session;
  const ort = await import('./ort/ort.wasm.min.js');
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = { mjs: new URL('./ort/ort-wasm-simd-threaded.js', self.location.href).href };
  ort.env.wasm.wasmBinary = (await getBytes('./ort/ort-wasm-simd-threaded.wasm', '推論エンジンを読み込み中')).buffer;
  const raw = await getBytes('./model/midas-small-int8.json', '奥行きモデルを読み込み中');
  const from = raw.indexOf(34, raw.indexOf(58, 30)) + 1, to = raw.lastIndexOf(34), bytes = fromBase64(raw.subarray(from, to));
  const s = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] });
  session = { s, ort };
  return session;
}

// ---- 小さな画像処理 ----
const clamp = (x, a, b) => x < a ? a : x > b ? b : x;

function boxBlur(src, W, H, r) {
  r = Math.max(1, Math.round(r));
  const tmp = new Float32Array(W * H), out = new Float32Array(W * H), k = 1 / (2 * r + 1);
  for (let y = 0; y < H; y++) {
    const o = y * W;
    let s = 0;
    for (let i = -r; i <= r; i++) s += src[o + clamp(i, 0, W - 1)];
    for (let x = 0; x < W; x++) {
      tmp[o + x] = s * k;
      s += src[o + Math.min(W - 1, x + r + 1)] - src[o + Math.max(0, x - r)];
    }
  }
  for (let x = 0; x < W; x++) {
    let s = 0;
    for (let i = -r; i <= r; i++) s += tmp[clamp(i, 0, H - 1) * W + x];
    for (let y = 0; y < H; y++) {
      out[y * W + x] = s * k;
      s += tmp[Math.min(H - 1, y + r + 1) * W + x] - tmp[Math.max(0, y - r) * W + x];
    }
  }
  return out;
}
const smooth = (s, W, H, r) => boxBlur(boxBlur(s, W, H, r), W, H, r);

function minMax(src, W, H, r, isMin) { // 分離型の最小/最大値フィルタ(van Herk法)
  const f = isMin ? Math.min : Math.max, pad = isMin ? Infinity : -Infinity, k = 2 * r + 1;
  const pass = (a, n, m, sn, sm) => {
    const o = new Float32Array(a.length), L = n + 2 * r, g = new Float32Array(L), h = new Float32Array(L);
    for (let q = 0; q < m; q++) {
      const v = i => i < r || i >= n + r ? pad : a[q * sm + (i - r) * sn];
      for (let i = 0; i < L; i++) g[i] = i % k ? f(g[i - 1], v(i)) : v(i);
      for (let i = L - 1; i >= 0; i--) h[i] = i === L - 1 || i % k === k - 1 ? v(i) : f(h[i + 1], v(i));
      for (let i = 0; i < n; i++) o[q * sm + i * sn] = f(h[i], g[i + 2 * r]);
    }
    return o;
  };
  return pass(pass(src, W, H, 1, W), H, W, W, 1);
}

function resizeBilinear(src, w, h, W, H) {
  const out = new Float32Array(W * H);
  for (let y = 0; y < H; y++) {
    const fy = clamp((y + .5) * h / H - .5, 0, h - 1), y0 = fy | 0, y1 = Math.min(h - 1, y0 + 1), ty = fy - y0;
    for (let x = 0; x < W; x++) {
      const fx = clamp((x + .5) * w / W - .5, 0, w - 1), x0 = fx | 0, x1 = Math.min(w - 1, x0 + 1), tx = fx - x0;
      out[y * W + x] = (src[y0 * w + x0] * (1 - tx) + src[y0 * w + x1] * tx) * (1 - ty) + (src[y1 * w + x0] * (1 - tx) + src[y1 * w + x1] * tx) * ty;
    }
  }
  return out;
}

function guided(I, p, W, H, r, eps) { // 画像の輪郭に奥行きの輪郭を合わせる
  const n = W * H, mul = (a, b) => { const o = new Float32Array(n); for (let i = 0; i < n; i++) o[i] = a[i] * b[i]; return o; };
  const mI = boxBlur(I, W, H, r), mp = boxBlur(p, W, H, r), cIp = boxBlur(mul(I, p), W, H, r), cII = boxBlur(mul(I, I), W, H, r);
  const a = new Float32Array(n), b = new Float32Array(n);
  for (let i = 0; i < n; i++) { a[i] = (cIp[i] - mI[i] * mp[i]) / (cII[i] - mI[i] * mI[i] + eps); b[i] = mp[i] - a[i] * mI[i]; }
  const ma = boxBlur(a, W, H, r), mb = boxBlur(b, W, H, r), o = new Float32Array(n);
  for (let i = 0; i < n; i++) o[i] = clamp(ma[i] * I[i] + mb[i], 0, 1);
  return o;
}

async function inferDepth(R, G, B, W, H) {
  const { s, ort } = await loadModel();
  postMessage({ type: 'progress', text: '奥行きを推定中' });
  const N = 256, inp = new Float32Array(3 * N * N);
  [R, G, B].forEach((c, k) => {
    const f = Math.max(W, H) / N, b = f > 1.5 ? boxBlur(c, W, H, f / 2) : c;
    inp.set(resizeBilinear(b, W, H, N, N), k * N * N);
  });
  const res = await s.run({ [s.inputNames[0]]: new ort.Tensor('float32', inp, [1, 3, N, N]) });
  const d = Float32Array.from(res[s.outputNames[0]].data), so = d.slice().sort();
  const lo = so[so.length * .005 | 0], hi = so[so.length * .995 | 0], k = 1 / Math.max(1e-6, hi - lo);
  for (let i = 0; i < d.length; i++) d[i] = clamp((d[i] - lo) * k, 0, 1);
  return d;
}

function rng(seed) { return () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }

// 前景の裏に隠れた背景を、周囲の背景色から埋める(push-pull)
function pushPull(chs, w, W, H) {
  if (W <= 2 || H <= 2) {
    let sw = 0; for (const x of w) sw += x;
    return chs.map(c => { let s = 0; for (let i = 0; i < c.length; i++) s += c[i] * w[i]; return new Float32Array(c.length).fill(sw ? s / sw : .5); });
  }
  const w2 = Math.ceil(W / 2), h2 = Math.ceil(H / 2), sw = new Float32Array(w2 * h2), sc = chs.map(() => new Float32Array(w2 * h2));
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const i = y * W + x, j = (y >> 1) * w2 + (x >> 1); sw[j] += w[i];
    for (let k = 0; k < chs.length; k++) sc[k][j] += chs[k][i] * w[i];
  }
  for (let j = 0; j < sw.length; j++) if (sw[j] > 0) { for (const c of sc) c[j] /= sw[j]; sw[j] = Math.min(1, sw[j]); }
  const low = pushPull(sc, sw, w2, h2);
  return chs.map((c, k) => {
    const up = resizeBilinear(low[k], w2, h2, W, H), o = new Float32Array(W * H);
    for (let i = 0; i < o.length; i++) o[i] = c[i] * w[i] + up[i] * (1 - w[i]);
    return o;
  });
}

function build(R, G, B, W, H, D0) {
  const n = W * H, M = Math.max(W, H), sc = M / 768, rand = rng(7);
  const L = new Float32Array(n);
  for (let i = 0; i < n; i++) L[i] = .3 * R[i] + .59 * G[i] + .11 * B[i];

  // 奥行きの仕上げ: 輪郭合わせ → 段差を手前か奥のどちらかに寄せる
  let D = guided(L, D0, W, H, Math.round(7 * sc) + 1, 2e-3);
  { const r = Math.round(5 * sc) + 1, lo = minMax(D, W, H, r, true), hi = minMax(D, W, H, r, false);
    for (let i = 0; i < n; i++) { const g = hi[i] - lo[i]; if (g > .1) { const t = (D[i] - lo[i]) / g, s = clamp((t - .5) * 14 + .5, 0, 1); D[i] = lo[i] + g * s; } } }

  // 筆の向き: 構造テンソル(細かい流れ + 大きな流れ)
  const Ls = boxBlur(L, W, H, 1), Jx = new Float32Array(n), Jy = new Float32Array(n), Jc = new Float32Array(n);
  for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) {
    const i = y * W + x, gx = Ls[i + 1] - Ls[i - 1], gy = Ls[i + W] - Ls[i - W];
    Jx[i] = gx * gx; Jy[i] = gy * gy; Jc[i] = gx * gy;
  }
  const field = (r1, r2, k) => {
    const a = [Jx, Jy, Jc].map(j => smooth(j, W, H, r1 * sc)), b = [Jx, Jy, Jc].map(j => smooth(j, W, H, r2 * sc)), o = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const xx = a[0][i] + k * b[0][i], yy = a[1][i] + k * b[1][i], xy = a[2][i] + k * b[2][i];
      o[i] = .5 * Math.atan2(2 * xy, xx - yy) + Math.PI / 2;
    }
    return o;
  };
  const angFine = field(2, 14, .06), angCoarse = field(9, 40, .25);

  // 視差の傾き(段差をまたがないよう、小さいほうの差分を使う)
  const grad = (F, x, y) => {
    const s = 3, i = y * W + x, mm = (a, b) => a * b <= 0 ? 0 : Math.abs(a) < Math.abs(b) ? a : b;
    const gx = mm(F[y * W + Math.min(W - 1, x + s)] - F[i], F[i] - F[y * W + Math.max(0, x - s)]);
    const gy = mm(F[Math.min(H - 1, y + s) * W + x] - F[i], F[i] - F[Math.max(0, y - s) * W + x]);
    return [clamp(gx * M / s, -6, 6), clamp(gy * M / s, -6, 6)];
  };

  // 隠れた背景
  const rr = Math.round(100 * sc), m1 = minMax(D, W, H, rr, true), m2 = minMax(m1, W, H, rr, true);
  const hole = new Uint8Array(n), known = new Float32Array(n);
  let holes = 0;
  for (let i = 0; i < n; i++) { hole[i] = D[i] - m1[i] > .1 ? 1 : 0; holes += hole[i]; known[i] = D[i] - m2[i] < .06 ? 1 : 0; }
  const [fR, fG, fB, fD] = holes ? pushPull([R, G, B, D], known, W, H) : [R, G, B, D];

  const out = [], gauss = [];
  const push = (arr, x, y, d, ang, g, hl, hw, r, gg, b, layer) =>
    arr.push((x - W / 2) / M, (y - H / 2) / M, d, ang, g[0], g[1], hl / M, hw / M, r, gg, b, layer + rand() * .98);

  // 裏に回り込んだとき用の背景ストローク
  if (holes) for (const w of [20 * sc, 10 * sc]) {
    const st = w * .7;
    for (let gy = 0; gy < H; gy += st) for (let gx = 0; gx < W; gx += st) {
      const x = clamp(gx + rand() * st | 0, w | 0, W - 1 - w | 0), y = clamp(gy + rand() * st | 0, w | 0, H - 1 - w | 0), i = y * W + x;
      if (!hole[i]) continue;
      const d = Math.max(0, Math.min(fD[i], D[i] - .06) - .004), v = (rand() - .5) * .04;
      push(out, x, y, d, angCoarse[i] + (rand() - .5) * .5, [0, 0], w * 1.5, w * .55, fR[i] + v, fG[i] + v, fB[i] + v, w > 15 * sc ? 0 : 1);
      if (w < 15 * sc) for (let k = 0; k < 3; k++)
        push(gauss, x + (rand() - .5) * st, y + (rand() - .5) * st, d, 0, [0, 0], w * .45, w * .45, fR[i], fG[i], fB[i], 0);
    }
  }

  // 大きな筆 → 小さな筆。小さい筆は細部のある場所だけに置く
  const widths = [30, 15, 8, 4.4, 2.5], thr = [0, 0, .018, .03, .045], ratio = [2.6, 3, 3.3, 3.4, 3.2];
  let prev = null;
  for (let l = 0; l < 5; l++) {
    const w = Math.max(1.6, widths[l] * sc), st = w * (l < 2 ? .62 : .72), br = Math.max(1, w * .22);
    const bl = [R, G, B].map(c => w > 3 ? smooth(c, W, H, br) : c), [r, g, b] = bl;
    let diff = null;
    if (prev && thr[l]) {
      diff = new Float32Array(n);
      for (let i = 0; i < n; i++) diff[i] = Math.abs(r[i] - prev[0][i]) + Math.abs(g[i] - prev[1][i]) + Math.abs(b[i] - prev[2][i]);
      diff = boxBlur(diff, W, H, Math.max(1, w * .35));
    }
    const ang = l < 2 ? angCoarse : angFine, tol = [.3, .24, .2, .18, .18][l];
    for (let gy = 0; gy < H; gy += st) for (let gx = 0; gx < W; gx += st) {
      const x = clamp(gx + rand() * st | 0, 0, W - 1), y = clamp(gy + rand() * st | 0, 0, H - 1), i = y * W + x;
      if (diff && diff[i] < thr[l] * (.6 + .8 * rand())) continue;
      const d = D[i], a = ang[i] + (rand() - .5) * (l < 2 ? .5 : .3), ca = Math.cos(a), sa = Math.sin(a);
      const reach = (dx, dy, max) => { // 色や奥行きが変わる手前で筆を止める
        const s = Math.max(1, max / 8);
        let t = s;
        for (; t <= max; t += s) {
          const X = x + dx * t | 0, Y = y + dy * t | 0;
          if (X < 0 || Y < 0 || X >= W || Y >= H) break;
          const j = Y * W + X;
          if (Math.abs(D[j] - d) > .05 || Math.abs(r[j] - r[i]) + Math.abs(g[j] - g[i]) + Math.abs(b[j] - b[i]) > tol) break;
        }
        return Math.min(max, t - s * .5);
      };
      const ml = w * ratio[l] * .5 * (.75 + .5 * rand()), mw = w * .5;
      const p = reach(ca, sa, ml), q = reach(-ca, -sa, ml), u = reach(-sa, ca, mw), v = reach(sa, -ca, mw);
      const hl = Math.max((p + q) / 2, w * .45), hw = Math.max((u + v) / 2, w * .22), cl = (p - q) / 2, cw = (u - v) / 2;
      push(out, x + ca * cl - sa * cw, y + sa * cl + ca * cw, d, a, grad(D, x, y), hl * 1.12, hw * 1.25, r[i], g[i], b[i], l);
    }
    prev = bl;
  }

  // 比較用のガウシアン
  const st = Math.max(1, Math.sqrt(n / 120000));
  for (let y = st / 2; y < H; y += st) for (let x = st / 2; x < W; x += st) {
    const i = (y | 0) * W + (x | 0);
    push(gauss, x, y, D[i], 0, grad(D, x | 0, y | 0), st * .62, st * .62, R[i], G[i], B[i], 4);
  }

  // 霞の色 = いちばん遠い部分の平均色
  let hr = 0, hg = 0, hb = 0, hn = 0;
  for (let i = 0; i < n; i += 7) if (D[i] < .12) { hr += R[i]; hg += G[i]; hb += B[i]; hn++; }
  const haze = hn > 50 ? [hr / hn, hg / hn, hb / hn] : [.8, .82, .86];
  const mid = Float32Array.from(D.filter((_, i) => i % 11 === 0)).sort();
  return { strokes: new Float32Array(out), gauss: new Float32Array(gauss), haze, pivot: mid[mid.length * .6 | 0] };
}

onmessage = async e => {
  const { id, rgba, W, H, depth, dw, dh } = e.data;
  try {
    const n = W * H, R = new Float32Array(n), G = new Float32Array(n), B = new Float32Array(n);
    for (let i = 0; i < n; i++) { R[i] = rgba[i * 4] / 255; G[i] = rgba[i * 4 + 1] / 255; B[i] = rgba[i * 4 + 2] / 255; }
    let d, w = 256, h = 256, approx = '';
    if (depth) { d = depth; w = dw; h = dh; }
    else try { d = await inferDepth(R, G, B, W, H); }
    catch (err) { // モデルが動かない環境では「下ほど手前」の簡易な奥行きにする
      approx = String(err && err.message || err);
      d = new Float32Array(w * h);
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) d[y * w + x] = Math.pow(y / h, 1.4);
    }
    postMessage({ type: 'progress', text: '筆致を置いています' });
    const r = build(R, G, B, W, H, resizeBilinear(d, w, h, W, H));
    postMessage({ type: 'done', id, W, H, approx, ...r }, [r.strokes.buffer, r.gauss.buffer]);
  } catch (err) { postMessage({ type: 'error', id, text: String(err && err.message || err) }); }
};
