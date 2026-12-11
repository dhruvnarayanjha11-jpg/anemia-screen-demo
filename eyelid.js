// Eyelid math with no page code, so ml/check_app_parity.py can run it outside the browser.
// Each function is an exact copy of one in ml/common.py. Change both together.
"use strict";

const SEG_MAX_SIDE = 400, SEG_QUANTILE = 0.8, SEG_OPEN = 2, SEG_CLOSE = 3;

// common.shrink: nearest-pixel downscale so the longest side is <= SEG_MAX_SIDE.
// rgba: Uint8ClampedArray-like (4 values per pixel). Returns {w, h, rgb: Float64Array 0..1, alpha: Uint8Array}.
function shrinkRGBA(rgba, w, h) {
  const s = Math.max(w, h) / SEG_MAX_SIDE;
  const nw = s > 1 ? Math.floor(w / s) : w, nh = s > 1 ? Math.floor(h / s) : h;
  const rgb = new Float64Array(nw * nh * 3), alpha = new Uint8Array(nw * nh);
  for (let y = 0; y < nh; y++) {
    const sy = s > 1 ? Math.min(Math.floor(y * s), h - 1) : y;
    for (let x = 0; x < nw; x++) {
      const sx = s > 1 ? Math.min(Math.floor(x * s), w - 1) : x;
      const i = (sy * w + sx) * 4, o = y * nw + x;
      rgb[o * 3] = rgba[i] / 255; rgb[o * 3 + 1] = rgba[i + 1] / 255; rgb[o * 3 + 2] = rgba[i + 2] / 255;
      alpha[o] = rgba[i + 3];
    }
  }
  return {w: nw, h: nh, rgb, alpha};
}

// numpy's default ("linear") quantile of an unsorted array.
function quantile(arr, q) {
  const v = Float64Array.from(arr).sort(), pos = q * (v.length - 1), lo = Math.floor(pos), hi = Math.min(lo + 1, v.length - 1);
  return v[lo] + (v[hi] - v[lo]) * (pos - lo);
}

// scipy.ndimage binary erosion / dilation with the 3x3 cross; pixels outside the image count as 0.
function erode(m, w, h) {
  const o = new Uint8Array(m.length);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const p = y * w + x;
    o[p] = m[p] && x > 0 && m[p - 1] && x < w - 1 && m[p + 1] && y > 0 && m[p - w] && y < h - 1 && m[p + w] ? 1 : 0;
  }
  return o;
}
function dilate(m, w, h) {
  const o = new Uint8Array(m.length);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const p = y * w + x;
    o[p] = m[p] || (x > 0 && m[p - 1]) || (x < w - 1 && m[p + 1]) || (y > 0 && m[p - w]) || (y < h - 1 && m[p + w]) ? 1 : 0;
  }
  return o;
}
const repeat = (f, m, w, h, n) => { for (let i = 0; i < n; i++) m = f(m, w, h); return m; };

// Keep only the biggest 4-connected blob (ties go to the one found first, like scipy.ndimage.label).
function largestBlob(m, w, h) {
  const lab = new Int32Array(m.length), stack = new Int32Array(m.length);
  let best = 0, bestSize = 0, n = 0;
  for (let s = 0; s < m.length; s++) {
    if (!m[s] || lab[s]) continue;
    n++; let size = 0, top = 0; stack[top++] = s; lab[s] = n;
    while (top) {
      const p = stack[--top], x = p % w; size++;
      const nb = [x > 0 ? p - 1 : -1, x < w - 1 ? p + 1 : -1, p >= w ? p - w : -1, p < m.length - w ? p + w : -1];
      for (const q of nb) if (q >= 0 && m[q] && !lab[q]) { lab[q] = n; stack[top++] = q; }
    }
    if (size > bestSize) { bestSize = size; best = n; }
  }
  const o = new Uint8Array(m.length);
  if (best) for (let p = 0; p < m.length; p++) o[p] = lab[p] === best ? 1 : 0;
  return o;
}

// common.find_eyelid: the reddest blob = the inner-eyelid strip. Returns Uint8Array mask.
function findEyelid(img, q = SEG_QUANTILE) {
  const {w, h, rgb} = img, N = w * h, ei = new Float64Array(N), ok = new Uint8Array(N), vals = [];
  for (let p = 0; p < N; p++) {
    const r = rgb[p * 3], g = rgb[p * 3 + 1], b = rgb[p * 3 + 2];
    ei[p] = Math.log(r + 1e-3) - Math.log(g + 1e-3);
    const br = (r + g + b) / 3;
    if (br > 0.12 && br < 0.95) { ok[p] = 1; vals.push(ei[p]); }
  }
  if (vals.length < 50) return new Uint8Array(N);
  const thr = quantile(vals, q);
  let m = new Uint8Array(N);
  for (let p = 0; p < N; p++) m[p] = ok[p] && ei[p] > thr ? 1 : 0;
  m = repeat(dilate, repeat(erode, m, w, h, SEG_OPEN), w, h, SEG_OPEN);   // opening
  m = largestBlob(m, w, h);
  return repeat(erode, repeat(dilate, m, w, h, SEG_CLOSE), w, h, SEG_CLOSE); // closing
}

// sRGB [0..1] -> CIE Lab, same constants as common._srgb_to_lab.
function srgbToLab(r, g, b) {
  const lin = c => (c > 0.04045 ? ((c + 0.055) / 1.055) ** 2.4 : c / 12.92);
  r = lin(r); g = lin(g); b = lin(b);
  const X = (0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.95047;
  const Y = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 1.0;
  const Z = (0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.08883;
  const f = t => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
  const fx = f(X), fy = f(Y), fz = f(Z);
  return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)];
}

// common.color_features on the masked image (pixels outside the mask count as black).
function colorFeatures(img, mask) {
  const {w, h, rgb} = img, N = w * h;
  const pick = [];
  for (let p = 0; p < N; p++) {
    const k = mask[p] ? 1 : 0, br = k * (rgb[p * 3] + rgb[p * 3 + 1] + rgb[p * 3 + 2]) / 3;
    if (br > 0.08 && br < 0.97) pick.push(p);
  }
  const useAll = pick.length < 50, n = useAll ? N : pick.length;
  const R = new Float64Array(n), G = new Float64Array(n), B = new Float64Array(n);
  const EI = new Float64Array(n), L = new Float64Array(n), A = new Float64Array(n), Bl = new Float64Array(n);
  let sr = 0, sg = 0, sb = 0, rc = 0, gc = 0, se = 0, sL = 0, sA = 0, sB = 0;
  for (let i = 0; i < n; i++) {
    const p = useAll ? i : pick[i], k = mask[p] ? 1 : 0;
    const r0 = k * rgb[p * 3], g0 = k * rgb[p * 3 + 1], b0 = k * rgb[p * 3 + 2];
    const r = r0 + 1e-4, g = g0 + 1e-4, b = b0 + 1e-4, s = r + g + b;
    const lab = srgbToLab(r0, g0, b0);
    R[i] = r; G[i] = g; B[i] = b; EI[i] = Math.log(r) - Math.log(g); L[i] = lab[0]; A[i] = lab[1]; Bl[i] = lab[2];
    sr += r; sg += g; sb += b; rc += r / s; gc += g / s; se += EI[i]; sL += lab[0]; sA += lab[1]; sB += lab[2];
  }
  return {
    r: sr / n, g: sg / n, b: sb / n, r_chroma: rc / n, g_chroma: gc / n,
    erythema_mean: se / n, erythema_p75: quantile(EI, 0.75), erythema_p25: quantile(EI, 0.25),
    lab_L: sL / n, lab_a: sA / n, lab_b: sB / n, lab_a_p75: quantile(A, 0.75),
  };
}

// The baseline models exported by ml/baseline.py: standardize, then a linear score.
function linear(model, feats, names) {
  let z = model.intercept;
  names.forEach((f, i) => { z += model.coef[i] * (feats[f] - model.mean[i]) / model.scale[i]; });
  return z;
}
function baselinePredict(meta, feats) {
  return {prob: 1 / (1 + Math.exp(-linear(meta.anemia, feats, meta.features))), hb: linear(meta.hb, feats, meta.features)};
}

// Photo -> eyelid mask. A cut-out with transparency (like the dataset PNGs) uses its own outline.
function eyelidMask(img) {
  const N = img.w * img.h; let clear = 0;
  for (let p = 0; p < N; p++) if (img.alpha[p] <= 127) clear++;
  if (clear / N > 0.01) return {mask: Uint8Array.from(img.alpha, a => (a > 127 ? 1 : 0)), source: "outline"};
  return {mask: findEyelid(img), source: "auto"};
}
