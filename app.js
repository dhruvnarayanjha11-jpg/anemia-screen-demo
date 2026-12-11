// Eyelid anemia check: camera -> crop the guide area -> find the eyelid -> quality checks -> on-device model.
// Nothing here sends the photo anywhere.
"use strict";
const $ = s => document.querySelector(s);
const ORDER = ["s-intro", "s-cam", "s-review", "s-result"];
const show = id => {
  document.querySelectorAll(".screen").forEach(s => s.classList.toggle("on", s.id === id));
  const k = ORDER.indexOf(id);
  document.querySelectorAll("#steps i").forEach((el, i) => { el.className = i < k ? "done" : i === k ? "now" : ""; });
  window.scrollTo(0, 0);
};

// Usage counter: sends only an event name (like "result_no_sign"); the database adds 1 to that day's
// count. No photo, age, sex or ID is sent. Goes to Supabase if config.js is filled in, otherwise to
// the local server. If neither is there, it silently does nothing.
function track(name) {
  try {
    if (window.SUPABASE_URL && window.SUPABASE_ANON_KEY) {
      fetch(SUPABASE_URL.replace(/\/$/, "") + "/rest/v1/rpc/track_event", {
        method: "POST", keepalive: true,
        headers: {"Content-Type": "application/json", apikey: SUPABASE_ANON_KEY, Authorization: "Bearer " + SUPABASE_ANON_KEY},
        body: JSON.stringify({e: name}),
      }).catch(() => {});
      return;
    }
    const body = JSON.stringify({event: name});
    if (!(navigator.sendBeacon && navigator.sendBeacon("api/count", new Blob([body], {type: "application/json"}))))
      fetch("api/count", {method: "POST", headers: {"Content-Type": "application/json"}, body, keepalive: true}).catch(() => {});
  } catch (e) {}
}

let session = null, meta = null, ready = false, stream = null, facing = "environment";
let shot = null; // {crop: ImageData, gains: [r,g,b] | null, card: white-card reading | null, img, mask, source}

// ------------------------------------------------------------ model
async function loadModel() {
  try {
    meta = await (await fetch("model/meta.json", {cache: "no-store"})).json();
    if (meta.model_type !== "color_baseline") {
      // Neural-network export: load onnxruntime-web only when it's needed.
      await new Promise((ok, fail) => {
        const sc = document.createElement("script");
        sc.src = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.min.js";
        sc.onload = ok; sc.onerror = fail; document.head.appendChild(sc);
      });
      ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
      session = await ort.InferenceSession.create("model/model.onnx", {executionProviders: ["wasm"]});
    }
    ready = true;
    $("#modelStatus").className = "pill ready";
    $("#modelStatus").textContent = `Model ready (trained ${meta.trained} on ${meta.n_train} photos).`;
    if (meta.dataset === "synthetic") {
      $("#modelStatus").innerHTML = `<b style="color:#b3261e">Test model only:</b> trained on fake images, so its results are meaningless. Train on a real dataset before trying it on anyone.`;
    }
  } catch (e) {
    $("#modelStatus").className = "pill err";
    $("#modelStatus").textContent = "No model found yet. Train one and run ml/export.py, then reload. You can still try the camera and photo checks.";
  }
}

// ------------------------------------------------------------ intro
const agreeUpdate = () => { $("#start").disabled = !$("#agree").checked; $("#uploadBtn").disabled = !$("#agree").checked; };
$("#agree").onchange = agreeUpdate; agreeUpdate();
$("#sex").onchange = () => { $("#pregRow").hidden = $("#sex").value !== "F"; if ($("#sex").value !== "F") $("#pregnant").checked = false; };

function cutoff() {
  // WHO hemoglobin cutoffs (g/dL). Keep in sync with ml/common.py and check the current WHO guideline.
  const age = parseFloat($("#age").value), sex = $("#sex").value;
  if ($("#pregnant").checked) return 11;
  if (!isNaN(age)) { if (age < 5) return 11; if (age < 12) return 11.5; if (age < 15) return 12; }
  return sex === "M" ? 13 : 12;
}

// ------------------------------------------------------------ camera
async function startCamera() {
  stopCamera(); $("#camErr").hidden = true;
  try {
    stream = await navigator.mediaDevices.getUserMedia({video: {facingMode: facing, width: {ideal: 1920}, height: {ideal: 1440}}, audio: false});
    $("#video").srcObject = stream;
    $("#video").style.transform = facing === "user" ? "scaleX(-1)" : "";
    show("s-cam");
    if (blurOn) window.FaceFocus?.start($("#video"), $("#focusOut"), [$("#guide"), $("#cardGuide")]);
  } catch (e) {
    show("s-intro");
    const el = $("#camErr");
    el.textContent = "Couldn't open the camera. Allow camera access in your browser settings and make sure the page is opened over https (or on localhost). You can also use a photo instead.";
    el.hidden = false;
  }
}
function stopCamera() { window.FaceFocus?.stop(); if (stream) stream.getTracks().forEach(t => t.stop()); stream = null; }
$("#start").onclick = () => { track("camera_started"); startCamera(); };
$("#flip").onclick = () => { facing = facing === "environment" ? "user" : "environment"; startCamera(); };
// Blur everything but your face and the eyelid oval (preview only; the photo stays unblurred).
let blurOn = true;
$("#blurBtn").onclick = () => {
  blurOn = !blurOn;
  $("#blurBtn").textContent = "Blur: " + (blurOn ? "on" : "off");
  $("#blurBtn").setAttribute("aria-pressed", blurOn);
  if (blurOn && stream) window.FaceFocus?.start($("#video"), $("#focusOut"), [$("#guide"), $("#cardGuide")]);
  else window.FaceFocus?.stop();
};
$("#back1").onclick = () => { stopCamera(); show("s-intro"); };

$("#shoot").onclick = () => {
  const v = $("#video"), vw = v.videoWidth, vh = v.videoHeight;
  if (!vw) return;
  const work = $("#work"); work.width = vw; work.height = vh;
  const ctx = work.getContext("2d", {willReadFrequently: true});
  ctx.drawImage(v, 0, 0);
  // Map an on-screen box (video uses object-fit: cover) to video pixels.
  const box = $("#viewer").getBoundingClientRect();
  const scale = Math.max(box.width / vw, box.height / vh);
  const ox = (box.width - vw * scale) / 2, oy = (box.height - vh * scale) / 2;
  const grab = el => {
    const g = el.getBoundingClientRect();
    let x = (g.left - box.left - ox) / scale, y = (g.top - box.top - oy) / scale, w = g.width / scale, h = g.height / scale;
    if (facing === "user") x = vw - x - w; // the preview is mirrored
    x = Math.max(0, x); y = Math.max(0, y); w = Math.min(w, vw - x); h = Math.min(h, vh - y);
    return ctx.getImageData(Math.round(x), Math.round(y), Math.max(1, Math.round(w)), Math.max(1, Math.round(h)));
  };
  const full = ctx.getImageData(0, 0, vw, vh);
  shot = {crop: grab($("#guide")), gains: grayworldGains(full), card: readWhiteCard(grab($("#cardGuide")))};
  stopCamera();
  review();
};

$("#uploadBtn").onclick = () => { track("photo_uploaded"); $("#file").click(); };
$("#file").onchange = async () => {
  const f = $("#file").files[0]; if (!f) return;
  const img = await createImageBitmap(f);
  const work = $("#work"); work.width = img.width; work.height = img.height;
  const ctx = work.getContext("2d", {willReadFrequently: true});
  ctx.drawImage(img, 0, 0);
  // An uploaded photo should be a close-up of the inner eyelid. A cut-out with a transparent
  // background (like the dataset images) uses its own outline; otherwise the app finds the eyelid.
  shot = {crop: ctx.getImageData(0, 0, img.width, img.height), gains: null};
  $("#file").value = "";
  review();
};

// ------------------------------------------------------------ quality checks
function grayworldGains(im) {
  const d = im.data; let r = 0, g = 0, b = 0, n = 0;
  for (let i = 0; i < d.length; i += 16) { r += d[i]; g += d[i + 1]; b += d[i + 2]; n++; }
  r /= n; g /= n; b /= n; const m = (r + g + b) / 3;
  return [m / (r + 1e-6), m / (g + 1e-6), m / (b + 1e-6)];
}

// White paper in the small box: measures the color of the light. Recorded and shown, but not
// used to change the result yet, because the training photos had no white card.
function readWhiteCard(im) {
  const d = im.data; let r = 0, g = 0, b = 0, n = 0;
  const vals = [];
  for (let i = 0; i < d.length; i += 4) { r += d[i]; g += d[i + 1]; b += d[i + 2]; n++; vals.push((d[i] + d[i + 1] + d[i + 2]) / 3); }
  r /= n; g /= n; b /= n;
  const mean = (r + g + b) / 3, mx = Math.max(r, g, b), mn = Math.min(r, g, b);
  const sd = Math.sqrt(vals.reduce((s, v) => s + (v - mean) ** 2, 0) / n);
  // Bright, even, and tinted only the way light tints paper: green sits between red and blue
  // (yellow light: r > g > b, blue light: b > g > r). A pink eyelid has green lowest, so it's rejected.
  const greenBetween = g >= Math.min(r, b) - 8 && g <= Math.max(r, b) + 8;
  const found = mean > 110 && (mx - mn) / mx < 0.5 && greenBetween && sd < 30;
  return {found, rgb: [r, g, b].map(v => Math.round(v)), warmth: b > 0 ? r / b : 9};
}

function cardChecks(card) {
  if (!card) return [];
  if (!card.found) return [{ok: true, note: true, text: "No white paper found in the small box (optional)."}];
  const w = card.warmth;
  // Advice only (doesn't block): skin in the box can look like paper under yellow light.
  if (w > 1.35) return [{ok: true, warn: true, text: "If that's white paper in the small box, the light is very yellow or orange. Daylight near a window works better."}];
  if (w < 0.8) return [{ok: true, warn: true, text: "If that's white paper in the small box, the light is very blue. Move out of shade or away from screens."}];
  return [{ok: true, text: "White paper found: light color looks normal"}];
}

function quality(im, eyelidPx, eyelidFrac) {
  const {data: d, width: w, height: h} = im;
  let sum = 0, glare = 0, R = 0, G = 0, n = 0;
  const gray = new Float32Array(w * h);
  for (let i = 0, p = 0; i < d.length; i += 4, p++) {
    const v = (0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2]) / 255;
    gray[p] = v; sum += v; R += d[i]; G += d[i + 1]; n++;
    if (d[i] > 245 && d[i + 1] > 245 && d[i + 2] > 245) glare++;
  }
  // Sharpness: variance of the Laplacian.
  let lsum = 0, lsq = 0, ln = 0;
  for (let y = 1; y < h - 1; y += 2) for (let x = 1; x < w - 1; x += 2) {
    const p = y * w + x;
    const l = 4 * gray[p] - gray[p - 1] - gray[p + 1] - gray[p - w] - gray[p + w];
    lsum += l; lsq += l * l; ln++;
  }
  const sharp = ln ? (lsq / ln - (lsum / ln) ** 2) * 1e4 : 0;
  const bright = sum / n, glareFrac = glare / n, redness = R / Math.max(1, G);
  return [
    {ok: Math.min(w, h) >= 40, text: Math.min(w, h) >= 40 ? "Big enough" : "Too small. Move the camera closer."},
    {ok: bright > 0.22 && bright < 0.88, text: bright <= 0.22 ? "Too dark. Find brighter light." : bright >= 0.88 ? "Too bright or washed out." : "Lighting looks OK"},
    {ok: glareFrac < 0.04, text: glareFrac < 0.04 ? "No strong glare" : "Glare or flash reflection. Tilt away from the light."},
    {ok: sharp > 2, text: sharp > 2 ? "Sharp enough" : "Blurry. Hold still and tap to focus."},
    {ok: redness > 1.15, text: redness > 1.15 ? "Looks like an inner eyelid" : "This doesn't look like the pink inner eyelid. Pull the lid down a bit more."},
    {ok: eyelidPx >= 150 && eyelidFrac >= 0.02, text: eyelidPx >= 150 && eyelidFrac >= 0.02 ? "Found the pink strip of the inner eyelid" :
      "Couldn't find the pink strip of the inner eyelid. Pull the lid down further and fill the outline."},
  ];
}

function review() {
  // Find the eyelid strip (see eyelid.js), then show it with everything else dimmed.
  shot.img = shrinkRGBA(shot.crop.data, shot.crop.width, shot.crop.height);
  const {mask, source} = eyelidMask(shot.img);
  shot.mask = mask; shot.source = source;
  const {w, h, rgb} = shot.img, out = new ImageData(w, h);
  let px = 0;
  for (let p = 0; p < w * h; p++) {
    const k = mask[p] ? 1 : 0.25; px += mask[p];
    out.data[p * 4] = rgb[p * 3] * 255 * k; out.data[p * 4 + 1] = rgb[p * 3 + 1] * 255 * k;
    out.data[p * 4 + 2] = rgb[p * 3 + 2] * 255 * k; out.data[p * 4 + 3] = 255;
  }
  const pv = $("#preview"); pv.width = w; pv.height = h;
  pv.getContext("2d").putImageData(out, 0, 0);
  const qs = quality(shot.crop, px, px / (w * h)).concat(cardChecks(shot.card)), ok = qs.every(q => q.ok);
  $("#checks").innerHTML = `<li class="note">The bright part of the picture is what the app will check.</li>` +
    qs.map(q => `<li class="${q.note ? "note" : q.warn ? "warn" : q.ok ? "" : "bad"}">${q.text}</li>`).join("");
  $("#analyze").disabled = !ok || !ready;
  $("#anyway").hidden = ok || !ready || px < 50;
  if (!ready) $("#checks").innerHTML += `<li class="bad">No model loaded, so the check can't run yet.</li>`;
  show("s-review");
}
$("#retake").onclick = () => (shot && shot.gains ? startCamera() : show("s-intro"));

// ------------------------------------------------------------ inference
function toTensor() {
  // Same input as training: eyelid pixels only, everything else black, cropped to the strip.
  const {w, h, rgb} = shot.img, mask = shot.mask;
  let x0 = w, y0 = h, x1 = -1, y1 = -1;
  for (let p = 0; p < w * h; p++) if (mask[p]) { const x = p % w, y = (p / w) | 0; x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
  if (x1 < 0) { x0 = 0; y0 = 0; x1 = w - 1; y1 = h - 1; }
  const im = new ImageData(x1 - x0 + 1, y1 - y0 + 1);
  for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
    const p = y * w + x, o = ((y - y0) * im.width + (x - x0)) * 4, k = mask[p] ? 255 : 0;
    im.data[o] = rgb[p * 3] * k; im.data[o + 1] = rgb[p * 3 + 1] * k; im.data[o + 2] = rgb[p * 3 + 2] * k; im.data[o + 3] = 255;
  }
  const S = meta.image_size;
  const src = document.createElement("canvas"); src.width = im.width; src.height = im.height;
  src.getContext("2d").putImageData(im, 0, 0);
  const c = document.createElement("canvas"); c.width = S; c.height = S;
  const ctx = c.getContext("2d", {willReadFrequently: true});
  ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high";
  ctx.drawImage(src, 0, 0, S, S);
  const d = ctx.getImageData(0, 0, S, S).data;
  const gains = meta.color_norm === "grayworld_full" && shot.gains ? shot.gains : [1, 1, 1];
  const x = new Float32Array(3 * S * S);
  for (let p = 0; p < S * S; p++) for (let ch = 0; ch < 3; ch++) {
    const v = Math.min(1, (d[p * 4 + ch] / 255) * gains[ch]);
    x[ch * S * S + p] = (v - meta.mean[ch]) / meta.std[ch];
  }
  return new ort.Tensor("float32", x, [1, 3, S, S]);
}

async function analyze() {
  let prob, hb;
  if (meta.model_type === "color_baseline") {
    ({prob, hb} = baselinePredict(meta, colorFeatures(shot.img, shot.mask)));
  } else {
    const out = await session.run({image: toTensor()});
    prob = out.prob.data[0]; hb = out.hb.data[0];
  }
  const pos = prob >= meta.threshold, cut = cutoff();
  track(pos ? "result_possible_anemia" : "result_no_sign");
  const mae = meta.hb_mae, hbReliable = mae <= 1.5;
  const pct = Math.round(prob * 100), thr = Math.round(meta.threshold * 100);
  $("#result").innerHTML = `
    <div class="verdict ${pos ? "pos" : "neg"}">
      <div class="ico" aria-hidden="true">${pos ? "!" : "?"}</div>
      <h1>${pos ? "Possible anemia" : "No sign of anemia in this photo"}</h1>
      <p>${pos ? "Your inner eyelid looks paler than usual." : "This does <b>not</b> rule out anemia. This check misses some cases."}</p>
      <p class="todo">${pos ? "Please get a blood test (a hemoglobin test or complete blood count) at a clinic or doctor's office." :
        "If you often feel tired, weak, dizzy or short of breath, or look pale, get a blood test anyway."}</p>
    </div>
    <div class="card">
      <h2>Details</h2>
      <p class="small muted" style="margin:0">Anemia score</p>
      <div class="meter" role="img" aria-label="Score ${pct} out of 100"><i style="width:0" data-w="${pct}"></i><u style="left:${thr}%" title="Flag line"></u></div>
      <p class="small muted">${pct} out of 100. The black line (${thr}) is where results get flagged.</p>
      <div class="stat"><span>Rough hemoglobin</span><b>${hb.toFixed(1)} g/dL</b></div>
      <p class="small muted">Usually off by about ±${mae.toFixed(1)} g/dL.${hbReliable ? "" : " That's too uncertain to rely on, so go by the result above."} For you, anemia means hemoglobin below <b>${cut}</b> g/dL.</p>
      ${parseFloat($("#age").value) < 18 ? `<p class="small"><b>Under 18:</b> this model was trained only on adults, so for you it's even less reliable. Ask a doctor or school nurse about a blood test if you're worried.</p>` : ""}
      ${shot.card && shot.card.found ? `<p class="small muted">White paper reading (for future studies): RGB ${shot.card.rgb.join(", ")}.</p>` : ""}
      <p class="small muted">Eyelid checks are more likely to catch moderate or severe anemia than mild anemia, and lighting can change how the eyelid looks.</p>
      <p class="small muted">Trained on ${meta.n_train} photos${meta.dataset === "eyes-defy-anemia" ? " of adults in Italy and India" : ""} (${meta.dataset}). It hasn't been tested on your phone or lighting. In testing it caught ${meta.cv_sensitivity != null ? Math.round(meta.cv_sensitivity * 100) + "%" : "an unknown share"} of anemia cases.</p>
    </div>`;
  requestAnimationFrame(() => requestAnimationFrame(() => { const m = $("#result .meter i"); if (m) m.style.width = m.dataset.w + "%"; }));
  show("s-result");
}
$("#analyze").onclick = analyze;
$("#anyway").onclick = analyze;
$("#again").onclick = () => { shot = null; show("s-intro"); };

track("page_opened");
loadModel();
