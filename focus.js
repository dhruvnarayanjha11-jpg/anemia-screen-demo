// Face focus: blurs everything in the camera preview except your face and the eyelid oval.
// Display only. The photo the model checks is still read from the raw, unblurred video.
// Uses MediaPipe's face detector, loaded from a CDN the first time it's needed. If it can't
// load, the preview just stays unblurred.
(() => {
  const MP = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";
  const FACE_MODEL = "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite";
  const BLUR = 12;      // at preview size
  const MAX_W = 720;    // preview resolution cap

  let detector = null, loading = null, raf = 0, video = null, out = null, guides = [];
  let face = null, missed = 0, lastTs = -1, gen = 0;
  const sharp = document.createElement("canvas"), sctx = sharp.getContext("2d");
  const mask = document.createElement("canvas"), mctx = mask.getContext("2d");
  const small = document.createElement("canvas"), smctx = small.getContext("2d");
  const canFilter = (() => { const c = document.createElement("canvas").getContext("2d"); c.filter = "blur(2px)"; return c.filter === "blur(2px)"; })();

  function load() {
    if (!loading) loading = (async () => {
      const { FilesetResolver, FaceDetector } = await import(MP + "/vision_bundle.mjs");
      const fs = await FilesetResolver.forVisionTasks(MP + "/wasm");
      detector = await FaceDetector.createFromOptions(fs, {
        baseOptions: { modelAssetPath: FACE_MODEL, delegate: "GPU" }, runningMode: "VIDEO", minDetectionConfidence: 0.5,
      });
    })().catch(e => { console.warn("Face focus unavailable:", e); loading = null; throw e; });
    return loading;
  }

  // On-screen element box -> video pixels (the preview uses object-fit: cover and may be mirrored).
  function toVideo(el, W, H) {
    const box = video.getBoundingClientRect(), g = el.getBoundingClientRect();
    const scale = Math.max(box.width / W, box.height / H);
    const ox = (box.width - W * scale) / 2, oy = (box.height - H * scale) / 2;
    let x = (g.left - box.left - ox) / scale;
    const y = (g.top - box.top - oy) / scale, w = g.width / scale, h = g.height / scale;
    if (video.style.transform.includes("-1")) x = W - x - w;
    return { x, y, w, h };
  }

  function softEllipse(cx, cy, rx, ry) {
    mctx.save(); mctx.translate(cx, cy); mctx.scale(1, ry / rx);
    const g = mctx.createRadialGradient(0, 0, rx * 0.75, 0, 0, rx);
    g.addColorStop(0, "#000"); g.addColorStop(1, "rgba(0,0,0,0)");
    mctx.fillStyle = g; mctx.beginPath(); mctx.arc(0, 0, rx, 0, Math.PI * 2); mctx.fill();
    mctx.restore();
  }

  // Lower-eyelid crescent inside its box, in 0..1 box units (same shape as the SVG guide).
  function softEyelid(x, y, w, h) {
    const P = (u, v) => [x + u * w, y + v * h];
    mctx.save();
    if (canFilter) mctx.filter = `blur(${Math.max(2, h * 0.08)}px)`;
    mctx.beginPath();
    mctx.moveTo(...P(0, 0.05));
    mctx.quadraticCurveTo(...P(0.5, 0.45), ...P(1, 0.05));
    mctx.quadraticCurveTo(...P(0.5, 1.95), ...P(0, 0.05));
    mctx.closePath();
    mctx.fillStyle = mctx.strokeStyle = "#000"; mctx.lineWidth = h * 0.15; mctx.lineJoin = "round";
    mctx.fill(); mctx.stroke(); // the stroke adds a little margin around the shape
    mctx.restore();
  }

  function frame() {
    raf = requestAnimationFrame(frame);
    const VW = video.videoWidth, VH = video.videoHeight;
    if (!VW || !VH || !detector) return;
    try { draw(VW, VH); }
    catch (e) { console.warn("Face focus stopped:", e); window.FaceFocus.stop(); } // fall back to the plain preview
  }

  function draw(VW, VH) {
    // The preview only needs screen resolution; full camera frames are too slow to blur every frame.
    const k = Math.min(1, MAX_W / VW), W = Math.round(VW * k), H = Math.round(VH * k);
    if (out.width !== W || out.height !== H) { out.width = sharp.width = mask.width = W; out.height = sharp.height = mask.height = H; }
    let ts = performance.now(); if (ts <= lastTs) ts = lastTs + 1; lastTs = ts;

    // Track the largest face, smoothed so the sharp area doesn't jitter.
    const d = detector.detectForVideo(video, ts).detections;
    if (d.length) {
      const b = d.reduce((a, c) => c.boundingBox.width * c.boundingBox.height > a.boundingBox.width * a.boundingBox.height ? c : a).boundingBox;
      const n = { x: b.originX * k, y: b.originY * k, w: b.width * k, h: b.height * k }, s = 0.35;
      face = face ? { x: face.x + (n.x - face.x) * s, y: face.y + (n.y - face.y) * s, w: face.w + (n.w - face.w) * s, h: face.h + (n.h - face.h) * s } : n;
      missed = 0;
    } else if (++missed > 15) face = null;

    // Mask: face (with hair) plus the guide boxes stay sharp.
    mctx.clearRect(0, 0, W, H);
    if (face) softEllipse(face.x + face.w / 2, face.y + face.h * 0.42, face.w * 1.05, face.h * 1.3);
    for (const el of guides) {
      if (!el || el.offsetParent === null) continue;
      const r = toVideo(el, VW, VH);
      if (el.dataset.shape === "eyelid") softEyelid(r.x * k, r.y * k, r.w * k, r.h * k);
      else softEllipse((r.x + r.w / 2) * k, (r.y + r.h / 2) * k, r.w * k * 0.75, r.h * k * 0.75);
    }

    sctx.globalCompositeOperation = "source-over";
    sctx.clearRect(0, 0, W, H); sctx.drawImage(video, 0, 0, W, H);
    sctx.globalCompositeOperation = "destination-in"; sctx.drawImage(mask, 0, 0);

    const ctx = out.getContext("2d"), px = BLUR * k * 1.5;
    if (canFilter) {
      ctx.filter = `blur(${px}px)`; ctx.drawImage(video, -px, -px, W + 2 * px, H + 2 * px); ctx.filter = "none";
    } else { // Safari: downscale then upscale
      small.width = Math.max(1, W / 8 | 0); small.height = Math.max(1, H / 8 | 0);
      smctx.drawImage(video, 0, 0, small.width, small.height); ctx.drawImage(small, 0, 0, W, H);
    }
    ctx.drawImage(sharp, 0, 0);
    out.hidden = false;
  }

  window.FaceFocus = {
    async start(v, canvas, guideEls) {
      this.stop(); const my = gen; video = v; out = canvas; guides = guideEls || [];
      out.style.transform = v.style.transform;
      try { await load(); } catch { return false; }
      if (my !== gen) return false; // stopped or restarted while loading
      raf = requestAnimationFrame(frame);
      return true;
    },
    stop() { gen++; cancelAnimationFrame(raf); raf = 0; face = null; missed = 0; if (out) out.hidden = true; },
  };
})();
