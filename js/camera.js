// The rear camera (or a sample clip): opens it, hands out frames in the sizes the rest needs.

export class Camera {
  constructor(video) {
    this.video = video;
    this.small = document.createElement('canvas');
    this.pen = this.small.getContext('2d', { willReadFrequently: true, alpha: false });
    this.net = document.createElement('canvas');
    this.netPen = this.net.getContext('2d', { willReadFrequently: true, alpha: false });
    this.fresh = false;
    this.count = 0;
    this.millimetres = 26;
  }

  async open() {
    if (!navigator.mediaDevices?.getUserMedia) throw Object.assign(new Error('No camera access here'), { name: 'NoCamera' });
    // 4:3 uses the whole sensor. The wider view gives the tracker more to hold on to than the screen shows.
    const video = { facingMode: { ideal: 'environment' }, width: { ideal: 1280 }, height: { ideal: 960 }, frameRate: { ideal: 30, max: 60 } };
    let stream = await navigator.mediaDevices.getUserMedia({ audio: false, video });
    // Phones with several rear lenses offer a combined camera that jumps between them up close.
    // The plain one never jumps. Phones run one camera at a time, so let go of the first before asking.
    try {
      const now = stream.getVideoTracks()[0].label;
      const list = await navigator.mediaDevices.enumerateDevices();
      // Of the phones with a telephoto lens, the ones with these screens have a slightly wider main lens.
      if (list.some((d) => /t[ée]l[ée]/i.test(d.label)) && [393, 402, 430, 440].includes(Math.min(screen.width, screen.height))) this.millimetres = 24;
      const plain = list.find((d) => d.kind === 'videoinput' && /^(back camera|r[üu]ckkamera|c[áa]mara trasera|cam[ée]ra arri[èe]re|fotocamera posteriore)$/i.test(d.label));
      if (plain && now !== plain.label && /dual|triple|ultra|tele/i.test(now)) {
        stream.getTracks().forEach((t) => t.stop());
        const { facingMode, ...rest } = video;
        stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: { ...rest, deviceId: { exact: plain.deviceId } } })
          .catch(() => navigator.mediaDevices.getUserMedia({ audio: false, video }));
      }
    } catch (e) { if (!stream.active) throw e; }
    this.stream = stream;
    this.label = stream.getVideoTracks()[0].label || 'camera';
    this.video.srcObject = stream;
    await this.#begin();
  }

  async openClip(url) {
    this.label = 'sample';
    this.video.srcObject = null;
    this.video.src = url;
    this.video.loop = true;
    await this.#begin();
  }

  async #begin() {
    const { video } = this;
    video.muted = true;
    video.playsInline = true;
    if (!video.videoWidth) await new Promise((ok, no) => {
      video.addEventListener('loadedmetadata', ok, { once: true });
      video.addEventListener('error', () => no(new Error('The video would not start')), { once: true });
    });
    await video.play();
    if ('requestVideoFrameCallback' in video) {
      const next = (now, info) => {
        this.fresh = true;
        this.time = info.mediaTime;
        this.captured = info.captureTime;
        this.handle = video.requestVideoFrameCallback(next);
      };
      this.handle = video.requestVideoFrameCallback(next);
    }
  }

  /** True once per new picture. */
  take() {
    const { video } = this;
    if (video.readyState < 2) return false;
    if (this.handle === undefined) {
      this.fresh = video.currentTime !== this.time;
      this.time = video.currentTime;
    }
    if (!this.fresh) return false;
    this.fresh = false;
    this.count++;
    return true;
  }

  /** The centred 4:3 part of the picture, and its size for tracking (long side 480). */
  layout() {
    const w = this.video.videoWidth;
    const h = this.video.videoHeight;
    const tall = h >= w;
    const ratio = tall ? 3 / 4 : 4 / 3;
    const cw = Math.min(w, h * ratio);
    const ch = cw / ratio;
    return { w, h, tall, crop: { x: (w - cw) / 2, y: (h - ch) / 2, w: cw, h: ch }, track: tall ? { w: 360, h: 480 } : { w: 480, h: 360 }, grid: tall ? { w: 18, h: 24 } : { w: 24, h: 18 } };
  }

  /** Brightness image for the tracker. Also keeps a colour copy so depth sees the very same frame. */
  gray(layout) {
    const { crop, track } = layout;
    if (this.small.width !== track.w || this.small.height !== track.h) { this.small.width = track.w; this.small.height = track.h; }
    this.pen.drawImage(this.video, crop.x, crop.y, crop.w, crop.h, 0, 0, track.w, track.h);
    const { data } = this.pen.getImageData(0, 0, track.w, track.h);
    const out = new Uint8Array(track.w * track.h);
    let sum = 0;
    for (let i = 0, p = 0; i < out.length; i++, p += 4) {
      const v = (data[p] * 77 + data[p + 1] * 150 + data[p + 2] * 29) >> 8;
      out[i] = v;
      sum += v;
    }
    this.brightness = sum / out.length / 255;
    return out;
  }

  /** The same frame, sized for the depth network. */
  forDepth(layout) {
    const w = layout.grid.w * 14;
    const h = layout.grid.h * 14;
    if (this.net.width !== w || this.net.height !== h) { this.net.width = w; this.net.height = h; }
    this.netPen.imageSmoothingQuality = 'high';
    this.netPen.drawImage(this.small, 0, 0, w, h);
    return this.netPen.getImageData(0, 0, w, h).data;
  }

  close() {
    if (this.handle !== undefined) this.video.cancelVideoFrameCallback?.(this.handle);
    this.stream?.getTracks().forEach((t) => t.stop());
    this.video.pause();
  }
}

/** Shrink an RGBA picture to RGB at the depth map's size, for colouring the mesh. */
export function toColours(rgba, w, h, dw, dh) {
  const out = new Uint8Array(dw * dh * 3);
  for (let y = 0; y < dh; y++) {
    const v = Math.min(h - 1, Math.round(((y + 0.5) * h) / dh - 0.5));
    for (let x = 0; x < dw; x++) {
      const u = Math.min(w - 1, Math.round(((x + 0.5) * w) / dw - 0.5));
      const p = (v * w + u) * 4;
      const o = (y * dw + x) * 3;
      out[o] = rgba[p]; out[o + 1] = rgba[p + 1]; out[o + 2] = rgba[p + 2];
    }
  }
  return out;
}

/**
 * Focal length in pixels of the picture the tracker sees. Browsers don't report it. A phone's main lens
 * is close to a 26 mm lens on a 35 mm camera, and whatever shape the video has, its long side spans the
 * whole sensor. The tracker measures the rest while you move.
 */
export function guessFocal({ w, h, crop, track }, millimetres = 26) {
  return (millimetres / 43.27) * 1.25 * Math.max(w, h) * (track.w / crop.w);
}
