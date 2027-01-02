/* BAM song engine worker. Separation maths from demucs-web 1.0.2 (MIT, (c) 2024 timcsy); note decoding follows Spotify Basic Pitch (Apache-2.0). */
/**
 * Constants for Demucs model
 */
const CONSTANTS = {
  SAMPLE_RATE: 44100,
  FFT_SIZE: 4096,
  HOP_SIZE: 1024,
  TRAINING_SAMPLES: 343980,
  MODEL_SPEC_BINS: 2048,
  MODEL_SPEC_FRAMES: 336,
  SEGMENT_OVERLAP: 0.25,
  TRACKS: ['drums', 'bass', 'other', 'vocals'],

  // Default model URL (Hugging Face Hub)
  DEFAULT_MODEL_URL: 'https://huggingface.co/timcsy/demucs-web-onnx/resolve/main/htdemucs_embedded.onnx'
};
/**
 * Fast FFT/iFFT implementation using Cooley-Tukey radix-2 algorithm
 */

const fftTwiddles = new Map();
const ifftTwiddles = new Map();
const hannWindows = new Map();

function getFFTTwiddles(n) {
  if (fftTwiddles.has(n)) return fftTwiddles.get(n);
  const real = new Float32Array(n / 2);
  const imag = new Float32Array(n / 2);
  for (let k = 0; k < n / 2; k++) {
    const angle = -2 * Math.PI * k / n;
    real[k] = Math.cos(angle);
    imag[k] = Math.sin(angle);
  }
  const twiddles = { real, imag };
  fftTwiddles.set(n, twiddles);
  return twiddles;
}

function getIFFTTwiddles(n) {
  if (ifftTwiddles.has(n)) return ifftTwiddles.get(n);
  const real = new Float32Array(n / 2);
  const imag = new Float32Array(n / 2);
  for (let k = 0; k < n / 2; k++) {
    const angle = 2 * Math.PI * k / n;
    real[k] = Math.cos(angle);
    imag[k] = Math.sin(angle);
  }
  const twiddles = { real, imag };
  ifftTwiddles.set(n, twiddles);
  return twiddles;
}

function getHannWindow(size) {
  if (hannWindows.has(size)) return hannWindows.get(size);
  const window = new Float32Array(size);
  for (let i = 0; i < size; i++) {
    window[i] = 0.5 * (1 - Math.cos(2 * Math.PI * i / size));
  }
  hannWindows.set(size, window);
  return window;
}

function bitReverse(n, bits) {
  let result = 0;
  for (let i = 0; i < bits; i++) {
    result = (result << 1) | (n & 1);
    n >>= 1;
  }
  return result;
}

function fft(realOut, imagOut, realIn, n) {
  const bits = Math.log2(n) | 0;
  const twiddles = getFFTTwiddles(n);

  for (let i = 0; i < n; i++) {
    const j = bitReverse(i, bits);
    realOut[i] = realIn[j];
    imagOut[i] = 0;
  }

  for (let size = 2; size <= n; size *= 2) {
    const halfSize = size / 2;
    const step = n / size;
    for (let i = 0; i < n; i += size) {
      for (let j = 0; j < halfSize; j++) {
        const k = j * step;
        const tReal = twiddles.real[k];
        const tImag = twiddles.imag[k];
        const idx1 = i + j;
        const idx2 = i + j + halfSize;
        const eReal = realOut[idx1];
        const eImag = imagOut[idx1];
        const oReal = realOut[idx2] * tReal - imagOut[idx2] * tImag;
        const oImag = realOut[idx2] * tImag + imagOut[idx2] * tReal;
        realOut[idx1] = eReal + oReal;
        imagOut[idx1] = eImag + oImag;
        realOut[idx2] = eReal - oReal;
        imagOut[idx2] = eImag - oImag;
      }
    }
  }
}

function ifft(realOut, imagOut, realIn, imagIn, n) {
  const bits = Math.log2(n) | 0;
  const twiddles = getIFFTTwiddles(n);

  for (let i = 0; i < n; i++) {
    const j = bitReverse(i, bits);
    realOut[i] = realIn[j];
    imagOut[i] = imagIn[j];
  }

  for (let size = 2; size <= n; size *= 2) {
    const halfSize = size / 2;
    const step = n / size;
    for (let i = 0; i < n; i += size) {
      for (let j = 0; j < halfSize; j++) {
        const k = j * step;
        const tReal = twiddles.real[k];
        const tImag = twiddles.imag[k];
        const idx1 = i + j;
        const idx2 = i + j + halfSize;
        const eReal = realOut[idx1];
        const eImag = imagOut[idx1];
        const oReal = realOut[idx2] * tReal - imagOut[idx2] * tImag;
        const oImag = realOut[idx2] * tImag + imagOut[idx2] * tReal;
        realOut[idx1] = eReal + oReal;
        imagOut[idx1] = eImag + oImag;
        realOut[idx2] = eReal - oReal;
        imagOut[idx2] = eImag - oImag;
      }
    }
  }

  for (let i = 0; i < n; i++) {
    realOut[i] /= n;
    imagOut[i] /= n;
  }
}

function stft(signal, fftSize, hopSize) {
  const numFrames = Math.floor((signal.length - fftSize) / hopSize) + 1;
  const numBins = fftSize / 2 + 1;
  const window = getHannWindow(fftSize);
  const scale = 1.0 / Math.sqrt(fftSize);

  const specReal = new Float32Array(numFrames * numBins);
  const specImag = new Float32Array(numFrames * numBins);
  const frameReal = new Float32Array(fftSize);
  const frameImag = new Float32Array(fftSize);
  const windowedFrame = new Float32Array(fftSize);

  for (let frame = 0; frame < numFrames; frame++) {
    const start = frame * hopSize;
    for (let i = 0; i < fftSize; i++) {
      windowedFrame[i] = signal[start + i] * window[i];
    }
    fft(frameReal, frameImag, windowedFrame, fftSize);
    const outOffset = frame * numBins;
    for (let k = 0; k < numBins; k++) {
      specReal[outOffset + k] = frameReal[k] * scale;
      specImag[outOffset + k] = frameImag[k] * scale;
    }
  }

  return { real: specReal, imag: specImag, numFrames, numBins };
}

function istft(specReal, specImag, numFrames, numBins, fftSize, hopSize, length) {
  const outputLength = length || (numFrames - 1) * hopSize + fftSize;
  const output = new Float32Array(outputLength);
  const windowSum = new Float32Array(outputLength);
  const window = getHannWindow(fftSize);
  const scale = Math.sqrt(fftSize);

  const fullReal = new Float32Array(fftSize);
  const fullImag = new Float32Array(fftSize);
  const outReal = new Float32Array(fftSize);
  const outImag = new Float32Array(fftSize);

  for (let frame = 0; frame < numFrames; frame++) {
    fullReal.fill(0);
    fullImag.fill(0);

    for (let k = 0; k < numBins; k++) {
      fullReal[k] = specReal[frame * numBins + k];
      fullImag[k] = specImag[frame * numBins + k];
    }

    for (let k = 1; k < numBins - 1; k++) {
      fullReal[fftSize - k] = fullReal[k];
      fullImag[fftSize - k] = -fullImag[k];
    }

    ifft(outReal, outImag, fullReal, fullImag, fftSize);

    const start = frame * hopSize;
    for (let i = 0; i < fftSize && start + i < outputLength; i++) {
      output[start + i] += outReal[i] * window[i] * scale;
      windowSum[start + i] += window[i] * window[i];
    }
  }

  for (let i = 0; i < outputLength; i++) {
    if (windowSum[i] > 1e-8) {
      output[i] /= windowSum[i];
    }
  }

  return output;
}

function reflectPad(signal, padLeft, padRight) {
  const length = signal.length;
  const output = new Float32Array(padLeft + length + padRight);

  for (let i = 0; i < padLeft; i++) {
    const srcIdx = Math.min(padLeft - i, length - 1);
    output[i] = signal[srcIdx];
  }

  output.set(signal, padLeft);

  for (let i = 0; i < padRight; i++) {
    const srcIdx = Math.max(0, length - 2 - i);
    output[padLeft + length + i] = signal[srcIdx];
  }

  return output;
}
/**
 * Convert model frequency output to complex spectrogram per track
 */
function standaloneMask(freqOutput) {
  const numTracks = 4;
  const numChannels = 4;
  const numBins = MODEL_SPEC_BINS;
  const numFrames = MODEL_SPEC_FRAMES;
  const result = [];

  for (let t = 0; t < numTracks; t++) {
    const trackSpec = {
      leftReal: new Float32Array(numBins * numFrames),
      leftImag: new Float32Array(numBins * numFrames),
      rightReal: new Float32Array(numBins * numFrames),
      rightImag: new Float32Array(numBins * numFrames)
    };

    for (let f = 0; f < numFrames; f++) {
      for (let b = 0; b < numBins; b++) {
        const baseIdx = t * numChannels * numBins * numFrames;
        const outIdx = b * numFrames + f;
        trackSpec.leftReal[outIdx] = freqOutput[baseIdx + 0 * numBins * numFrames + b * numFrames + f];
        trackSpec.leftImag[outIdx] = freqOutput[baseIdx + 1 * numBins * numFrames + b * numFrames + f];
        trackSpec.rightReal[outIdx] = freqOutput[baseIdx + 2 * numBins * numFrames + b * numFrames + f];
        trackSpec.rightImag[outIdx] = freqOutput[baseIdx + 3 * numBins * numFrames + b * numFrames + f];
      }
    }
    result.push(trackSpec);
  }

  return result;
}

/**
 * Convert complex spectrogram back to time domain (iSTFT with proper offsets)
 */
function standaloneIspec(trackSpec, targetLength) {
  const numBins = MODEL_SPEC_BINS;
  const numFrames = MODEL_SPEC_FRAMES;
  const hopLength = HOP_SIZE;
  const paddedBins = numBins + 1;
  const paddedFrames = numFrames + 4;

  const padChannel = (real, imag) => {
    const paddedReal = new Float32Array(paddedFrames * paddedBins);
    const paddedImag = new Float32Array(paddedFrames * paddedBins);

    for (let f = 0; f < numFrames; f++) {
      for (let b = 0; b < numBins; b++) {
        const srcIdx = b * numFrames + f;
        const dstFrame = f + 2;
        const dstIdx = dstFrame * paddedBins + b;
        paddedReal[dstIdx] = real[srcIdx];
        paddedImag[dstIdx] = imag[srcIdx];
      }
    }
    return { real: paddedReal, imag: paddedImag };
  };

  const leftPadded = padChannel(trackSpec.leftReal, trackSpec.leftImag);
  const rightPadded = padChannel(trackSpec.rightReal, trackSpec.rightImag);

  const centerPad = FFT_SIZE / 2;
  const pad = Math.floor(hopLength / 2) * 3;
  const istftLength = (paddedFrames - 1) * hopLength + FFT_SIZE;

  const leftOut = istft(leftPadded.real, leftPadded.imag, paddedFrames, paddedBins, FFT_SIZE, hopLength, istftLength);
  const rightOut = istft(rightPadded.real, rightPadded.imag, paddedFrames, paddedBins, FFT_SIZE, hopLength, istftLength);

  const totalOffset = centerPad + pad;
  const left = leftOut.subarray(totalOffset, totalOffset + targetLength);
  const right = rightOut.subarray(totalOffset, totalOffset + targetLength);

  return { left: new Float32Array(left), right: new Float32Array(right) };
}

/**
 * Prepare model input from stereo audio
 */
function prepareModelInput(leftChannel, rightChannel) {
  const inputLength = TRAINING_SAMPLES;

  const paddedLeft = new Float32Array(inputLength);
  const paddedRight = new Float32Array(inputLength);
  const copyLen = Math.min(leftChannel.length, inputLength);
  paddedLeft.set(leftChannel.subarray(0, copyLen));
  paddedRight.set(rightChannel.subarray(0, copyLen));

  const le = Math.ceil(inputLength / HOP_SIZE);
  const pad = Math.floor(HOP_SIZE / 2) * 3;
  const padRight = pad + le * HOP_SIZE - inputLength;

  const stftInputLeft = reflectPad(paddedLeft, pad, padRight);
  const stftInputRight = reflectPad(paddedRight, pad, padRight);

  const centerPad = FFT_SIZE / 2;
  const centeredLeft = reflectPad(stftInputLeft, centerPad, centerPad);
  const centeredRight = reflectPad(stftInputRight, centerPad, centerPad);

  const stftLeft = stft(centeredLeft, FFT_SIZE, HOP_SIZE);
  const stftRight = stft(centeredRight, FFT_SIZE, HOP_SIZE);

  const numBins = MODEL_SPEC_BINS;
  const numFrames = MODEL_SPEC_FRAMES;
  const frameOffset = 2;

  const magSpec = new Float32Array(4 * numBins * numFrames);

  for (let f = 0; f < numFrames; f++) {
    const srcFrame = f + frameOffset;
    for (let b = 0; b < numBins; b++) {
      const srcIdx = srcFrame * stftLeft.numBins + b;
      magSpec[0 * numBins * numFrames + b * numFrames + f] = stftLeft.real[srcIdx];
      magSpec[1 * numBins * numFrames + b * numFrames + f] = stftLeft.imag[srcIdx];
      magSpec[2 * numBins * numFrames + b * numFrames + f] = stftRight.real[srcIdx];
      magSpec[3 * numBins * numFrames + b * numFrames + f] = stftRight.imag[srcIdx];
    }
  }

  const waveform = new Float32Array(2 * inputLength);
  waveform.set(paddedLeft, 0);
  waveform.set(paddedRight, inputLength);

  return { waveform, magSpec, numBins, numFrames, originalLength: leftChannel.length };
}


const { SAMPLE_RATE, FFT_SIZE, HOP_SIZE, TRAINING_SAMPLES, MODEL_SPEC_BINS, MODEL_SPEC_FRAMES, SEGMENT_OVERLAP, TRACKS } = CONSTANTS;
let ort, sep, notes, gpu = false;

async function setup(m) {
  const u = URL.createObjectURL(new Blob([m.ort], { type: 'text/javascript' }));
  ort = await import(u); ort = ort.default && ort.default.InferenceSession ? ort.default : ort;
  ort.env.wasm.wasmBinary = m.wasm; ort.env.wasm.numThreads = 1; ort.env.wasm.proxy = false; ort.env.logLevel = 'error';
  (0, eval)(m.mp3 + ';self.lamejs=lamejs');
  notes = await ort.InferenceSession.create(m.notes, { executionProviders: ['wasm'] });
  const o = { graphOptimizationLevel: 'basic' };
  let why = '';
  if (self.navigator.gpu && !m.cpu) {
    try { if (await navigator.gpu.requestAdapter()) { sep = await ort.InferenceSession.create(m.model, { ...o, executionProviders: ['webgpu'] }); gpu = true; } else why = 'no adapter'; }
    catch (e) { why = String(e.message || e); }
  } else why = 'no webgpu';
  if (!sep) sep = await ort.InferenceSession.create(m.model, { ...o, executionProviders: ['wasm'] });
  return { gpu, why };
}

/* split a stereo song into drums / bass / other / vocals, one 7.8 s window at a time */
async function separate(L, R, onP) {
  const n = L.length, T = TRAINING_SAMPLES, stride = Math.floor(T * (1 - SEGMENT_OVERLAP)), total = Math.max(1, Math.ceil((n - T) / stride) + 1);
  const out = TRACKS.map(() => [new Float32Array(n), new Float32Array(n)]), W = new Float32Array(n);
  const win = new Float32Array(T); for (let i = 0; i < T; i++) win[i] = Math.max(1e-3, Math.min(1, i / (T - stride), (T - i) / (T - stride)));
  for (let k = 0; k < total; k++) {
    const s = k * stride, len = Math.min(T, n - s);
    const inp = prepareModelInput(L.subarray(s, s + len), R.subarray(s, s + len));
    const feeds = { [sep.inputNames[0]]: new ort.Tensor('float32', inp.waveform, [1, 2, T]) };
    if (sep.inputNames.length > 1) feeds[sep.inputNames[1]] = new ort.Tensor('float32', inp.magSpec, [1, 4, MODEL_SPEC_BINS, MODEL_SPEC_FRAMES]);
    const res = await sep.run(feeds);
    let time = null, freq = null;
    for (const nm of sep.outputNames) { const t = res[nm]; if (t.dims.length === 4 && t.dims[2] === 2) time = t.data; else if (t.dims.length === 5 && t.dims[2] === 4) freq = t.data; }
    if (!time) throw new Error('The splitter gave an answer BAM does not understand');
    const spec = freq ? standaloneMask(freq) : null;
    for (let t = 0; t < 4; t++) {
      const f = spec ? standaloneIspec(spec[t], T) : null; if (spec) spec[t] = null;
      for (let c = 0; c < 2; c++) { const o = out[t][c], b = (t * 2 + c) * T, x = f ? (c ? f.right : f.left) : null; for (let i = 0; i < len; i++) o[s + i] += (time[b + i] + (x ? x[i] : 0)) * win[i]; }
    }
    for (let i = 0; i < len; i++) W[s + i] += win[i];
    for (const nm of sep.outputNames) res[nm].dispose && res[nm].dispose();
    onP((k + 1) / total);
  }
  for (const tr of out) for (const ch of tr) for (let i = 0; i < n; i++) ch[i] /= W[i] || 1;
  return out;
}

/* MP3 players add 1105 silent samples at the front (encoder + decoder delay): drop as many first, so split parts stay in time */
function mp3(ch, kbps) {
  const enc = new lamejs.Mp3Encoder(2, 44100, kbps), B = 1152, SKIP = 1105, n = ch[0].length, out = [];
  const l = new Int16Array(B), r = new Int16Array(B), q = v => v >= 1 ? 32767 : v <= -1 ? -32768 : v * 32767;
  for (let p = SKIP; p < n + B; p += B) { for (let i = 0; i < B; i++) { const j = p + i; l[i] = j < n ? q(ch[0][j]) : 0; r[i] = j < n ? q(ch[1][j]) : 0; } const d = enc.encodeBuffer(l, r); if (d.length) out.push(new Uint8Array(d)); }
  const d = enc.flush(); if (d.length) out.push(new Uint8Array(d));
  let len = 0; for (const a of out) len += a.length; const u = new Uint8Array(len); let o = 0; for (const a of out) { u.set(a, o); o += a.length; } return u;
}

/* which of the 88 piano notes sound, every 11.6 ms: {n: frames, note, onset} as 0..255 */
const HALF = (() => { const N = 31, h = new Float32Array(N), c = 15; let s = 0; for (let i = 0; i < N; i++) { const x = i - c; h[i] = (x ? Math.sin(Math.PI * x * 0.47) / (Math.PI * x) : 0.47) * (0.54 + 0.46 * Math.cos(Math.PI * x / c)); s += h[i]; } return h.map(v => v / s); })();
async function hear(ch, onP) {
  const L = ch[0], R = ch[1], n = L.length >> 1, x = new Float32Array(n); let pk = 0;
  for (let i = 0; i < n; i++) { let v = 0; for (let k = 0; k < 31; k++) { const j = 2 * i + k - 15; if (j >= 0 && j < L.length) v += HALF[k] * (L[j] + R[j]); } x[i] = v / 2; pk = Math.max(pk, Math.abs(x[i])); }
  const F = Math.ceil(n / 256), note = new Uint8Array(F * 88), onset = new Uint8Array(F * 88);
  if (pk < 0.003) return { n: F, note, onset };            // silent part
  const N = 43844, hop = 141, total = Math.ceil(F / hop), names = notes.outputNames;
  for (let w = 0; w < total; w++) {
    const b = new Float32Array(N), s = w * hop * 256 - 3840; for (let i = 0; i < N; i++) { const j = s + i; if (j >= 0 && j < n) b[i] = x[j]; }
    const r = await notes.run({ [notes.inputNames[0]]: new ort.Tensor('float32', b, [1, N, 1]) });
    const nt = r[names.find(a => a.endsWith(':1'))].data, on = r[names.find(a => a.endsWith(':2'))].data;
    for (let f = 0; f < hop; f++) { const g = w * hop + f; if (g >= F) break; for (let p = 0; p < 88; p++) { note[g * 88 + p] = Math.min(255, nt[(f + 15) * 88 + p] * 255); onset[g * 88 + p] = Math.min(255, on[(f + 15) * 88 + p] * 255); } }
    if (w % 8 === 0) onP(w / total);
  }
  return { n: F, note, onset };
}

self.onmessage = e => {
  const port = e.ports[0]; let chain = Promise.resolve();
  port.onmessage = ev => { const m = ev.data; chain = chain.then(async () => {
    const say = (stage, p) => port.postMessage({ stage, p });
    try {
      if (m.setup) port.postMessage({ id: m.id, ok: await setup(m.setup) });
      else if (m.split) {
        const t0 = performance.now(), out = await separate(m.split[0], m.split[1], p => say('split', p)), t1 = performance.now(), res = {};
        for (let t = 0; t < 4; t++) { const nm = TRACKS[t]; say('write', t / 4);
          let e2 = 0; for (let i = 0; i < out[t][0].length; i += 7) e2 += out[t][0][i] ** 2; const rms = Math.sqrt(e2 / (out[t][0].length / 7));
          res[nm] = { rms, mp3: mp3(out[t], 160), heard: nm === 'drums' ? null : await hear(out[t], p => say('hear', (t + p) / 4)) };
          if (m.raw) res[nm].raw = out[t]; out[t] = null; }
        port.postMessage({ id: m.id, ok: { parts: res, secs: [(t1 - t0) / 1000, (performance.now() - t1) / 1000] } });
      }
    } catch (err) { port.postMessage({ id: m.id, err: String(err && err.message || err) }); }
  }); };
};
