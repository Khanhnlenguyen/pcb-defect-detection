// Âm báo ngắn, mặc định tắt.
let ctx = null, on = false;
export function enable(v) { on = v; if (v) { ctx ??= new AudioContext(); ctx.resume(); beep('hit'); } return on; }
const NOTES = { hit: [[880, 0, 0.07]], fail: [[220, 0, 0.16], [165, 0.17, 0.24]], review: [[440, 0, 0.12], [440, 0.18, 0.12]], pass: [[523, 0, 0.1], [784, 0.11, 0.2]], tick: [[1200, 0, 0.03]] };
export function beep(kind) {
  if (!on || !NOTES[kind]) return;
  for (const [f, at, len] of NOTES[kind]) {
    const t = ctx.currentTime + at, o = ctx.createOscillator(), g = ctx.createGain();
    o.type = kind === 'fail' ? 'square' : 'sine'; o.frequency.value = f;
    g.gain.setValueAtTime(0.0001, t); g.gain.exponentialRampToValueAtTime(kind === 'fail' ? 0.05 : 0.1, t + 0.01); g.gain.exponentialRampToValueAtTime(0.0001, t + len);
    o.connect(g).connect(ctx.destination); o.start(t); o.stop(t + len + 0.02);
  }
}
