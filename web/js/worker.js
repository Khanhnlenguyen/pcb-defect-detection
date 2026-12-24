import { load } from './runtime.js';

let runtime, chain = Promise.resolve();
onmessage = ({ data: { id, type, job } }) => {
  chain = chain.then(async () => {
    try {
      if (type === 'load') {
        runtime = await load(value => postMessage({ id, type: 'progress', value }));
        postMessage({ id, type: 'done', value: { config: runtime.config, threads: runtime.threads, speed: runtime.speed } });
      } else {
        const t0 = performance.now();
        const detections = await runtime.detect(job, (i, n, tile, hits) => postMessage({ id, type: 'progress', value: { i, n, tile, hits } }));
        postMessage({ id, type: 'done', value: { detections, ms: performance.now() - t0 } });
      }
    } catch (e) { postMessage({ id, type: 'error', value: String(e?.message || e) }); }
  });
};
