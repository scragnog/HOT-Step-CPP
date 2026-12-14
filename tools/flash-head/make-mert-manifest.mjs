// Build a yue2_preprocess.json so `ace-train yue2-tokenize --dump-mert` can extract MERT head-input
// features (25 fps x 1024, f16) for every finished song in the Flash corpus (HOTSTEP-1512).
//   node tools/flash-head/make-mert-manifest.mjs F:\hot-step-flash-corpus [N] [out-dir]
// Output: <out-dir, default corpus/_mert>/yue2_preprocess.json; features land in <out-dir>/codes/<id>.mert.f16.
// "frames" is the Flash token count, so yue2-tokenize checks MERT frames against the Flash tokens (+-1).
import fs from 'node:fs';
import path from 'node:path';
const dir = process.argv[2];
const cap = Number(process.argv[3] || 1e9);
const out = process.argv[4] || path.join(dir, '_mert');
fs.mkdirSync(out, { recursive: true });
const sources = [];
for (const line of fs.readFileSync(path.join(dir, 'manifest.jsonl'), 'utf8').split('\n')) {
  if (!line.trim()) continue;
  let m; try { m = JSON.parse(line); } catch { continue; }
  if (sources.length >= cap) break;
  sources.push({ name: m.id, source: path.join(dir, m.audio), latents: `latents/${m.id}.npy`, frames: m.n_tokens, clips: 0, loudness_gain_db: 0 });
}
fs.writeFileSync(path.join(out, 'yue2_preprocess.json'), JSON.stringify({
  format: 'yue2-preprocess-v1', sample_rate: 48000, downsampling_ratio: 1920, latent_dim: 128, clip_frames: 1, sources, clips: [],
}));
console.log(`${sources.length} songs -> ${out}`);
