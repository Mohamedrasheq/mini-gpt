// JavaScript copy of the writing loop in generate.py.
// `nextScores(ids)` runs the ONNX model and returns the scores for the next token (Float32Array).

export const BLOCK = 512;   // the model sees at most the last 512 tokens

// temperature 0 = always take the top token (greedy); otherwise sample from the top_k tokens
export function pick(scores, temperature, topK, random = Math.random) {
  if (!temperature) {
    let best = 0;
    for (let i = 1; i < scores.length; i++) if (scores[i] > scores[best]) best = i;
    return best;
  }
  let idx = Array.from(scores.keys());
  if (topK && topK < scores.length) idx = idx.sort((a, b) => scores[b] - scores[a]).slice(0, topK);
  const top = Math.max(...idx.map((i) => scores[i]));
  const w = idx.map((i) => Math.exp((scores[i] - top) / temperature));
  let r = random() * w.reduce((a, b) => a + b, 0);
  for (let j = 0; j < idx.length; j++) { r -= w[j]; if (r <= 0) return idx[j]; }
  return idx[idx.length - 1];
}

// Yields the token ids one by one, so the page can show the text as it is written
export async function* generate(nextScores, startIds, { nTokens = 200, temperature = 0.8, topK = 50, eot } = {}) {
  const ids = [...startIds];
  for (let n = 0; n < nTokens; n++) {
    const next = pick(await nextScores(ids.slice(-BLOCK)), temperature, topK);
    if (next === eot) return;
    ids.push(next);
    yield ids;
  }
}
