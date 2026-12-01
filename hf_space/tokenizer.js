// JavaScript copy of tokenizer.py (byte-level BPE, 8,192 tokens). Must give the SAME ids as Python;
// checked with a test on held-out text. `merges` is the list in tokenizer_8k.json.

export const EOT = "<|endoftext|>";

// Python's \s (str.isspace) differs from JS \s, so it is spelled out (same list as Python uses)
const SP = "\\t\\n\\v\\f\\r\\x1c-\\x20\\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000";
// Same pattern as SPLIT in tokenizer.py: words (with their leading space), numbers, punctuation, spaces
const SPLIT = new RegExp(
  `'(?:s|t|re|ve|m|ll|d)| ?[A-Za-z]+| ?[0-9]+| ?[^${SP}A-Za-z0-9]+|[${SP}]+(?![^${SP}])|[${SP}]+`, "gu");

export class Tokenizer {
  constructor(merges) {
    this.rank = new Map();                      // pair (a * 65536 + b) -> new piece id
    this.pieces = [];                           // id -> bytes
    for (let i = 0; i < 256; i++) this.pieces.push(Uint8Array.of(i));
    merges.forEach(([a, b], i) => {
      this.rank.set(a * 65536 + b, 256 + i);
      const p = new Uint8Array(this.pieces[a].length + this.pieces[b].length);
      p.set(this.pieces[a]); p.set(this.pieces[b], this.pieces[a].length);
      this.pieces.push(p);
    });
    this.eot = 256 + merges.length;
    this.pieces.push(new TextEncoder().encode(EOT));
    this.cache = new Map();
    this.decoder = new TextDecoder("utf-8");   // bad bytes -> U+FFFD, like Python's errors="replace"
  }

  encodeChunk(chunk) {
    const hit = this.cache.get(chunk);
    if (hit) return hit;
    let ids = Array.from(new TextEncoder().encode(chunk));
    while (ids.length > 1) {
      let best = Infinity, bestKey = -1;        // earliest learned join first
      for (let i = 0; i < ids.length - 1; i++) {
        const r = this.rank.get(ids[i] * 65536 + ids[i + 1]);
        if (r !== undefined && r < best) { best = r; bestKey = ids[i] * 65536 + ids[i + 1]; }
      }
      if (bestKey < 0) break;
      const out = [];
      for (let i = 0; i < ids.length; i++) {
        if (i < ids.length - 1 && ids[i] * 65536 + ids[i + 1] === bestKey) { out.push(best); i++; }
        else out.push(ids[i]);
      }
      ids = out;
    }
    this.cache.set(chunk, ids);
    return ids;
  }

  encode(text) {
    const ids = [];
    text.split(EOT).forEach((part, i) => {
      if (i > 0) ids.push(this.eot);
      for (const m of part.matchAll(SPLIT)) ids.push(...this.encodeChunk(m[0]));
    });
    return ids;
  }

  decode(ids) {
    const parts = ids.map((i) => this.pieces[i]);
    const bytes = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
    let o = 0;
    for (const p of parts) { bytes.set(p, o); o += p.length; }
    return this.decoder.decode(bytes);
  }
}
