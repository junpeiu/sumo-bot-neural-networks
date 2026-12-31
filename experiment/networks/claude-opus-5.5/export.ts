// Convert a training checkpoint (free mirror-tied params) into a plain bot.json.
// Usage: npx tsx competitors/claude-opus-5.5/export.ts <ckpt.json> <out bot.json>
import { readFileSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { MLP, expand } from './lib.ts';
const [src, dst] = process.argv.slice(2);
const c = JSON.parse(readFileSync(src, 'utf8'));
const text = JSON.stringify(new MLP(c.sizes, expand(c.sizes, new Float64Array(c.free))).toJSON());
writeFileSync(dst, text);
console.log(dst, 'sha256', createHash('sha256').update(text).digest('hex'));
