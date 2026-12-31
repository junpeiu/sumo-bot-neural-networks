import { readFileSync } from 'node:fs';
import { networkPolicy } from '../../src/simulation.ts';
import { FastNet } from './fastnn.ts';
import { evalVsPractice, netPolicy } from './match.ts';

const path = process.argv[2] ?? 'competitors/grok-4.7/trial-run/bot.json';
const raw = JSON.parse(readFileSync(path, 'utf8'));
networkPolicy(raw);
const net = FastNet.fromJSON(raw);
const seeds = Array.from({ length: 40 }, (_, i) => 2530000000 + i);
const ev = evalVsPractice(netPolicy(net), seeds);
console.log(JSON.stringify({ path, points: ev.wins + 0.5 * ev.draws, ...ev }, null, 2));
