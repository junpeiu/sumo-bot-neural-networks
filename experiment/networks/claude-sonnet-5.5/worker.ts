import { parentPort } from 'node:worker_threads';
import { Net, practiceBot, playMatch, shapedScore, noiseVec, type Controller } from './engine.ts';

type NetSpec = { kind: 'net'; sizes: number[]; params: Float64Array };
type BotSpec = { kind: 'bot'; name: string };
type Spec = NetSpec | BotSpec;
const make = (s: Spec): Controller => s.kind === 'net' ? new Net(s.sizes, s.params) : practiceBot(s.name);

let setup: any = null, oppCtls: Controller[] = [], agents: Controller[] = [];
const port = parentPort!;
port.on('message', (msg: any) => {
  if (msg.type === 'setup') {
    setup = msg; oppCtls = msg.opps.map(make);
    port.postMessage({ ok: true });
  } else if (msg.type === 'es') {
    const { sizes, theta, sigma, noiseBase, seeds, drawW, speedW } = setup as { sizes: number[]; theta: Float64Array; sigma: number; noiseBase: number; seeds: number[]; drawW: number; speedW: number };
    const d = theta.length, eps = new Float64Array(d), cand = new Net(sizes, new Float64Array(d));
    const fp: number[] = [], fm: number[] = [];
    const evalCand = (params: Float64Array) => {
      cand.params = params;
      let total = 0;
      for (let k = 0; k < oppCtls.length; k++) {
        total += shapedScore(playMatch(cand, oppCtls[k], seeds[k]), 1, drawW, speedW);
        total += shapedScore(playMatch(oppCtls[k], cand, seeds[k]), -1, drawW, speedW);
      }
      return total / (2 * oppCtls.length);
    };
    for (const p of msg.pairs as number[]) {
      noiseVec(noiseBase, p, eps);
      const plus = new Float64Array(d), minus = new Float64Array(d);
      for (let i = 0; i < d; i++) { plus[i] = theta[i] + sigma * eps[i]; minus[i] = theta[i] - sigma * eps[i]; }
      fp.push(evalCand(plus)); fm.push(evalCand(minus));
    }
    port.postMessage({ pairs: msg.pairs, fp, fm });
  } else if (msg.type === 'agents') {
    agents = (msg.agents as Spec[]).map(make);
    port.postMessage({ ok: true });
  } else if (msg.type === 'matches') {
    const list = msg.list as number[][], out = new Float64Array(list.length * 3);
    list.forEach(([a, b, seed], i) => {
      const r = playMatch(agents[a], agents[b], seed);
      out[i * 3] = r.winner; out[i * 3 + 1] = r.ticks; out[i * 3 + 2] = r.adv;
    });
    port.postMessage({ out });
  }
});
