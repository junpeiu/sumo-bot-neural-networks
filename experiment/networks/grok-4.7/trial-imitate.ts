import { FastNet, mulberry32 } from './fastnn.ts';
import { collectDagger, collectTeacherData, practiceOpponents, trainSupervised } from './learn.ts';
import { evalVsPractice, netPolicy, playMatch } from './match.ts';
import { clipParams, policyFromParams, type Params } from './param.ts';
import { POLICIES } from '../../src/simulation.ts';

const best: Params = clipParams([
  0.25606446604503763, 0.08237583450161125, 0.39638264695759945, 1.260075512393799,
  0.28399147094763116, 0.0868815434417604, 0.19835576800527896, 0.20364888815615165,
  0.28743422525261364, 0.3546422675969683, 0.16245317423640113, 0.9778762039659347,
  0.09137858526121545, 0.9249213505395069, -0.19683259144408835,
]);
const teacher = policyFromParams(best);
const rng = mulberry32(830000888);
const seeds = Array.from({ length: 16 }, (_, i) => 830002000 + i);
const opps = practiceOpponents();

const big = new FastNet([15, 128, 96, 48, 2]);
big.randomize(rng);
const t0 = performance.now();
for (let i = 0; i < 20; i++) playMatch(netPolicy(big), POLICIES.Guardian, 830002100 + i);
console.log('big net ms/match', (performance.now() - t0) / 20);

console.log('collect');
let data = collectTeacherData(teacher, seeds, opps, 1);
console.log('samples', data.length);

async function run(sizes: number[], tag: string) {
  const net = new FastNet(sizes);
  net.randomize(mulberry32(830000900 + sizes[1]));
  let local = data;
  for (let round = 0; round < 5; round++) {
    const lr = round < 2 ? 0.0015 : 0.0007;
    const loss = trainSupervised(net, local, { epochs: round === 0 ? 16 : 8, batch: 48, lr, rng });
    const dev = evalVsPractice(netPolicy(net), Array.from({ length: 16 }, (_, i) => 2530000500 + i));
    console.log(JSON.stringify({ tag, round, loss, wins: dev.wins, draws: dev.draws, losses: dev.losses, byBot: dev.byBot }));
    local = local.concat(collectDagger(net, teacher, seeds.slice(0, 8), opps, 2));
    if (local.length > 120000) local = local.slice(local.length - 120000);
  }
}

await run([15, 80, 80, 40, 2], '80');
await run([15, 128, 96, 48, 2], '128');
