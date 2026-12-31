import { cpus } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { existsSync, mkdirSync, readFileSync, writeFileSync, appendFileSync } from 'node:fs';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { POLICIES, Simulation, networkPolicy, type Network, type Policy } from '../../src/simulation.ts';

const OUT = dirname(fileURLToPath(import.meta.url));
const POLICY_NAMES = Object.keys(POLICIES);
const SHAPE = [15, 16, 2] as const;
const PARAMS = SHAPE[0] * SHAPE[1] + SHAPE[1] + SHAPE[1] * SHAPE[2] + SHAPE[2];
const TRAIN_RANGE: readonly [number, number] = [750_000_000, 759_999_999];
const DEV_RANGE: readonly [number, number] = [2_450_000_000, 2_459_999_999];
type Genome = number[];
type EvalResult = { fitness: number; validationScore: number; mean: number; worst: number; rewardMean: number; rewardWorst: number; perPolicy: Record<string, number>; selfPlay: number | null };
type Candidate = { id: number; genome: Genome; sign: -1 | 0 | 1; noise?: number[] };

function rng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a += 0x6D2B79F5;
    let t = a;
    t = Math.imul(t ^ t >>> 15, t | 1);
    t ^= t + Math.imul(t ^ t >>> 7, t | 61);
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  };
}

function normal(random: () => number): number {
  const u = Math.max(1e-12, random());
  const v = random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function sampledSeeds(random: () => number, range: readonly [number, number], count: number): number[] {
  const width = range[1] - range[0] + 1;
  return Array.from({ length: count }, () => range[0] + Math.floor(random() * width));
}

function initialGenome(random: () => number): Genome {
  return Array.from({ length: PARAMS }, (_, i) => normal(random) * (i >= 16 * 15 && i < 16 * 15 + 16 || i >= PARAMS - 2 ? 0.25 : 1));
}

function modelFromGenome(g: Genome): Network {
  let at = 0;
  const layers: Network['layers'] = [];
  for (let li = 1; li < SHAPE.length; li++) {
    const input = SHAPE[li - 1], output = SHAPE[li];
    const scale = Math.sqrt(2 / (input + output));
    const weights = Array.from({ length: output }, () => Array.from({ length: input }, () => g[at++] * scale));
    const biases = Array.from({ length: output }, () => g[at++] * 0.2);
    layers.push({ weights, biases });
  }
  return { layers };
}

function genomeFromModel(model: Network): Genome {
  const g: Genome = [];
  for (let li = 0; li < model.layers.length; li++) {
    const input = SHAPE[li], output = SHAPE[li + 1];
    const scale = Math.sqrt(2 / (input + output));
    const layer = model.layers[li];
    for (const row of layer.weights) for (const weight of row) g.push(weight / scale);
    for (const bias of layer.biases) g.push(bias / 0.2);
  }
  return g;
}

function episode(seed: number, own: Policy, opponent: Policy, ownSeat: 0 | 1): { points: number; reward: number } {
  const sim = new Simulation(seed, 2);
  const policies: Policy[] = ownSeat === 0 ? [own, opponent] : [opponent, own];
  while (!sim.done) sim.step(policies);
  const ownId = ownSeat;
  const points = sim.winner === ownId ? 1 : sim.winner !== null ? 0 : 0.5;
  const self = sim.bots[ownId], other = sim.bots[1 - ownId];
  const ownRadius = Math.hypot(self.x, self.y), oppRadius = Math.hypot(other.x, other.y);
  const radialAdvantage = Math.max(-1, Math.min(1, (oppRadius - ownRadius) / Math.max(1, sim.radius)));
  const ownSurvival = self.outAt ?? 45;
  const opponentSurvival = other.outAt ?? 45;
  const survivalAdvantage = Math.max(-1, Math.min(1, (ownSurvival - opponentSurvival) / 45));
  // Bounded shaping gives losers a useful gradient while keeping every win above every draw, and every draw above every loss.
  const reward = points + 0.1 * radialAdvantage + 0.12 * survivalAdvantage;
  return { points, reward };
}

function robust(perPolicy: Record<string, number>): { mean: number; worst: number; score: number } {
  const scores = POLICY_NAMES.map((name) => perPolicy[name]);
  const mean = scores.reduce((a, b) => a + b, 0) / scores.length;
  const worst = Math.min(...scores);
  return { mean, worst, score: 0.75 * mean + 0.25 * worst };
}

function evalPractice(own: Policy, seeds: number[]): { points: Record<string, number>; rewards: Record<string, number> } {
  const points: Record<string, number> = {}, rewards: Record<string, number> = {};
  for (const name of POLICY_NAMES) {
    const opponent = POLICIES[name];
    let score = 0, reward = 0;
    for (const seed of seeds) {
      const left = episode(seed, own, opponent, 0), right = episode(seed, own, opponent, 1);
      score += left.points + right.points;
      reward += left.reward + right.reward;
    }
    points[name] = score / (2 * seeds.length);
    rewards[name] = reward / (2 * seeds.length);
  }
  return { points, rewards };
}

function evaluate(genome: Genome, seeds: number[], selfSeeds: number[], archive: Network[], stopAt: number): EvalResult | null {
  const own = networkPolicy(modelFromGenome(genome));
  const practice = evalPractice(own, seeds);
  if (Date.now() >= stopAt) return null;
  const points = robust(practice.points), rewards = robust(practice.rewards);
  let selfPlay: number | null = null;
  if (archive.length) {
    const opps: Policy[] = archive.map((m) => networkPolicy(m));
    let total = 0, n = 0;
    for (const opp of opps) for (const seed of selfSeeds) {
      total += episode(seed, own, opp, 0).reward + episode(seed, own, opp, 1).reward;
      n += 2;
    }
    selfPlay = total / n;
  }
  return {
    fitness: selfPlay === null ? rewards.score : 0.85 * rewards.score + 0.15 * selfPlay,
    validationScore: points.score, mean: points.mean, worst: points.worst,
    rewardMean: rewards.mean, rewardWorst: rewards.worst, perPolicy: practice.points, selfPlay,
  };
}

if (!isMainThread) {
  if (!parentPort) throw new Error('Worker has no parent port');
  parentPort.on('message', (task: { batch: number; items: Candidate[]; seeds: number[]; selfSeeds: number[]; archive: Network[]; stopAt: number }) => {
    const results: Array<{ id: number; result: EvalResult | null }> = [];
    for (const item of task.items) {
      if (Date.now() >= task.stopAt) { results.push({ id: item.id, result: null }); continue; }
      results.push({ id: item.id, result: evaluate(item.genome, task.seeds, task.selfSeeds, task.archive, task.stopAt) });
    }
    parentPort!.postMessage({ batch: task.batch, results });
  });
} else {
  type Opts = { official: boolean; minutes: number; workers: number; directions: number; trainSeeds: number; devSeeds: number; seed: number };
  function options(): Opts {
    const args = process.argv.slice(2);
    const val = (flag: string, fallback: number) => {
      const i = args.indexOf(flag);
      return i < 0 ? fallback : Number(args[i + 1]);
    };
    const official = args.includes('--official');
    const workers = Math.max(1, Math.min(10, Math.floor(val('--workers', official ? 10 : Math.min(4, cpus().length)))));
    return {
      official,
      minutes: official ? 84 : Math.min(60, Math.max(0.01, val('--minutes', 1))),
      workers,
      directions: official ? 48 : Math.max(2, Math.floor(val('--directions', 8))),
      trainSeeds: official ? 10 : Math.max(1, Math.floor(val('--train-seeds', 4))),
      devSeeds: official ? 32 : Math.max(2, Math.floor(val('--dev-seeds', 8))),
      seed: Math.floor(val('--seed', official ? 20261112 : 6112026)),
    };
  }

  const opts = options();
  mkdirSync(OUT, { recursive: true });
  const logPath = join(OUT, opts.official ? 'official-generations.jsonl' : 'trial-generations.jsonl');
  if (!opts.official && existsSync(logPath)) writeFileSync(logPath, '');
  const random = rng(opts.seed);
  const validationRandom = rng(0x4d2f17a9);
  const workers = Array.from({ length: opts.workers }, () => new Worker(new URL(import.meta.url), { workerData: 'sumo-worker' }));
  let batchId = 0;
  function evaluateBatch(items: Candidate[], seeds: number[], selfSeeds: number[], archive: Network[], stopAt: number): Promise<Array<{ id: number; result: EvalResult | null }>> {
    const id = ++batchId;
    const promises = workers.map((worker, w) => new Promise<Array<{ id: number; result: EvalResult | null }>>((resolve, reject) => {
      const subset = items.filter((_, i) => i % workers.length === w);
      const onMessage = (msg: { batch: number; results: Array<{ id: number; result: EvalResult | null }> }) => {
        if (msg.batch !== id) return;
        worker.off('message', onMessage);
        worker.off('error', onError);
        resolve(msg.results);
      };
      const onError = (err: Error) => { worker.off('message', onMessage); reject(err); };
      worker.on('message', onMessage);
      worker.once('error', onError);
      worker.postMessage({ batch: id, items: subset, seeds, selfSeeds, archive, stopAt });
    }));
    return Promise.all(promises).then((parts) => parts.flat().sort((a, b) => a.id - b.id));
  }

  function saveJson(name: string, value: unknown) {
    writeFileSync(join(OUT, name), `${JSON.stringify(value, null, 2)}\n`);
  }

  async function main() {
    const start = Date.now(), stopAt = start + opts.minutes * 60_000;
    let mean = initialGenome(random), sigma = 0.42, generation = 0;
    let bestDev = -Infinity, bestDevModel: Network | null = null, bestDevMeta: unknown = null;
    let archive: Network[] = [];
    const trainRange = TRAIN_RANGE;
    saveJson('run-config.json', {
      startedAt: new Date(start).toISOString(), mode: opts.official ? 'official' : 'trial', minutesLimit: opts.minutes,
      workers: opts.workers, directions: opts.directions, trainingSeedsPerCandidate: opts.trainSeeds,
      developmentSeedsPerComparison: opts.devSeeds, trainRange, devRange: DEV_RANGE, architecture: SHAPE,
      algorithm: 'antithetic evolution strategy with shaped outcomes and periodic archive self-play', seed: opts.seed,
    });
    console.log(`Start ${opts.official ? 'official' : 'trial'} run; workers=${opts.workers}, directions=${opts.directions}, trainSeeds=${opts.trainSeeds}, devSeeds=${opts.devSeeds}, limit=${opts.minutes}m`);
    while (Date.now() < stopAt) {
      generation++;
      const seeds = sampledSeeds(random, trainRange, opts.trainSeeds);
      const selfSeeds = sampledSeeds(random, trainRange, 3);
      const candidates: Candidate[] = [{ id: 0, genome: mean.slice(), sign: 0 }];
      const noises: number[][] = [];
      for (let i = 0; i < opts.directions; i++) {
        const noise = Array.from({ length: PARAMS }, () => normal(random));
        noises.push(noise);
        candidates.push({ id: candidates.length, sign: 1, noise, genome: mean.map((x, j) => x + sigma * noise[j]) });
        candidates.push({ id: candidates.length, sign: -1, noise, genome: mean.map((x, j) => x - sigma * noise[j]) });
      }
      const evaluated = await evaluateBatch(candidates, seeds, selfSeeds, archive, stopAt);
      const results = new Map(evaluated.map((entry) => [entry.id, entry.result]));
      const complete = candidates.every((c) => results.get(c.id) !== null && results.has(c.id));
      if (!complete) break;
      const fitness = candidates.map((c) => results.get(c.id)!.fitness);
      let maxTrain = -Infinity, maxIndex = -1;
      for (let i = 1; i < fitness.length; i++) if (fitness[i] > maxTrain) { maxTrain = fitness[i]; maxIndex = i; }
      const centerScore = fitness[0];

      // The antithetic score difference estimates a natural-gradient direction.
      const grad = new Array(PARAMS).fill(0);
      for (let d = 0; d < opts.directions; d++) {
        const plus = results.get(1 + 2 * d)!.fitness;
        const minus = results.get(2 + 2 * d)!.fitness;
        const difference = plus - minus;
        const noise = noises[d];
        for (let j = 0; j < PARAMS; j++) grad[j] += difference * noise[j];
      }
      const rate = 0.035;
      for (let j = 0; j < PARAMS; j++) mean[j] += rate * grad[j] / (2 * opts.directions * sigma);
      if (maxTrain > centerScore + 1e-6) sigma = Math.max(0.07, sigma * 0.995);
      else sigma = Math.min(0.65, sigma * 1.012);

      const trainBest = modelFromGenome(candidates[maxIndex].genome);
      if (generation % 20 === 0) {
        archive.push(trainBest);
        if (archive.length > 3) archive.shift();
      }

      let validation: Array<{ id: number; result: EvalResult | null }> = [];
      let currentValidationSeeds: number[] = [];
      if (generation % 3 === 0 || generation === 1) {
        currentValidationSeeds = sampledSeeds(validationRandom, DEV_RANGE, opts.devSeeds);
        const topIds = candidates.slice(1).map((c) => c.id).sort((a, b) => fitness[b] - fitness[a]).slice(0, 3);
        const validateCandidates = [0, ...topIds].map((id) => candidates[id]);
        if (bestDevModel) validateCandidates.push({ id: candidates.length + 5, genome: genomeFromModel(bestDevModel), sign: 0 });
        validation = await evaluateBatch(validateCandidates, currentValidationSeeds, [], [], stopAt);
        let comparisonBest = -Infinity, comparisonModel: Network | null = null, comparisonMeta: unknown = null;
        for (let i = 0; i < validateCandidates.length; i++) {
          const entry = validation.find((x) => x.id === validateCandidates[i].id);
          if (!entry?.result) continue;
          const score = entry.result.validationScore;
          if (score > comparisonBest) {
            comparisonBest = score;
            comparisonModel = modelFromGenome(validateCandidates[i].genome);
            comparisonMeta = { generation, developmentScore: score, developmentSeeds: currentValidationSeeds, development: entry.result };
          }
        }
        if (comparisonModel) {
          bestDev = comparisonBest;
          bestDevModel = comparisonModel;
          bestDevMeta = comparisonMeta;
          saveJson('development-champion.json', { ...bestDevMeta as object, model: bestDevModel });
        }
      }
      const center = results.get(0)!;
      const bestResult = results.get(maxIndex)!;
      const line = {
        generation, elapsedMinutes: (Date.now() - start) / 60_000, sigma, centerFitness: center.fitness,
        bestFitness: bestResult.fitness, bestTrainMean: bestResult.mean, bestTrainWorst: bestResult.worst,
        bestTrainRewardMean: bestResult.rewardMean, bestTrainRewardWorst: bestResult.rewardWorst,
        bestTrainPolicies: bestResult.perPolicy, selfPlay: bestResult.selfPlay, developmentBest: bestDev,
        archiveSize: archive.length, trainSeeds: seeds, developmentSeeds: currentValidationSeeds,
      };
      appendFileSync(logPath, `${JSON.stringify(line)}\n`);
      if (generation % 5 === 0 || generation === 1) {
        saveJson('checkpoint.json', { generation, mean: modelFromGenome(mean), bestDevelopment: bestDev, bestDevelopmentModel: bestDevModel, bestDevelopmentMeta: bestDevMeta });
      }
      console.log(`gen=${generation} train=${center.fitness.toFixed(3)}/${center.validationScore.toFixed(3)} best=${bestResult.fitness.toFixed(3)} devBest=${Number.isFinite(bestDev) ? bestDev.toFixed(3) : 'n/a'} sigma=${sigma.toFixed(3)} elapsed=${((Date.now() - start) / 60000).toFixed(1)}m`);
    }
    if (!bestDevModel) {
      // A short run may end before scheduled validation; select the random-start mean on dev.
      const fallbackSeeds = sampledSeeds(validationRandom, DEV_RANGE, opts.devSeeds);
      const result = await evaluateBatch([{ id: 0, genome: mean, sign: 0 }], fallbackSeeds, [], [], Date.now() + 60_000);
      if (!result[0]?.result) throw new Error('Could not validate a model before stopping');
      bestDevModel = modelFromGenome(mean);
      bestDev = result[0].result.validationScore;
      bestDevMeta = { generation, developmentScore: bestDev, developmentSeeds: fallbackSeeds, development: result[0].result };
    }
    const elapsed = (Date.now() - start) / 60_000;
    saveJson('run-summary.json', { completedAt: new Date().toISOString(), actualMinutes: elapsed, generations: generation, bestDevelopment: bestDev, bestDevelopmentMeta: bestDevMeta, workers: opts.workers, architecture: SHAPE });
    if (opts.official) {
      saveJson('bot.json', bestDevModel);
      const { createHash } = await import('node:crypto');
      const hash = createHash('sha256').update(readFileSync(join(OUT, 'bot.json'))).digest('hex');
      writeFileSync(join(OUT, 'bot.sha256'), `${hash}  bot.json\n`);
      console.log(`FROZEN bot.json sha256=${hash}`);
    } else {
      saveJson('trial-best.json', bestDevModel);
    }
    console.log(`Finished in ${elapsed.toFixed(2)} minutes after ${generation} generations.`);
  }

  main().catch((error) => { console.error(error); process.exitCode = 1; }).finally(() => { for (const worker of workers) void worker.terminate(); });
}
