import { fork, type ChildProcess } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { POLICIES, Simulation, type Policy } from '../../src/simulation.ts';
import { fastPolicy, type Genome } from './network.ts';

export type Player = { id: string; net: Genome; family: string };
export type Fixture = { foe: string | Player; seeds: number[]; side: 0 | 1 | 2 };
export type Record = { wins: number; draws: number; losses: number; ticks: number; shape: number };
export const empty = (): Record => ({ wins: 0, draws: 0, losses: 0, ticks: 0, shape: 0 });
export const games = (s: Record) => s.wins + s.draws + s.losses;
export const points = (s: Record) => (s.wins + 0.5 * s.draws) / Math.max(1, games(s));
export const foeId = (f: Fixture) => typeof f.foe === 'string' ? f.foe : f.foe.id;
export function add(a: Record, b: Record) {
  a.wins += b.wins; a.draws += b.draws; a.losses += b.losses;
  a.ticks += b.ticks; a.shape += b.shape;
  return a;
}

export function play(actor: Policy, foe: Policy, seed: number, side: number, r: Record) {
  const sim = new Simulation(seed), policies = side ? [foe, actor] : [actor, foe];
  let advantage = 0, samples = 0;
  while (!sim.done) {
    sim.step(policies);
    if (sim.tick % 60 === 0) {
      const me = sim.bots[side], other = sim.bots[1 - side];
      advantage += (Math.hypot(other.x, other.y) - Math.hypot(me.x, me.y)) / sim.radius;
      samples++;
    }
  }
  const me = sim.bots[side], other = sim.bots[1 - side];
  const end = (Math.hypot(other.x, other.y) - Math.hypot(me.x, me.y)) / sim.radius;
  const sign = sim.winner === null ? 0 : sim.winner === side ? 1 : -1;
  if (sign > 0) r.wins++; else if (sign < 0) r.losses++; else r.draws++;
  // A small tiebreak for faster ring-outs and inside position. League
  // promotion and final selection use regulation match points exclusively.
  r.shape += sign * (1 - sim.tick / 2700) * 0.35 +
    0.40 * end + 0.25 * advantage / Math.max(1, samples);
  r.ticks += sim.tick;
}

type Job = { actor: Genome; fixtures: { id: string; net?: Genome; seeds: number[]; side: number }[]; reset: boolean };
type Reply = { records: Record[]; cpuUs: number; processCpuUs: number };
if (process.argv[2] === 'worker' && process.send) {
  const cache = new Map<string, Policy>();
  process.on('message', (job: Job) => {
    const start = process.cpuUsage();
    if (job.reset) cache.clear();
    const actor = fastPolicy(job.actor);
    const records = job.fixtures.map(f => {
      if (f.net) cache.set(f.id, fastPolicy(f.net));
      const foe = POLICIES[f.id] ?? cache.get(f.id);
      if (!foe) throw new Error('Unknown sparring partner ' + f.id);
      const r = empty();
      for (const seed of f.seeds) {
        if (f.side !== 1) play(actor, foe, seed, 0, r);
        if (f.side !== 0) play(actor, foe, seed, 1, r);
      }
      return r;
    });
    const cpu = process.cpuUsage(start);
    const total = process.cpuUsage();
    process.send!({ records, cpuUs: cpu.user + cpu.system, processCpuUs:total.user+total.system });
  });
}

type Slot = { child: ChildProcess; known: Set<string>; cpuUs:number; resolve?: (r: Reply) => void; reject?: (e: Error) => void };
type Batch = { actor:Player; fixtures:Fixture[]; accept:(records:Record[])=>void };
export class Pool {
  slots: Slot[] = [];
  matches = 0; ticks = 0; cpuUs = 0; closed = false;
  constructor(count: number) {
    if (!Number.isInteger(count) || count < 1 || count > 10) throw Error('Use 1–10 workers');
    for (let i = 0; i < count; i++) {
      const child = fork(fileURLToPath(import.meta.url), ['worker'], {
        execArgv: ['--import', 'tsx'], serialization: 'advanced', stdio: ['ignore','inherit','inherit','ipc'],
      });
      const slot: Slot = { child, known: new Set(), cpuUs:0 };
      child.on('message', (reply: Reply) => slot.resolve?.(reply));
      child.on('error', error => slot.reject?.(error));
      child.on('exit', (code, signal) => {
        if (!this.closed) slot.reject?.(new Error('Worker exited ' + (signal ?? code)));
      });
      this.slots.push(slot);
    }
  }
  async score(actors: Player[], fixtures: Fixture[], chunk = 12): Promise<Record[][]> {
    const out: Record[][] = actors.map(() => Array(fixtures.length));
    const jobs: Batch[] = [];
    const size = Math.min(chunk, Math.max(1, Math.ceil(fixtures.length / Math.ceil(this.slots.length / actors.length))));
    for (let i = 0; i < actors.length; i++) for (let start = 0; start < fixtures.length; start += size) {
      jobs.push({actor:actors[i],fixtures:fixtures.slice(start,start+size),
        accept:records=>{ for (const [k,r] of records.entries()) out[i][start+k]=r; }});
    }
    await this.batches(jobs);
    return out;
  }
  async roundRobin(players:Player[],seeds:number[]) {
    const out=players.map(()=>players.map(()=>empty()));
    const jobs:Batch[]=[];
    for (let i=0;i<players.length;i++) {
      out[i][i].draws=1;
      for (let j=i+1;j<players.length;j++) for (let k=0;k<seeds.length;k+=12) {
        const f:Fixture={foe:players[j],seeds:seeds.slice(k,k+12),side:2};
        jobs.push({actor:players[i],fixtures:[f],accept:([r])=>{
          add(out[i][j],r);
          add(out[j][i],{...r,wins:r.losses,losses:r.wins,shape:-r.shape});
        }});
      }
    }
    await this.batches(jobs);
    return out;
  }
  private async batches(jobs:Batch[]) {
    let next = 0;
    await Promise.all(this.slots.map(async slot => {
      while (next < jobs.length) {
        if (this.closed) throw Error('Pool closed');
        const job = jobs[next++], actor = job.actor;
        const reset = slot.known.size > 2000;
        if (reset) slot.known.clear();
        const fs = job.fixtures.map(f => {
          const id = foeId(f), send = typeof f.foe !== 'string' && !slot.known.has(id);
          if (send) slot.known.add(id);
          return { id, net: send ? (f.foe as Player).net : undefined, seeds: f.seeds, side: f.side };
        });
        const reply = await new Promise<Reply>((resolve, reject) => {
          slot.resolve = resolve; slot.reject = reject;
          slot.child.send({ actor: actor.net, fixtures: fs, reset } satisfies Job,
            e => { if (e) reject(e); });
        });
        slot.resolve = undefined; slot.reject = undefined;
        job.accept(reply.records);
        for (const r of reply.records) {
          this.matches += games(r); this.ticks += r.ticks;
        }
        this.cpuUs += reply.cpuUs;
        slot.cpuUs = reply.processCpuUs;
      }
    }));
  }
  close() {
    this.closed = true;
    for (const slot of this.slots) {
      slot.reject?.(new Error('Pool closed'));
      slot.child.kill('SIGKILL');
    }
  }
}
