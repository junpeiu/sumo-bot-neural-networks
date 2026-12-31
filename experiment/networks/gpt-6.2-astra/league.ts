import { POLICIES } from '../../src/simulation.ts';
import { Search, grow } from './evolution.ts';
import { randomEndgame } from './endgame.ts';
import { randomBlend } from './composition.ts';
import { Pool, games, points, foeId, type Fixture, type Player, type Record } from './matches.ts';
import { Rng, type Genome } from './network.ts';
import { sampleSeeds } from './openings.ts';
import { material } from './tactics.ts';

export type Lane = {
  name: string; search: Search; champion: Player; raw: Genome; stale: number; gens: number;
  weak: (string | Player)[]; drawFoes?: (string|Player)[]; target?:Player;
  contenders: { player: Player; raw: Genome }[];
};
export type League = {
  lines: Lane[]; title: Player; hall: Player[]; archive: Player[];
  warm: Player[]; openings: Player[]; spar: Player[]; specialists:Player[]; epoch: number; serial: number;
};
type Group = 'live'|'title'|'past'|'opening'|'warm'|'random'|'practice'|'independent';
type Panel = { fixtures: Fixture[]; groups: Group[] };
type Log = (kind: string, data: object) => void;
const practice = Object.keys(POLICIES);
const importance: { [K in Group]: number } = {live:.34,title:.15,past:.20,opening:.10,warm:.08,random:.08,practice:.05,independent:.30};
const unique = (players: Player[]) => [...new Map(players.map(p=>[p.id,p])).values()];
function pickMany<T>(items: T[], n: number, rng: Rng) { return rng.shuffle([...items]).slice(0,n); }
function perFamily(pool: Player[], depth: number, rng: Rng) {
  const result: Player[] = [];
  for (const family of new Set(pool.map(p=>p.family)))
    result.push(...pickMany(pool.filter(p=>p.family===family),depth,rng));
  return result;
}
function makePanel(groups: [Group,(Player|string)[]][], seedRange: number[], count: number, rng: Rng): Panel {
  const fixtures: Fixture[] = [], names: Group[] = [];
  for (const [group, list] of groups) for (const foe of list) {
    fixtures.push({foe, seeds:sampleSeeds(rng,seedRange,count),side:2});
    names.push(group);
  }
  return {fixtures, groups:names};
}
function value(row: Record[], panel: Panel) {
  const totals = new Map<Group,number[]>(), hard: number[] = [];
  for (let i=0; i<row.length; i++) {
    const v = points(row[i]), group = panel.groups[i];
    if (!totals.has(group)) totals.set(group,[]);
    totals.get(group)!.push(v);
    if (group === 'live' || group === 'past' || group === 'title') hard.push(v);
  }
  let score=0, weight=0;
  const means: Partial<{[K in Group]:number}> = {};
  for (const [group, list] of totals) {
    means[group] = list.reduce((a,b)=>a+b,0)/list.length;
    score += importance[group]*means[group]!;
    weight += importance[group];
  }
  hard.sort((a,b)=>a-b);
  const bottom = hard.slice(0,Math.max(1,Math.ceil(hard.length/4)));
  const tail = bottom.length ? bottom.reduce((a,b)=>a+b,0)/bottom.length : score/weight;
  return { score:0.90*score/weight+0.10*tail, means };
}
function trainingPanel(l: Lane, league: League, rng: Rng, range: number[]) {
  const fs: Fixture[] = [], weights: number[] = [];
  function take(foe: string|Player, weight: number, paired = false) {
    fs.push({foe, seeds:sampleSeeds(rng,range,1), side:paired?2:rng.int(2) as 0|1});
    weights.push(weight);
  }
  const rivals = league.lines.map(line=>line.champion);
  if (l.name==='wrestler' && l.target) {
    // Fix the target across several epochs. A moving champion otherwise
    // disappears before a specialist can learn a reliable counter.
    fs.push({foe:l.target,seeds:sampleSeeds(rng,range,5),side:2});
    weights.push(12);
    take(league.title,1.2,true);
    for (const p of pickMany(rivals,2,rng)) take(p,0.8,true);
    take(rng.pick(league.specialists),0.7);
    take(rng.pick(practice),0.6);
    return {fs,weights};
  }
  const attacker = ['counter','flank','wrestler','late-counter'].includes(l.name);
  const specialist = ['linear','maneuver','breaker'].includes(l.name);
  take(league.title,attacker?4:1.5,true);
  take(l.champion,0.85,true);
  for (const p of pickMany(rivals,3,rng)) take(p,1.1);
  for (const p of pickMany(l.weak,2,rng)) take(p,1.15,true);
  for (const p of pickMany(league.hall,2,rng)) take(p,1.0);
  for (const p of pickMany(league.archive,2,rng)) take(p,0.85);
  for (const p of pickMany(league.specialists,2,rng)) take(p,0.9);
  if (l.name==='late-counter' || l.name==='endgame')
    for (const p of pickMany(l.drawFoes??[],3,rng)) take(p,1.7,true);
  take(rng.pick(league.warm),0.70);
  take(rng.pick(league.openings),0.85);
  take(rng.pick(league.spar),0.65);
  for (const p of pickMany(practice,specialist?4:2,rng)) take(p,specialist?1.1:0.5);
  return {fs, weights};
}
export async function evolve(l: Lane, league: League, pool: Pool, rng: Rng,
  range: number[], count: number, log: Log) {
  const proposals = l.search.ask(count);
  const actors = proposals.map(p=>({id:'v'+(++league.serial),net:material(p.net),family:l.name}));
  const {fs,weights} = trainingPanel(l,league,rng,range);
  const rows = await pool.score(actors,fs,fs.length);
  const weightSum = weights.reduce((a,b)=>a+b,0);
  const drawValue=['counter','wrestler','late-counter','breaker'].includes(l.name)?0.24:0.5;
  const scores = rows.map(row=>row.reduce((s,r,i)=>s+weights[i]*(r.wins+drawValue*r.draws+0.05*r.shape)/games(r),0)/weightSum);
  const top = l.search.tell(proposals,scores);
  const winner = {player:actors[top],raw:proposals[top].net};
  l.contenders = [...l.contenders.slice(-1),winner];
  l.gens++;
  log('generation',{epoch:league.epoch,line:l.name,generation:l.gens,population:count,
    best:winner.player.id,bestFitness:scores[top],meanFitness:scores.reduce((a,b)=>a+b,0)/count,
    sigma:l.search.sigma,opponents:fs.map(foeId),matches:pool.matches});
}
export async function promote(league: League, pool: Pool, rng: Rng, dev: number[], seeds: number, log: Log) {
  const competitors:{player:Player;raw:Genome}[][] = league.lines.map(l => {
    const raw = {...l.search.mean,genes:[...l.search.mean.genes]};
    const mean = {id:'m'+(++league.serial),family:l.name,net:material(raw)};
    return [{player:l.champion,raw:l.raw}, ...l.contenders, {player:mean,raw}];
  });
  const actors = unique([league.title,...competitors.flat().map(c=>c.player),...pickMany(league.hall,2,rng)]);
  const panel = makePanel([
    ['live',league.lines.map(l=>l.champion)],
    ['title',unique([league.title,...league.lines.flatMap(l=>l.target?[l.target]:[]),...pickMany(league.hall,3,rng)])],
    ['past',pickMany(league.archive,7,rng)],['opening',[...pickMany(league.openings,3,rng),...pickMany(league.specialists,4,rng)]],
    ['warm',pickMany(league.warm,4,rng)],['random',pickMany(league.spar,4,rng)],['practice',practice],
  ],dev,seeds,rng);
  const rows = await pool.score(actors,panel.fixtures);
  const rated = actors.map((p,i)=>({p, ...value(rows[i],panel),row:rows[i]})).sort((a,b)=>b.score-a.score);
  const info = new Map(rated.map(r=>[r.p.id,r]));
  const short = unique([...rated.slice(0,7).map(r=>r.p),league.title]);
  const rr = await pool.roundRobin(short,sampleSeeds(rng,dev,seeds*3));
  const ranked = short.map((p,i)=>({p,screen:info.get(p.id)!.score,
    duel:rr[i].reduce((v,r,j)=>v+(j===i?0:points(r)),0)/(short.length-1)})).map(r=>({...r,score:0.72*r.screen+0.28*r.duel}))
    .sort((a,b)=>b.score-a.score);
  const title = ranked[0].p;
  for (const [i,l] of league.lines.entries()) {
    const pick = competitors[i].map(c=>{
      const t=info.get(c.player.id)!;
      let score=t.score;
      if (['flank','counter','wrestler','late-counter'].includes(l.name)) {
        const duel=t.row[panel.groups.indexOf('title')];
        score=0.65*score+0.35*(duel.wins+0.25*duel.draws)/games(duel);
      }
      if (l.name==='wrestler' && l.target) {
        const duel=t.row[panel.fixtures.findIndex(f=>foeId(f)===l.target!.id)];
        score=.24*score+.76*(duel.wins+.22*duel.draws)/games(duel);
      }
      if (['linear','maneuver','breaker'].includes(l.name)) score=0.68*score+0.32*t.means.practice!;
      return {...c,score};
    }).sort((a,b)=>b.score-a.score)[0];
    l.stale = pick.player.id===l.champion.id ? l.stale+1 : 0;
    l.champion = pick.player; l.raw = pick.raw;
    const row=info.get(pick.player.id)!.row;
    if (l.name==='wrestler' && l.target && !league.specialists.some(p=>p.id===l.champion.id)) {
      const fight=row[panel.fixtures.findIndex(f=>foeId(f)===l.target!.id)];
      if (points(fight)>=.75) {
        league.specialists.push(l.champion);
        if (league.specialists.length>100) league.specialists.splice(16+rng.int(65),1);
      }
    }
    l.weak = row.map((r,j)=>({foe:panel.fixtures[j].foe,v:points(r)+rng.next()*0.1}))
      .sort((a,b)=>a.v-b.v).slice(0,7).map(r=>r.foe);
    l.drawFoes=row.map((r,j)=>({foe:panel.fixtures[j].foe,v:r.draws/games(r)+rng.next()*0.1}))
      .sort((a,b)=>b.v-a.v).slice(0,8).map(o=>o.foe);
    l.contenders = [];
    if (!league.archive.some(p=>p.id===pick.player.id)) league.archive.push(pick.player);
  }
  league.title=title;
  if (!league.hall.some(p=>p.id===title.id)) league.hall.push(title);
  // Keep early and intermediate opponents via random eviction. Active
  // champions remain available separately even if a snapshot is evicted.
  while (league.archive.length>480) league.archive.splice(rng.int(league.archive.length-30),1);
  while (league.hall.length>100) league.hall.splice(rng.int(league.hall.length-10),1);
  log('promotion',{epoch:league.epoch,winner:title.id,family:title.family,
    bracket:ranked.map(r=>({id:r.p.id,score:r.score,screen:r.screen,duel:r.duel})),
    leaders:league.lines.map(l=>({line:l.name,id:l.champion.id,score:info.get(l.champion.id)!.score})),
    winnerGroups:info.get(title.id)!.means,fixtures:panel.fixtures.map(foeId),matches:pool.matches});
  for (const [i,l] of league.lines.entries()) {
    // Periodic population exchange adds capacity to successful small nets,
    // while the linear and tied-parameter lines retain their search spaces.
    if (l.name==='wrestler' && league.epoch%6===0) {
      l.target=title;
      const seed=league.epoch%12===0?randomEndgame(title.net,rng):l.raw;
      l.search=new Search(seed,rng.between(.45,.9),rng);
      l.stale=0;
      log('pinned-opponent',{epoch:league.epoch,target:title.id,source:l.champion.id});
      continue;
    }
    if (l.name==='combination' && league.epoch>0 && league.epoch%5===0) {
      const guests=[...league.specialists,...league.lines.map(l=>l.champion)]
        .filter(p=>p.id!==title.id && p.family!==title.family);
      const guest=rng.pick(guests);
      l.search=new Search(randomBlend(title.net,guest.net,rng),rng.between(.5,.95),rng);
      l.stale=0;
      log('combination-restart',{epoch:league.epoch,base:title.id,guest:guest.id});
      continue;
    }
    if (['late-counter','endgame'].includes(l.name) && league.epoch>0 && (league.epoch+i)%6===0) {
      const base=rng.pick([title,title,ranked[1].p]);
      l.search=new Search(randomEndgame(base.net,rng),rng.between(0.45,0.95),rng);
      l.stale=0;
      log('endgame-restart',{epoch:league.epoch,line:l.name,base:base.id});
      continue;
    }
    const transplant = league.epoch>1 && (league.epoch+i*3)%10===0 &&
      ['pursuit','intercept','flank','anchor','reverse','pressure'].includes(l.name);
    if (l.stale>=4 || transplant || l.search.generation>=75) {
      const source = transplant ? rng.pick([title,title,ranked[1].p]) : l.raw;
      let raw = 'id' in source ? source.net : source;
      if (transplant || (l.stale>=4 && raw.pairs>0 && raw.pairs<9 && rng.next()<0.35))
        raw = grow(raw, Math.min(10,Math.max(3,raw.pairs+rng.int(3))),rng);
      l.search = new Search(raw,rng.between(0.20,0.85),rng);
      log('restart',{epoch:league.epoch,line:l.name,source:'id' in source?source.id:l.champion.id,pairs:raw.pairs});
      l.stale=0;
    }
  }
  return {winner:title,score:ranked[0].score,groups:info.get(title.id)!.means};
}

export async function finals(league: League, pool: Pool, rng: Rng, dev: number[],
  holdWarm: Player[], holdRandom: Player[], independent:Player[], level: number, deadline:number,
  log: Log, save: (p:Player)=>void) {
  const lines=league.lines.map(l=>l.champion);
  const all=unique([league.title,...lines,...league.hall.slice(-12),...pickMany(league.hall,12,rng),
    ...perFamily(league.archive,3,rng),...league.openings.slice(0,4),...perFamily(independent,2,rng)]);
  const panel=makePanel([['live',lines],['title',unique([league.title,...pickMany(league.hall,11,rng)])],
    ['past',perFamily(league.archive,2,rng)],['opening',[...pickMany(league.openings,5,rng),...pickMany(league.specialists,8,rng)]],
    ['warm',holdWarm],['random',pickMany(holdRandom,12,rng)],['practice',practice],['independent',independent]],
    dev,Math.max(1,Math.round(3*level)),rng);
  const start=performance.now(),before=pool.matches;
  const rows=await pool.score(all,panel.fixtures);
  const rate=(pool.matches-before)/Math.max(1,performance.now()-start);
  const ranked=all.map((p,i)=>({p,...value(rows[i],panel),vector:rows[i].map(points)})).sort((a,b)=>b.score-a.score);
  save(ranked[0].p);
  log('final-screen',{candidates:ranked.map(r=>({id:r.p.id,score:r.score})),opponents:panel.fixtures.map(foeId),
    pairedSeedsPerOpponent:panel.fixtures[0].seeds.length,matches:pool.matches});
  const short=ranked.slice(0,7);
  // Retain strong players that beat different opponents, so a cluster of
  // near-identical finalists cannot dominate the head-to-head reranking.
  while (short.length<Math.min(15,ranked.length)) {
    const rest=ranked.filter(r=>!short.includes(r));
    const quality=rest.map(r=>{
      const diversity=Math.min(...short.map(s=>r.vector.reduce((v,x,j)=>v+Math.abs(x-s.vector[j]),0)/r.vector.length));
      const newFamily=short.every(s=>s.p.family!==r.p.family);
      return {r,v:r.score + .13*diversity + (newFamily ? .016 : 0)};
    }).sort((a,b)=>b.v-a.v);
    short.push(quality[0].r);
  }
  const top=unique([...short.map(r=>r.p),league.title]);
  const finalPanel=makePanel([['live',lines],['title',unique([league.title,...pickMany(league.hall,15,rng)])],
    ['past',perFamily(league.archive,3,rng)],['opening',[...pickMany(league.openings,7,rng),...pickMany(league.specialists,12,rng)]],
    ['warm',holdWarm],['random',pickMany(holdRandom,18,rng)],['practice',practice],['independent',independent]],
    dev,1,rng);
  const fieldSeeds=Math.max(2,Math.min(60,Math.floor(Math.max(0,deadline-performance.now()-4500)*rate*.45/
    (2*top.length*finalPanel.fixtures.length))));
  for (const f of finalPanel.fixtures) f.seeds=sampleSeeds(rng,dev,fieldSeeds);
  const crossStart=performance.now(),crossBefore=pool.matches;
  const cross=await pool.score(top,finalPanel.fixtures);
  const metrics=top.map((p,i)=>({p,...value(cross[i],finalPanel)}));
  save([...metrics].sort((a,b)=>b.score-a.score)[0].p);
  const crossRate=(pool.matches-crossBefore)/Math.max(1,performance.now()-crossStart);
  const bracketSeeds=Math.max(4,Math.min(300,Math.floor(Math.max(0,deadline-performance.now()-4500)*
    Math.min(crossRate,rate)*.64/(top.length*(top.length-1)))));
  const bracket=sampleSeeds(rng,dev,bracketSeeds);
  const rr=await pool.roundRobin(top,bracket);
  const result=metrics.map((r,i)=>{
    const head=rr[i].reduce((s,x,j)=>s+(j===i?0:points(x)),0)/(top.length-1);
    return {id:r.p.id,family:r.p.family,score:0.62*r.score+0.38*head,head,field:r.score,
      groups:r.means,versusFinalists:rr[i].map(points)};
  }).sort((a,b)=>b.score-a.score);
  const winner=top.find(p=>p.id===result[0].id)!;
  save(winner);
  log('final-selection',{winner:winner.id,ranking:result,bracketOrder:top.map(p=>p.id),
    fieldOpponents:finalPanel.fixtures.map(foeId),fieldPairedSeeds:finalPanel.fixtures[0].seeds.length,
    bracketPairedSeeds:bracket.length,bracketDevelopmentSeeds:bracket,matches:pool.matches});
  return result[0];
}
