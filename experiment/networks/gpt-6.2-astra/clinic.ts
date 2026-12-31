import { randomBurst } from './bursts.ts';
import { randomConditional } from './conditional.ts';
import { Search } from './evolution.ts';
import { games, points, Pool, type Fixture, type Player, type Record } from './matches.ts';
import { Rng, type Genome } from './network.ts';
import { sampleSeeds } from './openings.ts';
import { material, randomTactic } from './tactics.ts';

type Candidate={raw:Genome;player:Player};
type Log=(kind:string,data:object)=>void;
const profiles=[
  [1,4,0.6,0.2,1,1,1,1], [1,0.8,0.6,4,1,1,1,1],
  [0.5,1,0.6,1,2,3,2,2], [0.5,1.4,1.8,1.4,1,1.4,1.4,1],
  [0.5,1.5,1.5,1.5,1.5,1.5,1.5,1.5],
];
function fitness(row:Record[],profile:number) {
  let value=0,total=0;
  for (let j=0;j<row.length;j++) {
    const r=row[j], w=profiles[profile][j];
    // Reward a knockout strongly enough for a specialist to leave the
    // stationary head-on equilibrium and discover ways to win.
    value+=w*((r.wins+0.23*r.draws)/games(r)+0.032*r.shape/games(r));
    total+=w;
  }
  return value/total;
}
export async function clinic(pool:Pool,rng:Rng,range:number[],teachers:Player[],initial:Candidate[],
  size:number,generations:number,log:Log) {
  let serial=0;
  function entry(raw:Genome):Candidate {
    return {raw,player:{id:'drill-'+(++serial),family:'knockout search',net:material(raw)}};
  }
  const target=['Dummy','Charger','Circler','Guardian',...teachers.slice(0,4)];
  function panel(n:number,both:boolean):Fixture[] {
    return target.map(foe=>({foe,seeds:sampleSeeds(rng,range,n),side:both?2:rng.int(2) as 0|1}));
  }
  const drawn=Array.from({length:size},(_,i)=>entry(i%4===0?randomConditional(rng):
    i%4===1?randomTactic(rng):randomBurst(rng)));
  drawn.push(...initial);
  const initialRows=await pool.score(drawn.map(p=>p.player),panel(1,false));
  const short=new Map<string,Candidate>();
  for (let k=0;k<profiles.length;k++) {
    const ranked=drawn.map((p,i)=>({p,s:fitness(initialRows[i],k)}))
      .filter(x=>k!==4 || x.p.raw.pairs===-3).sort((a,b)=>b.s-a.s);
    for (const {p} of ranked.slice(0,32)) short.set(p.player.id,p);
  }
  const list=[...short.values()], scores=await pool.score(list.map(p=>p.player),panel(4,true));
  const used=new Set<string>();
  const line=profiles.map((_,k)=>{
    const ranked=list.map((p,i)=>({p,s:fitness(scores[i],k)})).sort((a,b)=>b.s-a.s);
    const start=ranked.find(x=>!used.has(x.p.player.id) && (k!==4 || x.p.raw.pairs===-3))!.p;
    used.add(start.player.id);
    return {inc:start,search:new Search(start.raw,0.60,rng),fresh:[] as Candidate[],stale:0};
  });
  const archive:Player[]=[];
  for (let it=0;it<generations;it++) {
    for (const [k,l] of line.entries()) {
      const pop=l.search.ask(24), candidates=pop.map(x=>entry(x.net));
      const row=await pool.score(candidates.map(p=>p.player),panel(1,it%3===0));
      const best=l.search.tell(pop,row.map(r=>fitness(r,k)));
      l.fresh.push(candidates[best]);
      if ((it+1)%5===0 || it+1===generations) {
        const choices=[l.inc,...l.fresh,entry({...l.search.mean,genes:[...l.search.mean.genes]})];
        const check=await pool.score(choices.map(p=>p.player),panel(5,true));
        const rated=check.map((r,i)=>({p:choices[i],v:fitness(r,k),record:r.map(points)})).sort((a,b)=>b.v-a.v);
        const chosen=rated[0];
        l.stale=chosen.p.player.id===l.inc.player.id?l.stale+1:0;
        l.inc=chosen.p; l.fresh=[];
        if (l.stale>=3) { l.search=new Search(l.inc.raw,rng.between(0.20,0.65),rng); l.stale=0; }
        if ((it+1)%15===0) archive.push(l.inc.player);
        log('knockout-search',{profile:k,generation:it+1,id:l.inc.player.id,fitness:chosen.v,points:chosen.record});
      }
    }
  }
  return {lines:line.map(l=>l.inc),archive};
}
