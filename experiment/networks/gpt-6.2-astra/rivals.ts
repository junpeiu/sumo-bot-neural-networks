import { randomBurst } from './bursts.ts';
import { randomDense, untie } from './composition.ts';
import { randomConditional } from './conditional.ts';
import { Search } from './evolution.ts';
import { Pool, points, games, type Player, type Fixture, type Record } from './matches.ts';
import { decode, randomSparring, Rng, type Genome } from './network.ts';
import { sampleSeeds } from './openings.ts';
import { material, randomTactic } from './tactics.ts';

type Log=(kind:string,data:object)=>void;
type Rival={best:Player;raw:Genome;search:Search;stale:number};

// A separate population never sees the main league. It supplies independently
// evolved opponents for the closing development tournament.
export class Rivals {
  lines:Rival[]=[];
  history:Player[]=[];
  private serial=0;
  private round=0;
  constructor(private rng:Rng,private training:number[],private anchors:Player[]) {}
  private entry(raw:Genome,family:string):Player {
    return {id:'ind-'+(++this.serial),family:'independent '+family,net:material(raw)};
  }
  private fixtures(foes:(Player|string)[],n:number,paired:boolean):Fixture[] {
    return foes.map(foe=>({foe,seeds:sampleSeeds(this.rng,this.training,n),side:paired?2:this.rng.int(2) as 0|1}));
  }
  async init(pool:Pool,count:number,log:Log) {
    const groups=[
      {name:'dense',draw:()=>randomDense(this.rng)}, {name:'linear',draw:()=>randomSparring(this.rng,this.rng.int(4))},
      {name:'switch',draw:()=>randomConditional(this.rng)}, {name:'pulse',draw:()=>randomBurst(this.rng)},
      {name:'pursuit',draw:()=>randomTactic(this.rng)},
    ];
    const fs=this.fixtures(['Dummy','Charger','Circler','Guardian',...this.anchors.slice(0,4)],2,false);
    for (const group of groups) {
      const raw=Array.from({length:count},group.draw);
      if (group.name==='dense') for (const p of this.anchors.slice(0,3)) raw.push(untie(decode(p.net)));
      const candidates=raw.map(p=>this.entry(p,group.name)), rows=await pool.score(candidates,fs);
      const winner=rows.map((r,i)=>({i,s:r.reduce((v,s)=>v+points(s)+.04*s.shape/games(s),0)}))
        .sort((a,b)=>b.s-a.s)[0].i;
      this.lines.push({best:candidates[winner],raw:raw[winner],search:new Search(raw[winner],.65,this.rng),stale:0});
    }
    log('independent-start',{leaders:this.lines.map(l=>l.best.id),candidatesPerStyle:count});
  }
  async update(pool:Pool,log:Log) {
    this.round++;
    const leaders=this.lines.map(l=>l.best);
    for (const [i,l] of this.lines.entries()) {
      const opponents=[...leaders,...this.rng.shuffle([...this.history]).slice(0,3),this.rng.pick(this.anchors),
        ...this.rng.shuffle(['Charger','Guardian','Circler','Dummy']).slice(0,i%2===0?2:4)];
      const fit=(r:Record[])=>r.reduce((s,x,j)=>{
        const w=i===1 && j>=opponents.length-4?2:i===3 && j===this.round%leaders.length?2:1;
        return s+w*(x.wins+(i===2?.25:.49)*x.draws+.035*x.shape)/games(x);
      },0);
      const fresh:{raw:Genome;p:Player}[]=[];
      for (let gen=0;gen<2;gen++) {
        const pop=l.search.ask(24),actors=pop.map(p=>this.entry(p.net,l.best.family.slice(12)));
        const rows=await pool.score(actors,this.fixtures(opponents,1,false));
        const best=l.search.tell(pop,rows.map(fit));
        fresh.push({raw:pop[best].net,p:actors[best]});
      }
      const mean={...l.search.mean,genes:[...l.search.mean.genes]};
      fresh.push({raw:mean,p:this.entry(mean,l.best.family.slice(12))},{raw:l.raw,p:l.best});
      const test=await pool.score(fresh.map(c=>c.p),this.fixtures(opponents,2,true));
      const next=fresh[test.map((r,k)=>({k,v:fit(r)})).sort((a,b)=>b.v-a.v)[0].k];
      l.stale=next.p.id===l.best.id?l.stale+1:0;
      l.raw=next.raw;l.best=next.p;
      if (l.stale>=6 || l.search.generation>=80) {
        l.search=new Search(l.raw,this.rng.between(.24,.8),this.rng);l.stale=0;
      }
      if (!this.history.some(p=>p.id===l.best.id)) this.history.push(l.best);
    }
    while (this.history.length>160) this.history.splice(this.rng.int(this.history.length-12),1);
    log('independent-league',{round:this.round,leaders:this.lines.map(l=>l.best.id),matches:pool.matches});
  }
  field(depth:number) {
    const out=this.lines.map(l=>l.best);
    for (const family of new Set(out.map(p=>p.family)))
      out.push(...this.rng.shuffle(this.history.filter(p=>p.family===family)).slice(0,depth));
    return [...new Map(out.map(p=>[p.id,p])).values()];
  }
}
