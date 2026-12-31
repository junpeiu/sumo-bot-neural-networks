import {pathToFileURL} from 'node:url';
import {FastSim,H,BLOCK,DIM,ODD,clip,teacher,policy,random,gaussian,initial,model,match,POLICIES,Simulation,networkPolicy} from './core.ts';
import {writeFileSync} from 'node:fs';
export type Dataset={x:Float64Array,y:Float64Array,n:number};
export function samples(n:number,seed:number,variant=0):Dataset{
 const r=random(seed),x=new Float64Array(n*15),y=new Float64Array(n*2);
 for(let k=0;k<n;k++){
  const s=new FastSim(seed+k);s.tick=Math.floor(r()*2700);s.radius=5-3.25*clip((s.tick/60-30)/15,0,1);
  for(let i=0;i<2;i++){const a=r()*Math.PI*2,rad=Math.sqrt(r())*s.radius*.99;s.x[i]=Math.cos(a)*rad;s.y[i]=Math.sin(a)*rad;s.a[i]=r()*Math.PI*2;const f=(r()-.22)*6,l=gaussian(r)*.65;s.vx[i]=Math.cos(s.a[i])*f-Math.sin(s.a[i])*l;s.vy[i]=Math.sin(s.a[i])*f+Math.cos(s.a[i])*l;s.w[i]=gaussian(r)*3;}
  if(k%3===0){const a=r()*Math.PI*2,d=.86+r()*1.3;s.x[1]=s.x[0]+Math.cos(a)*d;s.y[1]=s.y[0]+Math.sin(a)*d;}
  const o=s.observe(0),t=teacher(o,variant);x.set(o,k*15);y[k*2]=t[0]*.98;y[k*2+1]=t[1]*.98;
 }
 return{x,y,n};
}
export function imitate(p:Float64Array,data:Dataset,updates:number,seed:number,rate=.003,onProgress?:(n:number,loss:number)=>void){
 const r=random(seed),m=new Float64Array(DIM),v=new Float64Array(DIM),g=new Float64Array(DIM),za=new Float64Array(H),zc=new Float64Array(H),odd=Array.from({length:15},(_,i)=>ODD.has(i));let mean=0;
 for(let step=1;step<=updates;step++){
  g.fill(0);let loss=0;
  for(let batch=0;batch<64;batch++){
   const k=Math.floor(r()*data.n),ix=k*15;let drive=p[DIM-1],turn=0;
   for(let h=0;h<H;h++){const b=h*BLOCK;let e=p[b+15],s=0;for(let i=0;i<15;i++){if(odd[i])s+=p[b+i]*data.x[ix+i];else e+=p[b+i]*data.x[ix+i];}const a=Math.tanh(e+s),c=Math.tanh(e-s);za[h]=a;zc[h]=c;drive+=p[b+16]*(a+c);turn+=p[b+17]*(a-c);}
   const l=Math.tanh(drive+turn),rr=Math.tanh(drive-turn),el=l-data.y[k*2],er=rr-data.y[k*2+1],dl=el*(1-l*l),dr=er*(1-rr*rr);loss+=el*el+er*er;g[DIM-1]+=dl+dr;
   for(let h=0;h<H;h++){const b=h*BLOCK,a=za[h],c=zc[h];g[b+16]+=(dl+dr)*(a+c);g[b+17]+=(dl-dr)*(a-c);const da=((dl+dr)*p[b+16]+(dl-dr)*p[b+17])*(1-a*a),dc=((dl+dr)*p[b+16]-(dl-dr)*p[b+17])*(1-c*c);for(let i=0;i<15;i++)g[b+i]+=(odd[i]?da-dc:da+dc)*data.x[ix+i];g[b+15]+=da+dc;}
  }
  const lr=rate*(.25+.75*(1-step/updates)),b1=1-Math.pow(.9,step),b2=1-Math.pow(.999,step);
  for(let i=0;i<DIM;i++){const grad=g[i]/64;m[i]=.9*m[i]+.1*grad;v[i]=.999*v[i]+.001*grad*grad;p[i]-=lr*(m[i]/b1)/(Math.sqrt(v[i]/b2)+1e-8);}
  mean=.99*mean+.01*loss/128;if(step%1000===0)onProgress?.(step,mean);
 }
 return mean;
}
export function evaluate(p:ArrayLike<number>,base:number,n:number){const a=policy(p),out:Record<string,unknown>={};for(const [name,b]of Object.entries(POLICIES)){let w=0,d=0,l=0,t=0;for(let k=0;k<n;k++)for(let side=0;side<2;side++){const m=match(base+k,a,b,side);if(m.outcome>0)w++;else if(m.outcome<0)l++;else d++;t+=m.ticks;}out[name]={w,d,l,points:(w+.5*d)/(2*n),seconds:t/(120*n)};}return out;}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href&&process.argv[2]==='trial'){
 const start=Date.now(),p=initial(random(760000123));const data=samples(40000,760000456);console.log('samples',Date.now()-start);imitate(p,data,Number(process.argv[3]??12000),760000789,.004,(step,loss)=>console.log({step,loss,seconds:(Date.now()-start)/1000}));writeFileSync(new URL('./trial-params.json',import.meta.url),JSON.stringify([...p]));console.log('trial',JSON.stringify(evaluate(p,2460000000,30)));console.log({seconds:(Date.now()-start)/1000});
}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href&&process.argv[2]==='verify'){
 const p=initial(random(760000321)),a=policy(p),b=networkPolicy(model(p));let maxOutput=0,maxState=0;
 for(let seed=760000000;seed<760000010;seed++){const s=new Simulation(seed),f=new FastSim(seed);for(let t=0;t<2700&&!s.done;t++){for(let i=0;i<2;i++){const o=s.observe(i),aa=a(o),bb=b(o);maxOutput=Math.max(maxOutput,Math.abs(aa[0]-bb[0]),Math.abs(aa[1]-bb[1]));}s.step([POLICIES.Charger,POLICIES.Guardian]);f.step([POLICIES.Charger,POLICIES.Guardian]);for(let i=0;i<2;i++)maxState=Math.max(maxState,Math.abs(s.bots[i].x-f.x[i]),Math.abs(s.bots[i].y-f.y[i]));if(s.done!==f.done||s.winner!==f.winner)throw Error('Physics outcome mismatch');}}
 console.log({maxOutput,maxState});if(maxOutput>1e-12||maxState>1e-7)throw Error('Parity check failed');
 const start=Date.now(),pi=policy(p);for(let k=0;k<100;k++)match(760000000+k,pi,POLICIES.Charger);console.log({matchesPerSecond:100000/(Date.now()-start)});
}
