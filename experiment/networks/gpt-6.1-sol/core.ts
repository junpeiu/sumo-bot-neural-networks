import { random, Simulation, POLICIES, networkPolicy, type Network } from '../../src/simulation.ts';
export { random, Simulation, POLICIES, networkPolicy };
export type { Network };
export const ODD = new Set([1,2,4,7,10,11]);
export const H=20, BLOCK=18, DIM=H*BLOCK+1;
export const clip=(x:number,l=-1,h=1)=>Math.max(l,Math.min(h,x));
export type Controller=(o:readonly number[])=>readonly number[];
export function gaussian(r:()=>number){return Math.sqrt(-2*Math.log(Math.max(1e-15,r())))*Math.cos(2*Math.PI*r());}
export function initial(r:()=>number):Float64Array {
 const p=new Float64Array(DIM);
 for(let h=0;h<H;h++){const b=h*BLOCK;for(let i=0;i<15;i++)p[b+i]=gaussian(r)*.4;p[b+15]=gaussian(r)*.25;p[b+16]=gaussian(r)*.08;p[b+17]=gaussian(r)*.08;}
 return p;
}
export function model(p:ArrayLike<number>):Network {
 const weights:number[][]=[],biases:number[]=[],left:number[]=[],right:number[]=[];
 for(let h=0;h<H;h++){const b=h*BLOCK,row=Array.from({length:15},(_,i)=>p[b+i]);weights.push(row,row.map((v,i)=>ODD.has(i)?-v:v));biases.push(p[b+15],p[b+15]);const d=p[b+16],t=p[b+17];left.push(d+t,d-t);right.push(d-t,d+t);}
 return {layers:[{weights,biases},{weights:[left,right],biases:[p[DIM-1],p[DIM-1]]}]};
}
export function policy(p:ArrayLike<number>):Controller {
 return o=>{let drive=p[DIM-1],turn=0;for(let h=0;h<H;h++){const b=h*BLOCK;const e=p[b+15]+p[b]*o[0]+p[b+3]*o[3]+p[b+5]*o[5]+p[b+6]*o[6]+p[b+8]*o[8]+p[b+9]*o[9]+p[b+12]*o[12]+p[b+13]*o[13]+p[b+14]*o[14],s=p[b+1]*o[1]+p[b+2]*o[2]+p[b+4]*o[4]+p[b+7]*o[7]+p[b+10]*o[10]+p[b+11]*o[11];const a=Math.tanh(e+s),c=Math.tanh(e-s);drive+=p[b+16]*(a+c);turn+=p[b+17]*(a-c);}return [Math.tanh(drive+turn),Math.tanh(drive-turn)];};
}
// Algebraically equivalent two-robot implementation of src/simulation.ts.
// Training uses the same 60 Hz ticks, four substeps, decision timing and exit rules.
export class FastSim {
 tick=0; radius=5;done=false;winner:number|null=null;
 x=new Float64Array(2);y=new Float64Array(2);vx=new Float64Array(2);vy=new Float64Array(2);a=new Float64Array(2);w=new Float64Array(2);left=new Float64Array(2);right=new Float64Array(2);
 constructor(seed:number){const r=random(seed);for(let i=0;i<2;i++){const a=Math.PI+i*Math.PI;this.x[i]=Math.cos(a)*3.2+(r()-.5)*.16;this.y[i]=Math.sin(a)*3.2+(r()-.5)*.16;this.a[i]=a+Math.PI+(r()-.5)*.18;}}
 observe(i:number){const j=1-i,c=Math.cos(this.a[i]),s=Math.sin(this.a[i]),d=Math.hypot(this.x[i],this.y[i]),dx=this.x[j]-this.x[i],dy=this.y[j]-this.y[i],dist=Math.hypot(dx,dy),vxx=this.vx[j]-this.vx[i],vyy=this.vy[j]-this.vy[i];
 return [clip((this.vx[i]*c+this.vy[i]*s)/5),clip((-this.vx[i]*s+this.vy[i]*c)/5),clip(this.w[i]/10),clip((this.radius-d)/5),d>1e-9?clip((this.x[i]*s-this.y[i]*c)/d):0,d>1e-9?clip((-this.x[i]*c-this.y[i]*s)/d):0,clip(dist/10),clip((dy*c-dx*s)/dist),clip((dx*c+dy*s)/dist),clip((vxx*c+vyy*s)/10),clip((-vxx*s+vyy*c)/10),Math.sin(this.a[j]-this.a[i]),Math.cos(this.a[j]-this.a[i]),this.radius/5,1-this.tick/2700];
 }
 step(ps:Controller[]){if(this.done)return;if(this.tick%3===0)for(let i=0;i<2;i++){const v=ps[i](this.observe(i));this.left[i]=clip(v[0]);this.right[i]=clip(v[1]);}
 const dt=1/240,inertia=.5*.43**2;
 for(let sub=0;sub<4;sub++){
  for(let i=0;i<2;i++){const c=Math.cos(this.a[i]),s=Math.sin(this.a[i]),f=this.vx[i]*c+this.vy[i]*s,l=-this.vx[i]*s+this.vy[i]*c,force=(this.left[i]+this.right[i])*6;this.vx[i]+=(c*(force-2.4*f)+s*9*l)*dt;this.vy[i]+=(s*(force-2.4*f)-c*9*l)*dt;this.w[i]+=((this.right[i]-this.left[i])*6*.64/2/inertia-2.5*this.w[i])*dt;this.x[i]+=this.vx[i]*dt;this.y[i]+=this.vy[i]*dt;this.a[i]+=this.w[i]*dt;}
  const dx=this.x[1]-this.x[0],dy=this.y[1]-this.y[0],d=Math.hypot(dx,dy);if(d<.86){const nx=d>1e-9?dx/d:1,ny=d>1e-9?dy/d:0,correction=(.86-d)/2;this.x[0]-=nx*correction;this.y[0]-=ny*correction;this.x[1]+=nx*correction;this.y[1]+=ny*correction;const rel=(this.vx[1]-this.vx[0])*nx+(this.vy[1]-this.vy[0])*ny;if(rel<0){const impulse=-rel*1.05/2;this.vx[0]-=nx*impulse;this.vy[0]-=ny*impulse;this.vx[1]+=nx*impulse;this.vy[1]+=ny*impulse;const tangent=(this.vx[1]-this.vx[0])*-ny+(this.vy[1]-this.vy[0])*nx-(this.w[0]+this.w[1])*.43;const jt=clip(-tangent/(2+2*.43**2/inertia),-.25*impulse,.25*impulse);this.vx[0]+=ny*jt;this.vy[0]-=nx*jt;this.vx[1]-=ny*jt;this.vy[1]+=nx*jt;this.w[0]-=.43*jt/inertia;this.w[1]-=.43*jt/inertia;}}
 }
 this.tick++;this.radius=5-3.25*clip((this.tick/60-30)/15,0,1);const out0=Math.hypot(this.x[0],this.y[0])>this.radius,out1=Math.hypot(this.x[1],this.y[1])>this.radius;if(out0||out1){this.done=true;this.winner=out0===out1?null:out0?1:0;}else if(this.tick>=2700)this.done=true;
 }
}
export function match(seed:number,pa:Controller,pb:Controller,side=0){const s=new FastSim(seed),ps=side?[pb,pa]:[pa,pb];let proximity=0,centre=0,n=0;while(!s.done){s.step(ps);if(s.tick%30===0){proximity+=Math.exp(-Math.hypot(s.x[0]-s.x[1],s.y[0]-s.y[1]));centre+=(Math.hypot(s.x[1-side],s.y[1-side])-Math.hypot(s.x[side],s.y[side]))/s.radius;n++;}}const outcome=s.winner===null?0:s.winner===side?1:-1;const radial=(Math.hypot(s.x[1-side],s.y[1-side])-Math.hypot(s.x[side],s.y[side]))/s.radius;return {outcome,ticks:s.tick,score:outcome+.06*clip(radial)+.015*(centre/Math.max(n,1))+.006*proximity/Math.max(n,1)};}
export function teacher(o:readonly number[],variant=0):readonly number[]{
 const speed=o[0]*5,spin=o[2]*10,edge=o[3]*5,cs=o[4],cc=o[5],dist=o[6]*10,os=o[7],oc=o[8];
 // Pursuit anticipates lateral relative motion; edge recovery accounts for stopping distance.
 let tx=oc*dist+o[9]*10*.12,ty=os*dist+o[10]*10*.12;
 const outward=Math.max(0,-speed*cc),margin=.42+.14*outward+.035*outward*outward;
 const danger=clip((margin+.65-edge)/.85,0,1);
 const gain=danger*(dist<1.15?.65:1);
 const inv=1/Math.max(.5,Math.hypot(tx,ty));tx=tx*inv*(1-gain)+cc*gain;ty=ty*inv*(1-gain)+cs*gain;
 // Mild inward bias makes contact from the safer side of the ring.
 if(variant){tx+=variant*cc*.12;ty+=variant*cs*.12;}
 const angle=Math.atan2(ty,tx),turn=clip(1.65*angle-.15*spin),drive=clip(1.7*Math.max(0,Math.cos(angle))-.22*Math.max(0,speed-3.4),0,1);
 return [clip(drive-turn),clip(drive+turn)];
}
