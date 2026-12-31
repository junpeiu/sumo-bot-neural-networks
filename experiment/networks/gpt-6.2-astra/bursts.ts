import { Rng, scale, width, type Genome } from './network.ts';

const sig=(x:number)=>(1+Math.tanh(x))/2;
export function randomBurst(r:Rng):Genome {
  const g=Array.from({length:55},()=>r.normal());
  // Include starts with a nearly uninterrupted approach and others that
  // commit immediately to a lateral or braking manoeuvre.
  if (r.next()<0.35) for (const i of [27,28,34,35]) g[i]*=0.08;
  return {pairs:-2,genes:g};
}
export function burstNetwork(raw:Genome):Genome {
  const a=raw.genes,pairs=11,g=new Array(pairs*width+2).fill(0);
  function unit(i:number,w:{[k:number]:number},b:number,d:number,t:number,c:number) {
    const k=i*width;
    for (const [j,v] of Object.entries(w)) g[k+Number(j)]=v/scale[Number(j)];
    g[k+15]=b; g[k+16]=d; g[k+17]=t; g[k+18]=c;
  }
  const speed=5+32*sig(a[0]),kd=0.04+0.22*sig(a[1]),m=30;
  unit(0,{0:a[2]/m,1:a[3]*6/m,2:10*kd*speed/m,4:a[4]*1.7/m,5:a[5]/m,
    6:a[6]*2/m,7:-speed/m,8:(2.8+a[7]*2)/m,9:a[8]/m,
    10:a[9]*7/m,11:a[10]*2/m,12:a[11]/m},(3+a[12]*2)/m,m,m,0);
  // Brake or steer off the outer rim according to heading and own speed.
  unit(1,{3:-10,5:-2+a[13],0:1+a[14]},1.5+a[15],a[16]*2,0,a[17]*2);
  unit(2,{3:-5,4:2.2,5:-1.8,7:a[18]},0.8,0,a[19]*5,0);
  unit(3,{6:-35,0:-2+a[20],8:1},2.9+a[21],a[22]*2,0,a[23]*3);
  function pulse(i:number,start:number,length:number,ramp:number,drive:number,turn:number,dist:number,velocity:number) {
    // Time remaining is one of the 15 legal sensors. Each pulse is the
    // difference of two ordinary tanh activations with trainable offsets.
    const w={14:-45/ramp,6:dist,0:velocity};
    unit(i,w,(45-start)/ramp,drive/2,0,turn/2);
    unit(i+1,w,(45-start-length)/ramp,-drive/2,0,-turn/2);
  }
  pulse(4,0.02+0.93*sig(a[24]),0.12+0.96*sig(a[25]),0.045+0.12*sig(a[26]),
    a[27]*7,a[28]*10,a[29]*3,a[30]);
  pulse(6,0.75+1.85*sig(a[31]),0.12+1.45*sig(a[32]),0.05+0.13*sig(a[33]),
    a[34]*8,a[35]*11,a[36]*3,a[37]);
  pulse(8,25+17*sig(a[38]),0.16+2.7*sig(a[39]),0.05+0.28*sig(a[40]),
    a[41]*10,a[42]*14,a[43]*5,a[44]*2);
  // Relative heading, range, spin and cross-track velocity control the
  // direction of the contact correction.
  unit(10,{7:a[45]*4,2:a[46]*3,11:a[47]*3,10:a[48]*4,6:a[49]*4,12:a[50]},
    a[51],a[52]*2,a[53]*5,a[54]*2);
  return {pairs,genes:g};
}
