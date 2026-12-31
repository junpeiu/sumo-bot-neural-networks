import type { Network } from '../../src/simulation.ts';
import type { Genome, Rng } from './network.ts';

const sig=(x:number)=>(1+Math.tanh(x))/2;
export function randomEndgame(base:Genome,r:Rng):Genome {
  if (base.pairs===-4) return {pairs:-4,base:base.base,genes:[...base.genes]};
  return {pairs:-4,base,genes:Array.from({length:26},()=>r.normal())};
}
// Extend an already learned network with time- and state-dependent motor
// pulses. Distant from the trigger, the paired tanhs cancel. Old motor
// weights stay available while the league searches for ways out of draws.
export function withEndgame(model:Network,raw:Genome):Network {
  const a=raw.genes;
  if (model.layers.length===1) {
    const linear=model.layers[0];
    model={layers:[{weights:linear.weights.map(r=>r.map(v=>v/24)),biases:linear.biases.map(v=>v/24)},
      {weights:[[24,0],[0,24]],biases:[0,0]}]};
  }
  const first=model.layers[0],last=model.layers.at(-1)!,outs:[number,number][]=[];
  function pulse(start:number,length:number,ramp:number,d:number,t:number,range:number,v:number,heading:number) {
    for (const sign of [1,-1]) {
      const row=Array(15).fill(0);
      row[14]=-45/ramp;row[6]=range;row[0]=v;row[12]=heading;
      first.weights.push(row);first.biases.push((45-start-(sign===1?0:length))/ramp);
      outs.push([sign*(d+t)/2,sign*(d-t)/2]);
    }
  }
  const firstTime=7+28*sig(a[0]);
  pulse(firstTime,0.12+2.6*sig(a[1]),0.045+0.23*sig(a[2]),a[3]*12,a[4]*15,a[5]*4,a[6]*2,a[7]*2);
  pulse(firstTime+0.22+3*sig(a[8]),0.13+2.3*sig(a[9]),0.05+0.24*sig(a[10]),
    a[11]*11,a[12]*15,a[13]*4,a[14]*2,a[15]*2);
  pulse(31+12*sig(a[16]),0.12+2.8*sig(a[17]),0.04+0.24*sig(a[18]),
    a[19]*12,a[20]*16,a[21]*4,a[22]*2,a[23]*2);
  // Independent final steering and propulsion changes during the last
  // seconds can sustain pressure after a successful deflection.
  pulse(41.2,4.5,0.25,a[24]*6,a[25]*8,0,0,0);
  let incoming=first.biases.length;
  for (let i=1;i<model.layers.length-1;i++) {
    const layer=model.layers[i];
    for (const row of layer.weights) row.push(...outs.map(()=>0));
    for (let j=0;j<outs.length;j++) {
      const row=Array(incoming).fill(0); row[incoming-outs.length+j]=0.35;
      layer.weights.push(row);layer.biases.push(0);
      outs[j][0]/=Math.tanh(0.35);outs[j][1]/=Math.tanh(0.35);
    }
    incoming=layer.biases.length;
  }
  last.weights[0].push(...outs.map(o=>o[0]));last.weights[1].push(...outs.map(o=>o[1]));
  return model;
}
