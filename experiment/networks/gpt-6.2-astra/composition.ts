import type { Network } from '../../src/simulation.ts';
import type { Genome, Rng } from './network.ts';

// Untied weights let an independently trained opponent learn different
// steering responses on the two sides of the ring.
export function untie(model:Network):Genome {
  return {pairs:-5,shape:model.layers.map(l=>l.biases.length),
    genes:model.layers.flatMap(l=>l.weights.flatMap((w,i)=>[...w,l.biases[i]]))};
}
export function dense(raw:Genome):Network {
  let input=15,k=0;
  return {layers:raw.shape!.map(n=>{
    const weights:number[][]=[],biases:number[]=[];
    for (let i=0;i<n;i++) {weights.push(raw.genes.slice(k,k+input));k+=input;biases.push(raw.genes[k++]);}
    input=n;return {weights,biases};
  })};
}
export function randomDense(r:Rng):Genome {
  const shape=r.next()<0.5?[7,2]:[6,4,2],genes:number[]=[];
  let input=15;
  for (const n of shape) {
    for (let i=0;i<n;i++) for (let j=0;j<=input;j++) genes.push(r.normal()*(n===2?2.5:1.1));
    input=n;
  }
  return {pairs:-5,genes,shape};
}
export function randomBlend(base:Genome,guest:Genome,r:Rng):Genome {
  // Reuse simple parents when a previous composite wins the league.
  while (base.pairs===-6 || (base.pairs===-4 && base.base?.pairs===-6)) base=base.base!;
  while (guest.pairs===-6 || (guest.pairs===-4 && guest.base?.pairs===-6)) guest=guest.base!;
  return {pairs:-6,base,guest,genes:Array.from({length:54},()=>r.normal())};
}

// Place both experts and a three-unit gate in parallel dense blocks. Each
// pair of opposite tanh units in the penultimate layer passes a motor
// signal when its gate is active. Everything expands to weights and biases.
export function blend(A:Network,B:Network,raw:Genome):Network {
  const a=raw.genes,logs=16,models=[A,B];
  const goal=Math.max(...models.map(m=>m.layers.length));
  const finalScale=models.map(m=>Math.tanh(0.4)**(m.layers.length-goal));
  // Bound wheel logits before mixing. A shorter expert uses near-linear
  // identity layers, with input scale restored in the subsequent layer.
  for (const m of models) {
    const last=m.layers.at(-1)!;
    last.weights=last.weights.map(r=>r.map(v=>v/logs));last.biases=last.biases.map(v=>v/logs);
    while (m.layers.length<goal) m.layers.push({weights:[[0.4,0],[0,0.4]],biases:[0,0]});
  }
  const layers:Network['layers']=[];
  let aWidth=15,bWidth=15,gateWidth=3;
  for (let i=0;i<goal;i++) {
    const la=A.layers[i],lb=B.layers[i],weights:number[][]=[],biases:number[]=[];
    const input=i===0?15:aWidth+bWidth+gateWidth;
    for (const [k,l] of [la,lb].entries()) for (let j=0;j<l.biases.length;j++) {
      const row=new Array(input).fill(0),offset=i===0 || k===0?0:aWidth;
      for (let t=0;t<l.weights[j].length;t++) row[offset+t]=l.weights[j][t];
      weights.push(row);biases.push(l.biases[j]);
    }
    if (i===0) {
      for (let u=0;u<3;u++) {
        const w=a.slice(u*16,u*16+15);
        // Higher gain on time and range gives the optimiser access to
        // opening, contact and endgame transitions.
        w[2]*=3;w[6]*=5;w[7]*=2;w[10]*=3;w[14]*=4;
        weights.push(w);biases.push(a[u*16+15]);
      }
      gateWidth=3;
    } else {
      const row=new Array(input).fill(0),offset=aWidth+bWidth;
      if (i===1) {
        for (let u=0;u<3;u++) row[offset+u]=a[48+u]*3;
        biases.push(a[51]*2);
      } else {row[offset]=2.6;biases.push(0);}
      weights.push(row);gateWidth=1;
    }
    layers.push({weights,biases});aWidth=la.biases.length;bWidth=lb.biases.length;
  }
  const next:number[][]=[],bs:number[]=[],lOut:number[]=[],rOut:number[]=[];
  const gateStrength=2.5+2*(1+Math.tanh(a[52])),amplify=1+0.45*Math.tanh(a[53]);
  for (let k=0;k<2;k++) for (let side=0;side<2;side++) for (const polarity of [1,-1]) {
    const row=new Array(4+gateWidth).fill(0);
    row[2*k+side]=polarity*finalScale[k];
    if (gateWidth===1) row[4]=gateStrength*(k===0?1:-1);
    else for (let u=0;u<3;u++) row[4+u]=gateStrength*(k===0?1:-1)*a[48+u];
    next.push(row);bs.push(-gateStrength+(gateWidth===3?(k===0?1:-1)*a[51]:0));
    const coeff=logs*amplify*polarity/2;
    lOut.push(side===0?coeff:0);rOut.push(side===1?coeff:0);
  }
  layers.push({weights:next,biases:bs},{weights:[lOut,rOut],biases:[0,0]});
  return {layers};
}
