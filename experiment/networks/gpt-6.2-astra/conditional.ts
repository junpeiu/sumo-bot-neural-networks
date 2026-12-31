import type { Network } from '../../src/simulation.ts';
import type { Genome, Rng } from './network.ts';

const sig=(x:number)=>(1+Math.tanh(x))/2;
export function randomConditional(r:Rng):Genome {
  return {pairs:-3,genes:Array.from({length:64},()=>r.normal())};
}
// This tied, three-layer family searches continuous switches between an
// opponent-facing motor response, a lateral approach and an inward response.
// Each switch and each motor response is a tanh neuron. Expansion happens
// once, before evaluation. No control flow is exported with the network.
export function conditionalNetwork(raw:Genome):Network {
  const a=raw.genes,rows:number[][]=[],bs:number[]=[];
  function feature(w:{[k:number]:number},b:number) {
    const row=Array(15).fill(0);
    for (const [k,v] of Object.entries(w)) row[Number(k)]=v;
    rows.push(row);bs.push(b);return rows.length-1;
  }
  const rimK=4+14*sig(a[0]);
  const rim=feature({3:-rimK,5:a[1]-1.3,0:a[2],6:a[3]*2,8:a[4],13:a[5]},
    rimK*(0.055+0.32*sig(a[6])));
  const front=feature({8:4+7*sig(a[7]),9:a[8]},a[9]*1.5);
  const inward=feature({5:4+7*sig(a[10]),0:a[11]},a[12]);
  const evade=feature({6:a[13]*9,0:a[14]*2,8:a[15],9:a[16]*2,12:a[17]*3,3:a[18]*2,
    13:a[19]*3,14:a[20]*3},a[21]*2);
  function servo(target:'foe'|'centre',reverse:boolean,angle:number,k:number,damp:number,drive:number,
    lateral:number,spinHead:number,center:number,bias:number) {
    const s=target==='foe'?7:4,c=s+1,ca=Math.cos(angle),sa=Math.sin(angle),dir=reverse?-1:1;
    const motors:number[]=[];
    for (const sign of [-1,1]) {
      const w:{[k:number]:number}={};
      // Express the desired bearing and its lateral offset in local axes.
      w[s]=dir*sign*k*ca/4-drive*sa/4; w[c]=dir*sign*k*sa/4+drive*ca/4;
      w[2]=-sign*k*damp*10/4;
      w[10]=sign*lateral/4; w[11]=sign*spinHead/4;
      w[4]=(w[4]??0)+sign*center/4;
      motors.push(feature(w,(dir*drive*0.80+sign*bias)/4));
    }
    return motors;
  }
  const gain=4+27*sig(a[22]),damp=0.04+0.26*sig(a[23]),drive=2+5*sig(a[24]);
  const aim=a[25]*0.15, sideways=a[26]*7, heading=a[27]*2, cent=a[28]*1.5;
  const pursuit=servo('foe',false,aim,gain,damp,drive,sideways,heading,cent,a[29]);
  const back=servo('foe',true,-aim,4+24*sig(a[30]),0.05+0.27*sig(a[31]),
    2+5*sig(a[32]),a[33]*4,a[34],a[35],a[36]);
  const angle=Math.PI*Math.tanh(a[37]);
  const dodge=servo('foe',false,angle,3+25*sig(a[38]),0.04+0.25*sig(a[39]),1+a[40]*3,
    a[41]*6,a[42]*3,a[43]*5,a[44]*3);
  const home=servo('centre',false,a[45]*0.40,4+24*sig(a[46]),0.04+0.22*sig(a[47]),
    2+5*sig(a[48]),0,0,0,a[49]);
  const retreat=servo('centre',true,a[50]*0.30,4+24*sig(a[51]),0.04+0.22*sig(a[52]),
    2+5*sig(a[53]),0,0,0,a[54]);
  const middle:number[][]=[],mb:number[]=[],left:number[]=[],right:number[]=[];
  const gateStrength=1.2+4.5*sig(a[55]),motorStrength=1.2+2.2*sig(a[56]);
  function branch(motors:number[],conditions:[number,number][],out:number) {
    for (let side=0;side<2;side++) for (const polarity of [1,-1]) {
      const row=new Array(rows.length).fill(0);
      row[motors[side]]=polarity*motorStrength;
      for (const [g,sign] of conditions) row[g]=sign*gateStrength;
      middle.push(row);mb.push(-conditions.length*gateStrength);
      left.push(side===0?out*polarity/2:0);right.push(side===1?out*polarity/2:0);
    }
  }
  branch(pursuit,[[rim,-1],[evade,-1],[front,1]],3+7*sig(a[57]));
  branch(back,[[rim,-1],[evade,-1],[front,-1]],3+7*sig(a[58]));
  branch(dodge,[[rim,-1],[evade,1]],3+7*sig(a[59]));
  branch(home,[[rim,1],[inward,1]],3+7*sig(a[60]));
  branch(retreat,[[rim,1],[inward,-1]],3+7*sig(a[61]));
  return {layers:[{weights:rows,biases:bs},{weights:middle,biases:mb},
    {weights:[left,right],biases:[a[62]+a[63]*0.7,a[62]-a[63]*0.7]}]};
}
