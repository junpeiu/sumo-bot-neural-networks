import { initial, Rng, width, type Genome } from './network.ts';

export type Proposal = { net: Genome; z: Float64Array; y: Float64Array };

// Rank-mu covariance matrix adaptation in coordinates scaled to the current
// network. L is the Cholesky factor of the positive-definite covariance.
export class Search {
  mean: Genome;
  sigma: number;
  generation = 0;
  private n: number;
  private units: number[];
  private cov: Float64Array;
  private L: Float64Array;
  private pc: Float64Array;
  private ps: Float64Array;
  constructor(start: Genome, sigma: number, private rng: Rng) {
    this.mean = { ...start, genes: [...start.genes] };
    this.sigma = sigma;
    const n = this.n = start.genes.length;
    this.units = start.genes.map((v,i) => {
      const output = i >= n - 2 || i % width >= 16;
      return (start.pairs === 0 ? 1.25 : output ? 0.9 : 0.45) + 0.15 * Math.abs(v);
    });
    this.cov = new Float64Array(n*n); this.L = new Float64Array(n*n);
    this.pc = new Float64Array(n); this.ps = new Float64Array(n);
    for (let i = 0; i < n; i++) this.cov[i*n+i] = this.L[i*n+i] = 1;
  }
  ask(count: number): Proposal[] {
    const out: Proposal[] = [], n = this.n;
    for (let k = 0; k < count; k++) {
      const z = new Float64Array(n), y = new Float64Array(n);
      if (k % 2 === 0) {
        for (let i = 0; i < n; i++) z[i] = this.rng.normal();
        for (let i = 0; i < n; i++) {
          let v = 0;
          for (let j = 0; j <= i; j++) v += this.L[i*n+j] * z[j];
          y[i] = v;
        }
      } else {
        for (let i = 0; i < n; i++) { z[i] = -out[k-1].z[i]; y[i] = -out[k-1].y[i]; }
      }
      out.push({ z, y, net: { ...this.mean,
        genes: this.mean.genes.map((v,i) => v + this.sigma * this.units[i] * y[i]) } });
    }
    return out;
  }
  tell(pop: Proposal[], score: number[]) {
    const order = score.map((s,i) => ({i,s})).sort((a,b) => b.s-a.s);
    const mu = Math.floor(pop.length / 3);
    const weights = Array.from({length:mu}, (_,k) => Math.log(mu+0.5)-Math.log(k+1));
    const total = weights.reduce((a,b) => a+b, 0);
    for (let k = 0; k < mu; k++) weights[k] /= total;
    const eff = 1 / weights.reduce((a,b) => a+b*b, 0), n = this.n;
    const cs = (eff+2)/(n+eff+5), cc = (4+eff/n)/(n+4+2*eff/n);
    const c1 = 2/((n+1.3)**2+eff);
    const cmu = Math.min(1-c1,2*(eff-2+1/eff)/((n+2)**2+eff));
    const selected = order.slice(0,mu).map(o => pop[o.i]);
    let norm = 0;
    const meanY = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      let y = 0, z = 0;
      for (let k = 0; k < mu; k++) { y += weights[k]*selected[k].y[i]; z += weights[k]*selected[k].z[i]; }
      meanY[i] = y;
      this.mean.genes[i] += this.sigma*this.units[i]*y;
      this.ps[i] = (1-cs)*this.ps[i] + Math.sqrt(cs*(2-cs)*eff)*z;
      norm += this.ps[i]**2;
    }
    this.generation++;
    const chi = Math.sqrt(n)*(1-1/(4*n)+1/(21*n*n));
    const h = Math.sqrt(norm/(1-(1-cs)**(2*this.generation)))/chi < 1.4+2/(n+1) ? 1 : 0;
    this.sigma = Math.max(0.025, Math.min(2.8,
      this.sigma*Math.exp(cs/(1+cs+2*Math.max(0,Math.sqrt((eff-1)/(n+1))-1))*(Math.sqrt(norm)/chi-1))));
    for (let i = 0; i < n; i++) this.pc[i] = (1-cc)*this.pc[i]+h*Math.sqrt(cc*(2-cc)*eff)*meanY[i];
    const keep = 1-c1-cmu+(1-h)*c1*cc*(2-cc);
    for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++)
      this.cov[i*n+j] = keep*this.cov[i*n+j] + c1*this.pc[i]*this.pc[j];
    for (let k = 0; k < mu; k++) {
      const y = selected[k].y, w = cmu*weights[k];
      for (let i = 0; i < n; i++) {
        const factor = w*y[i];
        for (let j = 0; j <= i; j++) this.cov[i*n+j] += factor*y[j];
      }
    }
    if (this.generation % Math.max(1,Math.floor(0.12/(n*(c1+cmu)))) === 0) {
      for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) {
        let v = this.cov[i*n+j];
        for (let k = 0; k < j; k++) v -= this.L[i*n+k]*this.L[j*n+k];
        this.L[i*n+j] = i === j ? Math.sqrt(Math.max(v,1e-12)) : v/this.L[j*n+j];
      }
    }
    return order[0].i;
  }
}

export function grow(net: Genome, requested: number, rng: Rng): Genome {
  if (net.pairs<0) return {...net,genes:[...net.genes]};
  const pairs = Math.max(requested, net.pairs);
  if (pairs === net.pairs) return { pairs, genes: [...net.genes] };
  const out = initial(pairs, rng), g = out.genes;
  for (let i = 0; i < pairs; i++) for (let j = 16; j < width; j++) g[i*width+j] *= 0.005;
  if (!net.pairs) {
    for (let j = 0; j < 16; j++) g[j] = net.genes[j]/18;
    g[16] = 18; g[17] = 18; g[18] = 0;
    g[pairs*width] = 0; g[pairs*width+1] = net.genes[16];
  } else {
    for (let i = 0; i < net.pairs*width; i++) g[i] = net.genes[i];
    g[pairs*width] = net.genes[net.pairs*width];
    g[pairs*width+1] = net.genes[net.pairs*width+1];
  }
  return out;
}
