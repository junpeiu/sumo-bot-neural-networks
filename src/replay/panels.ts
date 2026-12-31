// one panel per network: the network firing, and the inputs pushing the wheels right now
import { attribution, Bout, type Side } from './engine';
import { drawBrain, inputNames, neuronAt, stepNeuron, type Neuron } from './brain';
import { esc } from '../data';
import { SCRIPT_COLOR } from './side';

// one line of the "pushing the wheels" list
const push = (wheel: string, v: number) =>
  Math.abs(v) < 0.005
    ? `<b>${wheel} 0.00</b>`
    : `<b class="${v > 0 ? 'pos' : 'neg'}">${wheel} ${v > 0 ? '+' : ''}${v.toFixed(2)}</b>`;
export const pushRow = (r: { name: string; left: number; right: number }) =>
  `<li><span>${esc(r.name)}</span>${push('L', r.left)}${push('R', r.right)}</li>`;

export const PUSH_NOTE =
  '<p class="push-note">The power of the wheel now, minus its power without that input.</p>';

const layerSizes = (net: any) =>
  [net.layers[0].weights[0].length, ...net.layers.map((l: any) => l.biases.length)].join('-');

// keep the room the panels will need, so the page does not move when they arrive
export function holdRoom(host: HTMLElement, shapes: string[]) {
  if (host.childElementCount) return;
  // 36 inputs need a taller drawing. a practice bot has no network, only a line of text
  const each = shapes.map((s) => (!s ? 86 : parseInt(s, 10) > 20 ? 634 : 514)),
    sum = each.reduce((a, b) => a + b, 0),
    phone = shapes.reduce((n, s) => n + (s ? 99 : 22), 0); // names take two lines there
  host.style.setProperty('--row', `${Math.max(...each) + 1}px`);
  host.style.setProperty('--column', `${sum + 1}px`);
  host.style.setProperty('--phone', `${sum + phone + 1}px`);
}

// a network whose neurons can be switched off. works on a copy, so the original stays whole
function surgery(side: Side) {
  const whole = side.net,
    net = structuredClone(whole),
    off = new Set<Neuron>();
  side.net = net;
  const apply = () => {
    net.layers.forEach((l: any, k: number) => {
      const from = whole.layers[k];
      l.weights.forEach((row: number[], o: number) => {
        const dead = off.has(`${k + 1}:${o}`); // no input and no bias: it always answers 0
        l.biases[o] = dead ? 0 : from.biases[o];
        for (let j = 0; j < row.length; j++)
          row[j] = dead || (k === 0 && off.has(`0:${j}`)) ? 0 : from.weights[o][j];
      });
    });
  };
  return {
    off,
    toggle(n: Neuron) {
      if (!off.delete(n)) off.add(n);
      apply();
    },
    clear() {
      off.clear();
      apply();
    },
    // some more hidden neurons, picked at random
    random(count: number) {
      const left: Neuron[] = [];
      whole.layers.slice(0, -1).forEach((l: any, k: number) =>
        l.biases.forEach((_: number, o: number) => {
          const n: Neuron = `${k + 1}:${o}`;
          if (!off.has(n)) left.push(n);
        }),
      );
      for (let i = 0; i < count && left.length; i++)
        off.add(left.splice(Math.floor(Math.random() * left.length), 1)[0]);
      apply();
    },
  };
}

// cut: let the visitor switch neurons off
export function brainPanels(host: HTMLElement, sides: Side[], cut = false) {
  host.innerHTML = sides
    .map((s, i) =>
      s.net
        ? `<section class="brain" data-slot="${i}"><h3><i style="background:${esc(s.color)}"></i>${esc(s.name)}<span>${layerSizes(s.net)}</span></h3><canvas class="brain-canvas" style="height:${s.net.layers[0].weights[0].length > 20 ? 420 : 300}px"${cut ? ` tabindex="0" role="application" aria-label="The network of ${esc(s.name)}. Move between neurons with the arrow keys and press Enter to switch one off or on."` : ` role="img" aria-label="The network of ${esc(s.name)}, with its active connections lit up"`}></canvas>${cut ? '<p class="cut-bar"><span class="cut-say" role="status"></span><button type="button" class="link js-cut">Switch off 5 at random</button><button type="button" class="link js-heal" hidden>All back on</button></p>' : ''}<p class="push-title">Pushing the wheels right now</p><ol class="push"></ol>${PUSH_NOTE}</section>`
        : `<section class="brain scripted"><h3><i style="background:${esc(s.color || SCRIPT_COLOR)}"></i>${esc(s.name)}</h3><p>A hand-written practice bot. It follows a fixed rule, so there is no network to show.</p></section>`,
    )
    .join('');
  const panels = [...host.querySelectorAll<HTMLElement>('.brain[data-slot]')].map((el) => {
    const slot = +el.dataset.slot!,
      canvas = el.querySelector('canvas')!,
      op = cut ? surgery(sides[slot]) : null,
      state = { under: null as Neuron | null };
    if (op) {
      const layers = sides[slot].net.layers,
        inputs = inputNames(layers[0].weights[0].length);
      const title = (n: Neuron) => {
        const [c, i] = n.split(':').map(Number);
        return c === 0
          ? inputs[i]
          : c === layers.length
            ? ['Left wheel', 'Right wheel'][i]
            : `Layer ${c}, neuron ${i + 1}`;
      };
      const say = () => {
        const n = op.off.size;
        el.querySelector('.cut-say')!.textContent = n
          ? `${n} switched off.`
          : 'Select any neuron to switch it off.';
        el.querySelector<HTMLElement>('.js-heal')!.hidden = !n;
      };
      const at = (e: MouseEvent) => {
        const r = canvas.getBoundingClientRect();
        return neuronAt(canvas, sides[slot].net, e.clientX - r.left, e.clientY - r.top);
      };
      canvas.addEventListener('pointermove', (e) => {
        state.under = e.pointerType === 'mouse' ? at(e) : null;
        canvas.style.cursor = state.under ? 'pointer' : '';
      });
      canvas.addEventListener('pointerleave', () => (state.under = null));
      canvas.addEventListener('click', (e) => {
        const n = at(e);
        if (!n) return;
        op.toggle(n);
        say();
      });
      canvas.addEventListener('focus', () => {
        if (canvas.matches(':focus-visible')) state.under ??= '1:0';
      });
      canvas.addEventListener('blur', () => (state.under = null));
      canvas.addEventListener('keydown', (e) => {
        if (e.altKey || e.ctrlKey || e.metaKey) return;
        const next = stepNeuron(sides[slot].net, state.under ?? '1:0', e.key);
        if (next) state.under = next;
        else if ((e.key === 'Enter' || e.key === ' ') && state.under) {
          op.toggle(state.under);
          say();
        } else return;
        e.preventDefault();
        el.querySelector('.cut-say')!.textContent =
          `${title(state.under!)}: ${op.off.has(state.under!) ? 'off' : 'on'}. ${op.off.size} switched off.`;
      });
      el.querySelector('.js-cut')!.addEventListener('click', () => {
        op.random(5);
        say();
      });
      el.querySelector('.js-heal')!.addEventListener('click', () => {
        op.clear();
        say();
        el.querySelector<HTMLElement>('.js-cut')!.focus();
      });
      say();
    }
    return {
      slot,
      canvas,
      op,
      state,
      drawn: undefined as unknown,
      stale: true, // the list has not caught up with the drawing
      look: '',
      list: el.querySelector('.push')!,
      names: inputNames(sides[slot].net.layers[0].weights[0].length),
    };
  });
  let since = 1;
  // before the first decision: what the networks make of the starting positions
  let first: { of: unknown; cuts: string; traces: Bout['traces'] } | null = null;
  const opening = (bout: Bout) => {
    const cuts = panels.map((p) => [...(p.op?.off ?? [])]).join('|');
    if (first?.of !== bout || first.cuts !== cuts) {
      const b = new Bout(bout.sides, bout.seed);
      b.seek(1);
      first = { of: bout, cuts, traces: b.traces };
    }
    return first.traces;
  };
  return {
    // how many neurons of this side are off
    cuts: (slot: number) => panels.find((p) => p.slot === slot)?.op?.off.size ?? 0,
    // call every frame. the lists change a few times a second so they can be read
    update(bout: Pick<Bout, 'sides' | 'traces'>, dt: number) {
      since += dt;
      const refresh = since > 0.18;
      if (refresh) since = 0;
      const traces =
        bout instanceof Bout && panels.length && !bout.sim.tick ? opening(bout) : bout.traces;
      for (const p of panels) {
        const s = bout.sides[p.slot],
          tr = traces[p.slot];
        // a network answers 20 times a second, so most frames have nothing new to draw
        const look = `${[...(p.op?.off ?? [])]}|${p.state.under}|${p.canvas.clientWidth}|${p.canvas.clientHeight}`;
        if (tr !== p.drawn || look !== p.look) {
          drawBrain(p.canvas, s.net, tr, p.op?.off, p.state.under);
          p.drawn = tr;
          p.look = look;
          p.stale = true;
        }
        if (refresh && tr && p.stale) {
          p.stale = false;
          p.list.innerHTML = attribution(s.net, tr, p.names).slice(0, 4).map(pushRow).join('');
        }
      }
    },
  };
}
