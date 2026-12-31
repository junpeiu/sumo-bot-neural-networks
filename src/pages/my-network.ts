// "How I built my network" section on the Method page.
// Uses my real network file and the logs from its 90-minute training run.
import '../styles/my-network.css';
import { type Data, type Entrant, loadBot, esc, secs } from '../data';
import { failed } from '../ui/shared';
import {
  Simulation,
  createNetworkRunner,
  POLICIES,
  SENSOR_NAMES,
  type Policy,
  MEMORY_NAMES,
} from '../replay/sim';

type Layer = { weights: number[][]; biases: number[] };
type Net = { layers: Layer[]; memory?: string };

// from the official run's logs, x1000
// CHAMP: score every 20 gens (validation.jsonl), FIT: 40-gen averages (generations.jsonl)
const CHAMP = [
  250, 250, 641, 750, 750, 750, 750, 750, 750, 750, 750, 750, 750, 750, 750, 750, 750, 750, 750,
  750, 750, 750, 750, 750, 750, 750, 750, 750, 750, 750, 750, 750, 750, 750, 750, 750, 750, 750,
  750, 750, 797, 773, 820, 836, 844, 797, 781, 867, 852, 875, 875, 977, 938, 977, 938, 961, 961,
  969, 930, 1000, 1000, 969, 984, 1000, 984, 984, 992, 969, 992, 992, 1000, 992, 969, 992, 984, 992,
  992, 984, 984, 1000, 992, 992, 1000, 1000, 992, 1000, 984, 969, 992, 984, 1000, 984, 992, 1000,
  984, 992, 1000, 992, 984, 1000, 984, 992, 977, 992, 984, 1000, 992, 1000, 992, 1000, 1000, 1000,
  992, 992, 984, 1000, 992, 1000, 984, 1000, 992, 1000, 1000, 984, 1000, 1000, 992, 984, 1000, 977,
  992, 1000, 1000, 984, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 984, 1000, 984, 1000, 992, 1000,
  984, 1000, 992, 1000, 984, 1000, 984, 1000, 1000, 992, 1000, 1000, 1000, 992, 1000, 992, 992, 984,
  977, 984, 1000, 992, 1000, 977, 1000, 1000, 992, 1000, 1000, 1000, 992, 984, 1000, 1000, 1000,
  992, 992, 969, 1000, 992, 984, 1000, 1000, 992, 984, 969, 984, 992, 1000, 984, 984, 992, 1000,
  1000, 992, 1000, 1000, 1000, 984, 984, 992, 992, 977, 1000, 984, 992, 984, 1000, 1000, 992, 992,
  984, 992, 984, 984, 992, 984, 1000, 992, 1000, 1000, 992, 984, 1000, 992, 1000, 992, 992, 992,
  992, 992, 984, 1000, 1000, 1000, 992, 992, 984, 984, 1000, 992, 984, 1000, 984, 992, 992, 992,
  1000, 1000, 1000, 1000, 992, 992, 961, 992, 1000, 1000, 984, 992, 1000, 992, 1000, 969, 984, 992,
  984, 1000, 1000, 1000, 977, 1000, 992, 1000, 1000, 992, 992, 984, 1000, 1000, 1000, 1000, 1000,
  992, 1000, 977, 1000, 992, 992, 992, 977, 1000, 992, 1000, 1000, 1000, 1000, 1000, 1000, 992,
  1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 984, 1000, 992, 1000, 1000, 1000, 1000, 1000,
  1000, 992, 992, 1000, 1000, 992, 1000, 992, 1000,
];
const FIT = [
  -196, -49, -58, 23, 129, 120, 169, 231, 407, 444, 435, 434, 128, 321, 401, 382, 417, 451, 177,
  561, 591, 656, 661, 433, 561, 699, 734, 755, 794, 634, 695, 661, 717, 755, 741, 767, 775, 735,
  805, 841, 874, 873, 790, 911, 953, 957, 960, 977, 771, 960, 972, 953, 951, 960, 831, 868, 923,
  964, 968, 957, 741, 907, 985, 970, 983, 986, 882, 971, 958, 991, 966, 971, 747, 887, 974, 979,
  985, 979, 843, 890, 920, 858, 984, 992, 820, 969, 972, 989, 983, 992, 753, 846, 985, 982, 981,
  978, 949, 979, 964, 975, 996, 976, 824, 868, 944, 977, 976, 979, 777, 982, 976, 979, 971, 982,
  909, 991, 984, 989, 978, 978, 785, 846, 999, 987, 969, 973, 774, 800, 832, 866, 952, 985, 836,
  902, 964, 976, 995, 996, 985, 998, 994, 975, 965, 999, 833, 939, 986, 983, 803, 899, 919, 966,
  991, 981, 995, 992, 914, 951, 975, 998, 978, 986, 882, 891, 973, 1005,
];
const GENERATIONS = 6604;
// promotions (REPORT.md): generation, minute, new score, old score
const PROMOTIONS: [number, number, number, number][] = [
  [20, 0.2, 63.7, 25.0],
  [40, 0.4, 75.0, 62.9],
  [780, 10.3, 83.0, 75.0],
  [920, 12.4, 89.3, 78.7],
  [1000, 13.7, 95.5, 88.1],
  [1160, 16.3, 99.0, 96.5],
  [5920, 81.9, 100, 99.0],
];

// 36 inputs: 15 sensors (src/simulation.ts) and 21 memory features (src/temporal.ts)
type Group = { name: string; short: string; from: number; to: number };
const GROUPS: Group[] = [
  { name: 'Its own motion', short: 'Motion', from: 0, to: 3 },
  { name: 'The ring', short: 'Ring', from: 3, to: 6 },
  { name: 'The opponent', short: 'Opponent', from: 6, to: 13 },
  { name: 'The match', short: 'Match', from: 13, to: 15 },
  { name: 'Change in the last 0.4 s', short: 'Change', from: 15, to: 30 },
  { name: 'Over the last 3 s', short: 'Last 3 s', from: 30, to: 33 },
  { name: 'Where it will be in 0.4 s', short: 'Ahead', from: 33, to: 36 },
];
const SENSOR_HELP = [
  'How fast my robot is moving forward (negative is reversing).',
  'How fast it is sliding sideways.',
  'How fast it is turning.',
  'How far it is from the ring edge, as a share of the starting radius.',
  'Direction to the ring centre, sideways part.',
  'Direction to the ring centre, straight-ahead part.',
  'Distance to the opponent, centre to centre.',
  'Direction to the opponent, sideways part.',
  'Direction to the opponent, straight-ahead part.',
  'How fast the opponent is closing or pulling away, along my heading.',
  'How fast the opponent is moving across my heading.',
  'Which way the opponent is facing, sideways part.',
  'Which way the opponent is facing, straight-ahead part.',
  "The ring's current size. It starts shrinking at 30 s.",
  'Time left in the match.',
];
const MEMORY_HELP = [
  "How long the two robots' centres have been within 1 m of each other, which means touching or nearly, counted up to 3 s.",
  'How far the opponent has moved away from the ring centre over the last 3 s, in metres. Positive means it is being driven toward the edge.',
  'How far my robot has turned over the last 3 s, in full turns.',
  'Where the opponent will be 0.4 s from now if the relative speed and my turning stay the same: direction, sideways part.',
  'The same forecast: direction, straight-ahead part.',
  'The same forecast: distance.',
];
const NAMES = [...SENSOR_NAMES, ...SENSOR_NAMES.map((n) => n), ...MEMORY_NAMES.slice(15)];
const groupOf = (i: number) => GROUPS.find((g) => i >= g.from && i < g.to)!;
const helpOf = (i: number) =>
  i < 15
    ? SENSOR_HELP[i]
    : i < 30
      ? `How much "${SENSOR_NAMES[i - 15].toLowerCase()}" changed over the last 0.4 s (8 decisions).`
      : MEMORY_HELP[i - 30];
const fullName = (i: number) =>
  i >= 15 && i < 30 ? `Change in ${SENSOR_NAMES[i - 15].toLowerCase()}` : NAMES[i];

const fmt = (n: number) => n.toLocaleString('en-US');
const sgn = (v: number, d = 2) => {
  const a = Math.abs(v).toFixed(d);
  return +a === 0 ? a : `${v >= 0 ? '+' : '−'}${a}`;
};
const POS = [255, 106, 61],
  NEG = [90, 169, 230];
const rgba = (c: number[], a: number) => `rgba(${c[0]},${c[1]},${c[2]},${a.toFixed(3)})`;
const tone = (v: number) => {
  const c = v >= 0 ? POS : NEG,
    k = Math.min(1, Math.abs(v));
  const m = (i: number) => Math.round(30 + (c[i] - 30) * k);
  return `rgb(${m(0)},${m(1)},${m(2)})`;
};
const reduceMotion = () => matchMedia('(prefers-reduced-motion: reduce)').matches;

export function myNetworkMarkup(data: Data): string {
  const me = data.byId.get('junpei'),
    st = data.standings.find((s) => s.id === 'junpei');
  const params = me?.parameters ?? 2306;
  const picks = pickReplays(data);
  const labelRows = GROUPS.map(
    (g, gi) =>
      `<div class="mn-gh${gi === 0 || gi === 4 ? ' mn-gh-top' : ''}" data-g="${gi}">${gi === 0 ? '<b>15 sensors</b>' : gi === 4 ? '<b>21 memory features</b>' : ''}<span class="mn-long">${esc(g.name)}</span><span class="mn-short">${esc(g.short)}</span></div>` +
      Array.from({ length: g.to - g.from }, (_, k) => {
        const i = g.from + k;
        return `<button type="button" class="mn-inp" data-i="${i}" aria-label="${esc(fullName(i))}: show what this input is doing">${esc(i >= 15 && i < 30 ? SENSOR_NAMES[i - 15] : NAMES[i])}</button>`;
      }).join(''),
  ).join('');
  const sched = schedule();
  return `<section class="mn" id="my-network" aria-labelledby="mn-title">
  <header class="mn-head mn-rv">
    <h2 id="mn-title">How I built my network</h2>
    <p class="mn-lede">The whole design, drawn from the network file I entered and the logs of the 90-minute run that trained it.</p>
  </header>

  <dl class="mn-spec mn-rv">
    <div class="mn-spec-wide"><dt>Numbers in the network</dt><dd data-count="${params}">${fmt(params)}</dd><dd class="mn-unit">weights and biases, <span>${esc(me?.shape ?? '36-32-32-2')}</span></dd></div>
    <div><dt>Inputs</dt><dd data-count="36">36</dd><dd class="mn-unit">15 sensors, 21 memory</dd></div>
    <div><dt>Generations</dt><dd data-count="${GENERATIONS}">${fmt(GENERATIONS)}</dd><dd class="mn-unit">in 89.5 minutes</dd></div>
    <div><dt>Networks per generation</dt><dd data-count="49">49</dd><dd class="mn-unit">24 pairs and the original</dd></div>
    <div><dt>Practice matches</dt><dd data-count="4.65" data-dec="2" data-suffix=" million">4.65 million</dd><dd class="mn-unit">on 10 workers</dd></div>
    <div><dt>Promotions</dt><dd data-count="7">7</dd><dd class="mn-unit">from 331 checks</dd></div>
  </dl>

  <figure class="mn-live mn-rv">
    <figcaption class="mn-cap">
      <h3>Inside the network, during a real match</h3>
      <p>This is my entered network with its real weights: 36 inputs, two layers of 32 neurons, and 2 outputs, the left and right wheel powers. The faint lines are all 2,240 weights, orange where positive and blue where negative. The bright ones are carrying signal at this moment of the match, which your browser is playing with the same code that scored the tournament. Point at an input, or tap it, to see what it is doing.</p>
    </figcaption>
    <div class="mn-view">
      <div class="mn-stage">
        <canvas class="mn-net" aria-hidden="true"></canvas>
        <div class="mn-labels">${labelRows}</div>
        <div class="mn-outs"><div class="mn-out" data-o="0"><span><span class="mn-long">Left wheel</span><span class="mn-short">Left</span></span><b>0.00</b></div><div class="mn-out" data-o="1"><span><span class="mn-long">Right wheel</span><span class="mn-short">Right</span></span><b>0.00</b></div></div>
        <div class="mn-card" hidden></div><span class="sr mn-say" role="status"></span>
        <p class="mn-loading">Loading my network</p>
      </div>
      <div class="mn-ringbox">
        <canvas class="mn-ring" role="img" aria-label="Top-down view of the match being played"></canvas><span class="mn-clock">0.0 s</span>
        <p class="mn-legend"><span><i class="mn-dot me"></i>My network</span><span><i class="mn-dot opp"></i><em class="mn-oppname">Opponent</em></span><span><i class="mn-dot ghost"></i>Its forecast, 0.4 s ahead</span></p>
      </div>
    </div>
    <div class="mn-transport">
      <button type="button" class="btn mn-play" aria-label="Pause">Pause</button>
      <div class="mn-scrub"><canvas aria-hidden="true"></canvas><input type="range" min="0" max="1" step="1" value="0" aria-label="Match time"></div>
      <span class="mn-result" aria-live="polite"></span>
    </div>
    <div class="mn-picks" role="group" aria-label="Choose a match">${picks.map((p, k) => `<button type="button" class="mn-pick${k === 0 ? ' on' : ''}" data-k="${k}" aria-pressed="${k === 0}"><strong>${esc(p.label)}</strong><span>${esc(p.note)}</span></button>`).join('')}</div>
    <div class="mn-readout"></div>
  </figure>

  <div class="mn-cols">
    <div class="mn-prose mn-rv">
      <h3>What it sees</h3>
      <p>The same 15 readings as every other robot: three about its own motion, three about where it stands in the ring, seven about the opponent and two about the match clock. Each one covers a single instant, so it cannot tell the robot how long its opponent has been in the same spot.</p>
      <h3>Why I gave it a memory</h3>
      <p>When two robots are pressed together, the sensors show their speed at that instant and leave out how long the push has lasted and how far it has moved. Contact time and the opponent's outward progress fill that in, so the network has what it needs to keep pushing when the opponent is going out and to try something else in a deadlock. Whether it uses them that way is up to training.</p>
    </div>
    <div class="mn-prose mn-rv">
      <h3>What it remembers</h3>
      <p>It keeps a short history of those readings and turns it into 21 more numbers. The history starts empty in every match.</p>
      <dl class="mn-defs">
        <div><dt>Change over 0.4 s <small>15 values</small></dt><dd>For each sensor, its value now minus its value 8 decisions ago. This is how the network can tell that it is speeding up, turning or being shoved.</dd></div>
        <div><dt>Contact time</dt><dd>${esc(MEMORY_HELP[0])}</dd></div>
        <div><dt>Opponent outward progress</dt><dd>${esc(MEMORY_HELP[1])}</dd></div>
        <div><dt>Recent rotation</dt><dd>${esc(MEMORY_HELP[2])}</dd></div>
        <div><dt>The opponent in 0.4 s <small>3 values</small></dt><dd>Where the opponent will be 0.4 s from now if the relative speed and my turning stay the same: its direction, as two numbers, and its distance. The hollow ring in the match view above shows this forecast.</dd></div>
      </dl>
    </div>
  </div>

  <div class="mn-train">
    <div class="mn-prose mn-rv">
      <h3>How it learns, one generation at a time</h3>
      <p>This is my version of an evolution strategy, with choices of my own about how big the nudges are, how results are scored and how a winner is kept. A generation took about 0.8 seconds on 10 workers.</p>
    </div>
    <div class="mn-es mn-rv">
      <div class="mn-es-fig">
        <canvas class="mn-es-canvas" role="img" aria-label="Illustration of the evolution strategy: two learning lines climbing a made-up score landscape"></canvas>
        <p class="mn-es-meta" aria-hidden="true"><span class="mn-es-gen">generation 1</span><span class="mn-es-line">line A</span><span class="mn-es-sigma">σ 0.055</span></p>
        <p class="mn-note">Illustration: the same algorithm on a made-up problem with two numbers instead of 2,306. Contour lines are the score; the two learning lines take turns.</p>
      </div>
      <ol class="mn-steps">
        <li><b>Nudge</b><p>Take 24 random directions through all 2,306 numbers and try each one both ways, plus the network unchanged: 49 networks. The size of the nudge, σ, cycles through 0.025, 0.055, 0.10 and 0.18, and is 1.5 times as large after 200 generations without a new champion.</p></li>
        <li><b>Play</b><p>All 49 play the same 14 to 16 practice matches from the same starting positions, so any difference in their scores comes from the weights.</p></li>
        <li><b>Rank</b><p>Each network's average score is replaced by its rank, spread evenly from −0.5 to +0.5, so one lucky result cannot drag the whole step.</p></li>
        <li><b>Step</b><p>Each direction is weighted by how much better its plus side ranked than its minus side. Added up, that points uphill, and Adam (learning rate 0.012) moves the weights that way. No weight may go beyond ±12.</p></li>
        <li><b>Switch</b><p>Two learning lines take turns, one generation each, so two searches run side by side. Every 240 generations, if there has been no new champion for 160, the second line restarts from the champion with a little noise.</p></li>
      </ol>
    </div>
  </div>

  <div class="mn-two">
    <div class="mn-prose mn-rv">
      <h3>What it practised against</h3>
      <p>Each generation draws fresh starting positions from a range set aside for training. Every network meets the four practice bots, the current champion (Self) and one past champion picked at random (History), from both sides. Two matches start from a staged position, against Guardian or Self in turn: already in contact in the middle, already at the edge, or late in the match with the ring shrinking. Every third generation replays a start the champion drew or lost at the last check, and every sixth adds a four-robot match against three copies of a past champion.</p>
      <div class="mn-sched-wrap"><table class="mn-sched"><caption>The first six generations' practice. Each dot is one match; a pair means both starting sides.</caption>
        <thead><tr><th scope="col">Generation</th>${sched.map((c) => `<th scope="col" class="num">${c.g}</th>`).join('')}</tr></thead>
        <tbody>${['Dummy', 'Charger', 'Circler', 'Guardian'].map((n) => `<tr><th scope="row">${n}</th>${sched.map(() => '<td><i></i><i></i></td>').join('')}</tr>`).join('')}
        <tr><th scope="row">Self <small>the champion</small></th>${sched.map(() => '<td><i></i><i></i></td>').join('')}</tr>
        <tr><th scope="row">History <small>a past champion</small></th>${sched.map(() => '<td><i></i><i></i></td>').join('')}</tr>
        <tr class="mn-sched-x"><th scope="row">Staged start</th>${sched.map((c) => `<td><i></i><i></i><small>${c.scenario}<br>${c.vs}</small></td>`).join('')}</tr>
        <tr class="mn-sched-x"><th scope="row">Replayed start</th>${sched.map((c) => `<td>${c.hard ? '<i></i>' : ''}</td>`).join('')}</tr>
        <tr class="mn-sched-x"><th scope="row">Four robots</th>${sched.map((c) => `<td>${c.four ? '<i></i>' : ''}</td>`).join('')}</tr></tbody>
        <tfoot><tr><th scope="row">Matches</th>${sched.map((c) => `<td class="num">${c.total}</td>`).join('')}</tr></tfoot></table>
        <table class="mn-sched-m"><caption>The first six generations' practice. Every generation also has 12 standard matches: the four practice bots, Self and History, from both sides.</caption>
        <thead><tr><th scope="col">Gen</th><th scope="col">Staged start</th><th scope="col">Extra</th><th scope="col" class="num">Matches</th></tr></thead>
        <tbody>${sched.map((c) => `<tr><td class="num">${c.g}</td><td>${c.scenario}, ${c.vs}</td><td>${[c.hard ? 'replayed start' : '', c.four ? 'four robots' : ''].filter(Boolean).join(', ')}</td><td class="num">${c.total}</td></tr>`).join('')}</tbody></table></div>
    </div>
    <div class="mn-prose mn-rv">
      <h3>What counts as a good match</h3>
      <p>A win scores 1, plus up to 0.05 for winning early. A draw scores −0.25 and a loss −1. In the tournament a draw is worth half a win; in training it is worth less than nothing, so a network that only survives never looks good. Draws earn nothing for holding the centre or spinning.</p>
      <div class="mn-reward" role="img" aria-label="Training score: loss −1, draw −0.25, win between 1 and 1.05">${rewardLine()}</div>
    </div>
  </div>

  <div class="mn-gate mn-rv">
    <h3>How a new champion is chosen</h3>
    <p>Practice scores are noisy, so the training program keeps a champion: the last version that proved itself on starting positions it had never trained on. That is the network I entered. Every 20 generations, new versions get a chance to replace it:</p>
    <ol class="mn-flow">
      <li><b>Check</b><p>Both lines, and any single nudged network that beat its line by more than 0.03 in practice, play 64 matches: 8 new starting positions, both sides, against each practice bot. The champion plays the same 64.</p></li>
      <li><b>Confirm</b><p>The best candidate that clears the gate plays 256 more matches on 32 further positions, paired with the champion's on the same starts.</p></li>
      <li><b>Gate</b><p>It must beat the champion's score by more than 0.005, with the low end of a 90% bootstrap interval on the paired difference above zero. Its loss rate may not rise by more than 0.03, and its score against any one practice bot may not fall by more than 0.10.</p></li>
      <li><b>Promote</b><p>The winner becomes champion and joins the past champions the lines practise against, and one line carries on from it. A near miss that improved overall but failed a condition goes to the weaker line to build on, and the champion stays.</p></li>
    </ol>
    <p class="mn-tally"><span><b>331</b> checks</span><span><b>14</b> confirmations</span><span><b>7</b> promotions</span><span><b>69</b> near misses handed on</span><span><b>24</b> restarts</span></p>
  </div>

  <figure class="mn-chart mn-rv">
    <figcaption><h3>The 90-minute run</h3><p>Top: the champion's score at each of the 331 checks, against the four practice bots on fresh positions, with a win worth 1 and a draw ½. Orange marks are the 7 promotions. Bottom: the average practice score of the unchanged network each generation, in blocks of 40 generations. The regular dips line up with lines restarting from the champion. Across: generations, 6,604 in all.</p></figcaption>
    <div class="mn-chart-svg" role="img" aria-label="Champion score rose from 25% to 75% within 40 generations, reached 100% around generation 1,200 and stayed near it; practice score rose from below zero to about 1."></div>
    <ol class="mn-promos">${PROMOTIONS.map(([g, m, a, b]) => `<li><b>Gen ${fmt(g)}</b><span>${m.toFixed(1)} min</span><span>${a.toFixed(1)}% vs ${b.toFixed(1)}%</span></li>`).join('')}</ol>
    <p class="mn-note">Promotions: generation, minute of the run, and the new champion's confirmation score against the old one's. From about generation 1,200 the champion won nearly every check match, so the gate could rarely be passed again. The network I entered is the one promoted at generation 5,920.</p>
  </figure>

  <div class="mn-limits mn-rv">
    <h3>Before and after</h3>
    <ul>
      <li>The design grew out of four earlier networks I built, called Original, Recovery, Adaptive and Compact.</li>
      <li>Before the tournament it won 3,991, drew 9 and lost none of 4,000 test matches against the practice bots. ${st ? `Against the other entrants, ${fmt(st.draws)} of its ${fmt(st.played)} matches were draws.` : ''}</li>
      <li>A rerun would give different weights, because the speed of the workers decides how many generations fit into 90 minutes.</li>
    </ul>
  </div>
</section>`;
}

// practice schedule, as in train.ts
function schedule() {
  return [1, 2, 3, 4, 5, 6].map((g) => {
    const scenario = ['contact', 'edge', 'late'][g % 3],
      vs = g % 2 ? 'Guardian' : 'Self',
      hard = g % 3 === 0,
      four = g % 6 === 0;
    return { g, scenario, vs, hard, four, total: 12 + 2 + (hard ? 1 : 0) + (four ? 1 : 0) };
  });
}

// reward number line (core.ts)
function rewardLine() {
  const at = (v: number) => `${(((v + 1.15) / 2.35) * 100).toFixed(2)}%`;
  const mark = (v: number, label: string, value: string, cls: string) =>
    `<i class="mn-rw-d ${cls}" style="left:${at(v)}"></i><div class="mn-rw-m ${cls}" style="left:${at(v)}"><b>${label}</b><span>${value}</span></div>`;
  return `<div class="mn-rw-axis"></div>${[-1, -0.5, 0, 0.5, 1].map((v) => `<span class="mn-rw-tick" style="left:${at(v)}"></span>`).join('')}<span class="mn-rw-zero" style="left:${at(0)}">0</span>
    <span class="mn-rw-band" style="left:${at(1)};width:calc(${at(1.05)} - ${at(1)})"></span>
    ${mark(-1, 'Loss', '−1', 'neg')}${mark(-0.25, 'Draw', '−0.25', 'neg soft')}${mark(1.025, 'Win', '+1 to +1.05', 'pos')}`;
}

type Pick = { label: string; note: string; opp: string; seed: number; mySlot: number };
function pickReplays(data: Data): Pick[] {
  const mine = data.replays.filter(
    (r) => r.bot === 'junpei' && (r.a === 'junpei' || r.b === 'junpei'),
  );
  const rival = data.standings.find((x) => x.id !== 'junpei')?.id; // the closest agent
  const want = [`vs-${rival}`, 'fastest-win', 'fastest-loss', 'practice-Guardian'];
  const out: Pick[] = [];
  for (const tag of want) {
    const r = mine.find((x) => x.tag === tag);
    if (!r) continue;
    const meA = r.a === 'junpei',
      opp = meA ? r.b : r.a,
      mySlot = meA ? r.aSlot : 1 - r.aSlot;
    const won = r.winner === null ? null : (r.winner === 'a') === meA;
    const name = data.byId.get(opp)?.name ?? opp;
    out.push({
      label: `vs ${name}`,
      note:
        won === null
          ? `draw, ${r.time.toFixed(0)} s`
          : won
            ? `won at ${secs(r.time)} s`
            : `lost at ${secs(r.time)} s`,
      opp,
      seed: r.seed,
      mySlot,
    });
  }
  if (!out.length)
    out.push({
      label: 'vs Guardian',
      note: 'practice bot',
      opp: 'Guardian',
      seed: data.seeds.practice[0],
      mySlot: 0,
    });
  return out;
}

export function mountMyNetwork(root: HTMLElement, data: Data): () => void {
  const sec = root.querySelector<HTMLElement>('.mn');
  if (!sec) return () => {};
  const cleanups: (() => void)[] = [];
  const reduce = reduceMotion();

  const rv = [...sec.querySelectorAll<HTMLElement>('.mn-rv')];
  if (reduce || !('IntersectionObserver' in window)) rv.forEach((el) => el.classList.add('mn-in'));
  else {
    const io = new IntersectionObserver(
      (es) =>
        es.forEach((e) => {
          if (!e.isIntersecting) return;
          e.target.classList.add('mn-in');
          io.unobserve(e.target);
          if (e.target.classList.contains('mn-spec')) countUp(e.target as HTMLElement, cleanups);
        }),
      { threshold: 0.18, rootMargin: '0px 0px -6% 0px' },
    );
    rv.forEach((el) => io.observe(el));
    cleanups.push(() => io.disconnect());
  }

  cleanups.push(mountLive(sec, data, reduce));
  cleanups.push(mountES(sec, reduce));
  cleanups.push(mountChart(sec, reduce));
  return () => cleanups.forEach((c) => c());
}

function countUp(el: HTMLElement, cleanups: (() => void)[]) {
  const nums = [...el.querySelectorAll<HTMLElement>('dd[data-count]')];
  const t0 = performance.now(),
    dur = 1100;
  let raf = 0;
  const tick = (now: number) => {
    const p = Math.min(1, (now - t0) / dur),
      e = 1 - Math.pow(1 - p, 3);
    for (const n of nums) {
      const to = +n.dataset.count!,
        dec = +(n.dataset.dec ?? 0);
      const v = to * e;
      n.textContent = (dec ? v.toFixed(dec) : fmt(Math.round(v))) + (n.dataset.suffix ?? '');
    }
    if (p < 1) raf = requestAnimationFrame(tick);
  };
  raf = requestAnimationFrame(tick);
  cleanups.push(() => cancelAnimationFrame(raf));
}

// play the whole match first and keep every layer's values at each step
type Match = {
  acts: number[][][];
  poses: Float32Array;
  ticks: number;
  radius: Float32Array;
  mySlot: number;
  winner: number | null;
  time: number;
  oppName: string;
  oppColor: string;
};
async function simulate(data: Data, net: Net, p: Pick): Promise<Match> {
  const sim = new Simulation(p.seed, 2),
    run = createNetworkRunner(net),
    acts: number[][][] = [];
  const mine: Policy = (obs) => {
    const layers = run(obs);
    acts.push(layers.slice(0, 4));
    const o = layers[layers.length - 1];
    return [o[0], o[1]] as const;
  };
  let other: Policy = POLICIES[p.opp],
    oppName = p.opp,
    oppColor = '#7b8794';
  if (!other) {
    const e = data.byId.get(p.opp) as Entrant;
    const r = createNetworkRunner(await loadBot(e));
    oppName = e.name;
    oppColor = e.color;
    other = (obs) => {
      const l = r(obs),
        o = l[l.length - 1];
      return [o[0], o[1]] as const;
    };
  }
  const policies = p.mySlot === 0 ? [mine, other] : [other, mine];
  const poses: number[] = [],
    radius: number[] = [];
  const snap = () => {
    for (const b of sim.bots) poses.push(b.x, b.y, b.angle, b.alive ? 1 : 0);
    radius.push(sim.radius);
  };
  snap();
  // in short turns, so the page never freezes
  let turn = performance.now();
  while (!sim.done) {
    sim.step(policies);
    snap();
    if (performance.now() - turn < 8) continue;
    await new Promise((go) => setTimeout(go));
    turn = performance.now();
  }
  return {
    acts,
    poses: Float32Array.from(poses),
    ticks: radius.length,
    radius: Float32Array.from(radius),
    mySlot: p.mySlot,
    winner: sim.winner,
    time: sim.time,
    oppName,
    oppColor,
  };
}

function forwardAll(layers: Layer[], x: number[]) {
  const out = [x];
  let a = x;
  for (const l of layers) {
    a = l.weights.map((row, i) => {
      let s = l.biases[i];
      for (let j = 0; j < row.length; j++) s += row[j] * a[j];
      return Math.tanh(s);
    });
    out.push(a);
  }
  return out;
}

type Edge = { l: number; s: number; d: number; c: number };
type Pulse = {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  born: number;
  dur: number;
  pos: boolean;
  k: number;
};

function mountLive(sec: HTMLElement, data: Data, reduce: boolean): () => void {
  const stage = sec.querySelector<HTMLElement>('.mn-stage')!,
    cv = stage.querySelector<HTMLCanvasElement>('.mn-net')!,
    g = cv.getContext('2d')!;
  const ringCv = sec.querySelector<HTMLCanvasElement>('.mn-ring')!,
    rg = ringCv.getContext('2d')!;
  const scrub = sec.querySelector<HTMLInputElement>('.mn-scrub input')!,
    scrubCv = sec.querySelector<HTMLCanvasElement>('.mn-scrub canvas')!;
  const playBtn = sec.querySelector<HTMLButtonElement>('.mn-play')!,
    clock = sec.querySelector<HTMLElement>('.mn-clock')!;
  const readout = sec.querySelector<HTMLElement>('.mn-readout')!,
    card = sec.querySelector<HTMLElement>('.mn-card')!,
    say = sec.querySelector<HTMLElement>('.mn-say')!,
    result = sec.querySelector<HTMLElement>('.mn-result')!;
  const outEls = [...sec.querySelectorAll<HTMLElement>('.mn-out')],
    inpEls = [...sec.querySelectorAll<HTMLButtonElement>('.mn-inp')],
    ghEls = [...sec.querySelectorAll<HTMLElement>('.mn-gh')];
  const picks = pickReplays(data),
    me = data.byId.get('junpei');
  let net: Net | null = null,
    match: Match | null = null,
    dead = false;
  let W = 0,
    H = 0,
    dpr = 1,
    compact = false,
    xs: number[] = [],
    ys: number[][] = [],
    labelW = 0,
    barX0 = 0,
    barX1 = 0;
  let staticLayer: HTMLCanvasElement | null = null;
  let t = 0,
    playing = !reduce,
    speed = 1,
    last = 0,
    raf = 0,
    visible = false,
    holdUntil = 0;
  let shownFrame = -1,
    frameEdges: Edge[] = [],
    hover = -1,
    pinned = -1,
    ablate: number[][] | null = null,
    lastReadout = 0;
  const pulses: Pulse[] = [];
  const sel = () => (pinned >= 0 ? pinned : hover);

  function layout() {
    const w = stage.clientWidth;
    if (!w) return;
    compact = w < 620;
    stage.classList.toggle('mn-compact', compact);
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    const row = compact ? 10 : 14,
      head = compact ? 18 : 20,
      topHead = compact ? 30 : 40,
      pad = 12;
    let y = pad;
    const inY: number[] = [];
    const ghY: number[] = [];
    GROUPS.forEach((gr, gi) => {
      y += gi === 0 || gi === 4 ? topHead : head;
      ghY.push(y);
      for (let i = gr.from; i < gr.to; i++) {
        inY[i] = y + row / 2;
        y += row;
      }
      y += compact ? 2 : 4;
    });
    H = Math.round(y + pad);
    W = w;
    labelW = compact ? 0 : Math.max(206, Math.min(216, w * 0.28)); // fits the longest name
    barX0 = compact ? 76 : labelW + 10;
    barX1 = barX0 + (compact ? 22 : 34);
    const x0 = barX1 + (compact ? 10 : 14),
      xOut = W - (compact ? 64 : 118);
    xs = [x0, x0 + (xOut - x0) * 0.36, x0 + (xOut - x0) * 0.7, xOut];
    // the card about one input sits in the free corner under the wheels
    card.style.width = compact ? '' : `${Math.min(250, W - xs[2] - 26)}px`;
    const top = inY[0],
      bottom = inY[35],
      span = (n: number) =>
        Array.from({ length: n }, (_, i) => top + ((bottom - top) * (i + 0.5)) / n);
    const mid = (top + bottom) / 2;
    const om = compact ? mid : mid + 40;
    ys = [inY, span(32), span(32), [om - (compact ? 22 : 30), om + (compact ? 22 : 30)]];
    cv.width = Math.round(W * dpr);
    cv.height = Math.round(H * dpr);
    cv.style.height = `${H}px`;
    stage.style.height = `${H}px`;
    ghEls.forEach((el, gi) => {
      el.style.top = `${ghY[gi] - (gi === 0 || gi === 4 ? topHead : head) + (compact ? 2 : 4)}px`;
      el.style.width = `${compact ? barX0 - 4 : labelW}px`;
      el.style.height = `${(gi === 0 || gi === 4 ? topHead : head) - 2}px`;
    });
    inpEls.forEach((el) => {
      const i = +el.dataset.i!;
      el.style.top = `${inY[i] - row / 2}px`;
      el.style.height = `${row}px`;
      el.style.width = `${labelW}px`;
    });
    outEls.forEach((el, o) => {
      el.style.left = `${xs[3] + (compact ? 11 : 18)}px`;
      el.style.top = `${ys[3][o]}px`;
    });
    buildStatic();
    drawNet(performance.now());
  }

  // all weights, drawn once per size
  function buildStatic() {
    if (!net) return;
    staticLayer = document.createElement('canvas');
    staticLayer.width = cv.width;
    staticLayer.height = cv.height;
    const s = staticLayer.getContext('2d')!;
    s.setTransform(dpr, 0, 0, dpr, 0, 0);
    s.lineWidth = compact ? 0.5 : 0.6;
    for (let l = 0; l < 3; l++) {
      const L = net.layers[l];
      const buckets: Map<string, number[]> = new Map();
      for (let o = 0; o < L.weights.length; o++)
        for (let i = 0; i < L.weights[o].length; i++) {
          const w = L.weights[o][i],
            k = Math.min(4, Math.floor(Math.abs(w) / 0.6)),
            key = `${w >= 0 ? 1 : 0}${k}`;
          let arr = buckets.get(key);
          if (!arr) buckets.set(key, (arr = []));
          arr.push(xs[l], ys[l][i], xs[l + 1], ys[l + 1][o]);
        }
      for (const [key, arr] of buckets) {
        const pos = key[0] === '1',
          k = +key[1];
        s.strokeStyle = rgba(pos ? POS : NEG, (compact ? 0.04 : 0.035) + k * 0.03);
        s.beginPath();
        for (let q = 0; q < arr.length; q += 4) {
          s.moveTo(arr[q], arr[q + 1]);
          s.lineTo(arr[q + 2], arr[q + 3]);
        }
        s.stroke();
      }
    }
  }

  // the weights carrying the most signal at this step
  function edgesFor(acts: number[][]) {
    const list: Edge[] = [],
      limit = [compact ? 36 : 64, compact ? 36 : 64, 20];
    for (let l = 0; l < 3; l++) {
      const L = net!.layers[l],
        a = acts[l],
        layerList: Edge[] = [];
      for (let o = 0; o < L.weights.length; o++)
        for (let i = 0; i < a.length; i++) {
          const c = L.weights[o][i] * a[i];
          if (Math.abs(c) > 0.2) layerList.push({ l, s: i, d: o, c });
        }
      layerList.sort((p, q) => Math.abs(q.c) - Math.abs(p.c));
      list.push(...layerList.slice(0, limit[l]));
    }
    return list;
  }
  function edgesForSelection(i: number, acts: number[][], abl: number[][]) {
    const list: Edge[] = [],
      L = net!.layers;
    for (let o = 0; o < 32; o++)
      list.push({
        l: 0,
        s: i,
        d: o,
        c: L[0].weights[o][i] * (Math.abs(acts[0][i]) > 0.02 ? acts[0][i] : 0.25),
      });
    for (let l = 1; l < 3; l++) {
      const d = acts[l].map((v, k) => v - abl[l][k]);
      for (let o = 0; o < L[l].weights.length; o++)
        for (let j = 0; j < d.length; j++) {
          const c = L[l].weights[o][j] * d[j];
          if (Math.abs(c) > 0.02) list.push({ l, s: j, d: o, c: c * 2.5 });
        }
    }
    return list;
  }

  function frameAt(time: number) {
    if (!match) return 0;
    return Math.max(0, Math.min(match.acts.length - 1, Math.floor(time * 20)));
  }

  function onFrameChange(f: number, now: number) {
    if (!match || !net) return;
    shownFrame = f;
    const acts = match.acts[f];
    const s = sel();
    if (s >= 0) {
      const x = acts[0].slice();
      x[s] = 0;
      ablate = forwardAll(net.layers, x);
      frameEdges = edgesForSelection(s, acts, ablate);
    } else {
      ablate = null;
      frameEdges = edgesFor(acts);
    }
    outEls.forEach((el, o) => {
      el.querySelector('b')!.textContent = sgn(acts[3][o]);
      el.classList.toggle('neg', acts[3][o] < 0);
    });
    if (playing && !reduce && visible) spawnPulses(now);
    if (now - lastReadout > 160 || !playing) {
      lastReadout = now;
      renderReadout();
    }
  }

  function spawnPulses(now: number) {
    const per = compact ? [7, 6, 3] : [14, 12, 5];
    for (let l = 0; l < 3; l++) {
      const pool = frameEdges.filter((e) => e.l === l);
      if (!pool.length) continue;
      const total = pool.reduce((n, e) => n + Math.abs(e.c), 0);
      for (let k = 0; k < per[l]; k++) {
        let r = Math.random() * total,
          e = pool[0];
        for (const q of pool) {
          r -= Math.abs(q.c);
          if (r <= 0) {
            e = q;
            break;
          }
        }
        pulses.push({
          x0: xs[l],
          y0: ys[l][e.s],
          x1: xs[l + 1],
          y1: ys[l + 1][e.d],
          born: now + l * 110 + Math.random() * 60,
          dur: 380 + Math.random() * 120,
          pos: e.c >= 0,
          k: Math.min(1, Math.abs(e.c)),
        });
      }
    }
    if (pulses.length > 600) pulses.splice(0, pulses.length - 600);
  }

  function drawNet(now: number) {
    if (!W || !H) return;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, W, H);
    if (!net || !match) return;
    const acts = match.acts[frameAt(t)],
      s = sel();
    if (staticLayer) {
      g.globalAlpha = s >= 0 ? 0.35 : 1;
      g.drawImage(staticLayer, 0, 0, W, H);
      g.globalAlpha = 1;
    }
    // one path per sign/strength bucket
    const buckets = new Map<number, number[]>();
    for (const e of frameEdges) {
      const k = Math.min(5, Math.floor(Math.abs(e.c) / 0.3)),
        key = (e.c >= 0 ? 10 : 0) + k;
      let arr = buckets.get(key);
      if (!arr) buckets.set(key, (arr = []));
      arr.push(xs[e.l], ys[e.l][e.s], xs[e.l + 1], ys[e.l + 1][e.d]);
    }
    for (const [key, arr] of buckets) {
      const k = key % 10;
      g.strokeStyle = rgba(key >= 10 ? POS : NEG, 0.1 + k * 0.1);
      g.lineWidth = 0.5 + k * 0.28;
      g.beginPath();
      for (let q = 0; q < arr.length; q += 4) {
        g.moveTo(arr[q], arr[q + 1]);
        g.lineTo(arr[q + 2], arr[q + 3]);
      }
      g.stroke();
    }
    if (pulses.length) {
      g.globalCompositeOperation = 'lighter';
      for (let q = pulses.length - 1; q >= 0; q--) {
        const p = pulses[q],
          u = (now - p.born) / p.dur;
        if (u < 0) continue;
        if (u >= 1) {
          pulses.splice(q, 1);
          continue;
        }
        const e = 1 - Math.pow(1 - u, 2),
          x = p.x0 + (p.x1 - p.x0) * e,
          y = p.y0 + (p.y1 - p.y0) * e,
          fade = Math.sin(Math.PI * u) * (0.45 + 0.55 * p.k);
        const c = p.pos ? POS : NEG;
        g.fillStyle = rgba(c, 0.16 * fade);
        g.beginPath();
        g.arc(x, y, compact ? 3.2 : 4.4, 0, 7);
        g.fill();
        g.fillStyle = rgba(
          c.map((v) => Math.min(255, v + 60)),
          0.95 * fade,
        );
        g.beginPath();
        g.arc(x, y, compact ? 1.2 : 1.6, 0, 7);
        g.fill();
      }
      g.globalCompositeOperation = 'source-over';
    }
    const mid = (barX0 + barX1) / 2,
      half = (barX1 - barX0) / 2;
    for (let i = 0; i < 36; i++) {
      const v = acts[0][i],
        y = ys[0][i];
      g.fillStyle = 'rgba(242,240,234,.08)';
      g.fillRect(barX0, y - 0.5, barX1 - barX0, 1);
      g.fillStyle = tone(v >= 0 ? Math.max(0.35, Math.abs(v)) : -Math.max(0.35, Math.abs(v)));
      const len = Math.max(0.5, Math.abs(v) * half);
      g.globalAlpha = s >= 0 && s !== i ? 0.35 : 1;
      g.fillRect(v >= 0 ? mid : mid - len, y - (compact ? 1.5 : 2), len, compact ? 3 : 4);
      g.globalAlpha = 1;
    }
    g.fillStyle = 'rgba(242,240,234,.25)';
    g.fillRect(mid - 0.5, ys[0][0] - 6, 1, ys[0][35] - ys[0][0] + 12);
    const diff = (l: number, k: number) => (ablate ? Math.abs(acts[l][k] - ablate[l][k]) : 1);
    for (let l = 0; l < 4; l++) {
      const r = l === 3 ? (compact ? 7 : 10) : l === 0 ? (compact ? 2.6 : 3.4) : compact ? 3 : 4.6;
      for (let k = 0; k < ys[l].length; k++) {
        const v = acts[l][k],
          dim = s >= 0 ? (l === 0 ? (k === s ? 1 : 0.3) : Math.min(1, 0.25 + diff(l, k) * 4)) : 1;
        g.globalAlpha = dim;
        g.fillStyle = tone(v);
        g.beginPath();
        g.arc(xs[l], ys[l][k], r, 0, 7);
        g.fill();
        g.strokeStyle = l === 0 && k === s ? 'rgba(242,240,234,.95)' : 'rgba(242,240,234,.28)';
        g.lineWidth = l === 0 && k === s ? 1.5 : 0.75;
        g.stroke();
      }
    }
    g.globalAlpha = 1;
  }

  function drawRing() {
    const size = ringCv.clientWidth;
    if (!size) return;
    if (ringCv.width !== Math.round(size * dpr)) {
      ringCv.width = Math.round(size * dpr);
      ringCv.height = Math.round(size * dpr);
    }
    rg.setTransform(dpr, 0, 0, dpr, 0, 0);
    rg.clearRect(0, 0, size, size);
    const c = size / 2,
      sc = (size / 2 - 8) / 5;
    rg.fillStyle = '#10141a';
    rg.beginPath();
    rg.arc(c, c, 5 * sc + 4, 0, 7);
    rg.fill();
    if (!match) return;
    const tick = Math.min(match.ticks - 1, t * 60),
      i0 = Math.floor(tick),
      i1 = Math.min(match.ticks - 1, i0 + 1),
      fr = tick - i0;
    const R = match.radius[i0] + (match.radius[i1] - match.radius[i0]) * fr;
    rg.setLineDash([3, 5]);
    rg.strokeStyle = 'rgba(242,240,234,.14)';
    rg.lineWidth = 1;
    rg.beginPath();
    rg.arc(c, c, 5 * sc, 0, 7);
    rg.stroke();
    rg.setLineDash([]);
    rg.fillStyle = '#171c24';
    rg.beginPath();
    rg.arc(c, c, R * sc, 0, 7);
    rg.fill();
    rg.strokeStyle = 'rgba(242,240,234,.8)';
    rg.lineWidth = 2;
    rg.beginPath();
    rg.arc(c, c, R * sc, 0, 7);
    rg.stroke();
    const P = (k: number, b: number, q: number) => match!.poses[k * 8 + b * 4 + q];
    const pos = (b: number) => {
      const x = P(i0, b, 0) + (P(i1, b, 0) - P(i0, b, 0)) * fr,
        y = P(i0, b, 1) + (P(i1, b, 1) - P(i0, b, 1)) * fr;
      let da = P(i1, b, 2) - P(i0, b, 2);
      if (da > Math.PI) da -= 2 * Math.PI;
      if (da < -Math.PI) da += 2 * Math.PI;
      return { x, y, a: P(i0, b, 2) + da * fr, alive: P(i1, b, 3) > 0 };
    };
    const toS = (x: number, y: number) => [c + x * sc, c - y * sc];
    const colors = match.mySlot === 0 ? ['#f2f0ea', match.oppColor] : [match.oppColor, '#f2f0ea'];
    // trails, last 2 seconds
    for (let b = 0; b < 2; b++) {
      rg.strokeStyle = colors[b];
      rg.lineWidth = 1.5;
      for (let k = Math.max(0, i0 - 120); k < i0; k += 4) {
        const a0 = toS(P(k, b, 0), P(k, b, 1)),
          a1 = toS(P(Math.min(i0, k + 4), b, 0), P(Math.min(i0, k + 4), b, 1));
        rg.globalAlpha = 0.5 * (1 - (i0 - k) / 120);
        rg.beginPath();
        rg.moveTo(a0[0], a0[1]);
        rg.lineTo(a1[0], a1[1]);
        rg.stroke();
      }
    }
    rg.globalAlpha = 1;
    const bots = [pos(0), pos(1)],
      meB = bots[match.mySlot],
      opB = bots[1 - match.mySlot];
    // memory features 33-35: opponent direction (sin, cos) and distance / 10
    const acts = match.acts[frameAt(t)][0];
    if (meB.alive && opB.alive) {
      const turn = acts[2] * 10 * 0.4,
        beta = Math.atan2(acts[33], acts[34]),
        d = acts[35] * 10,
        ang = meB.a + turn + beta;
      const gx = meB.x + Math.cos(ang) * d,
        gy = meB.y + Math.sin(ang) * d,
        [sx, sy] = toS(gx, gy),
        [ox, oy] = toS(opB.x, opB.y);
      rg.strokeStyle = 'rgba(255,106,61,.85)';
      rg.setLineDash([2, 3]);
      rg.lineWidth = 1;
      rg.beginPath();
      rg.moveTo(ox, oy);
      rg.lineTo(sx, sy);
      rg.stroke();
      rg.beginPath();
      rg.arc(sx, sy, 0.43 * sc, 0, 7);
      rg.stroke();
      rg.setLineDash([]);
    }
    bots.forEach((b, k) => {
      const [x, y] = toS(b.x, b.y);
      rg.globalAlpha = b.alive ? 1 : 0.35;
      rg.fillStyle = colors[k];
      rg.beginPath();
      rg.arc(x, y, 0.43 * sc, 0, 7);
      rg.fill();
      rg.strokeStyle = '#0b0d10';
      rg.lineWidth = 2;
      rg.beginPath();
      rg.moveTo(x, y);
      rg.lineTo(x + Math.cos(b.a) * 0.43 * sc, y - Math.sin(b.a) * 0.43 * sc);
      rg.stroke();
    });
    rg.globalAlpha = 1;
  }

  function drawScrub() {
    const w = scrubCv.clientWidth,
      h = scrubCv.clientHeight;
    if (!w || !h || !match) return;
    scrubCv.width = Math.round(w * dpr);
    scrubCv.height = Math.round(h * dpr);
    const s = scrubCv.getContext('2d')!;
    s.setTransform(dpr, 0, 0, dpr, 0, 0);
    s.clearRect(0, 0, w, h);
    const n = match.acts.length,
      mid = h / 2;
    for (let k = 0; k < n; k++) {
      const o = match.acts[k][3],
        drive = (o[0] + o[1]) / 2,
        x = (k / Math.max(1, n - 1)) * w;
      if (match.acts[k][0][30] > 0) {
        s.fillStyle = 'rgba(242,240,234,.07)';
        s.fillRect(x, 0, Math.max(1, w / n + 0.5), h);
      }
      s.fillStyle = drive >= 0 ? 'rgba(255,106,61,.55)' : 'rgba(90,169,230,.55)';
      const len = Math.abs(drive) * (mid - 2);
      s.fillRect(x, drive >= 0 ? mid - len : mid, Math.max(1, w / n), len);
    }
  }

  function renderReadout() {
    if (!match || !net) return;
    const acts = match.acts[frameAt(t)],
      s = sel(),
      base = acts[3];
    card.hidden = s < 0 || !ablate;
    if (s >= 0 && ablate) {
      const row = (label: string, k: number) =>
        `<div><dt>${label}</dt><dd>${sgn(base[k])} <span>→</span> ${sgn(ablate![3][k])}</dd></div>`;
      card.innerHTML = `<p class="mn-ro-kicker">${esc(groupOf(s).name)}</p><h4>${esc(fullName(s))}<b>${sgn(acts[0][s])}</b></h4><p>${esc(helpOf(s))}</p>
        <p class="mn-ro-note">Wheel powers now, and with this input set to zero:</p><dl>${row('Left', 0)}${row('Right', 1)}</dl>`;
    }
    const rows: { i: number; l: number; r: number; size: number }[] = [];
    for (let i = 0; i < 36; i++) {
      if (Math.abs(acts[0][i]) < 1e-6) continue;
      const x = acts[0].slice();
      x[i] = 0;
      const o = forwardAll(net.layers, x)[3];
      rows.push({
        i,
        l: base[0] - o[0],
        r: base[1] - o[1],
        size: Math.abs(base[0] - o[0]) + Math.abs(base[1] - o[1]),
      });
    }
    rows.sort((p, q) => q.size - p.size);
    const push = (wheel: string, v: number) =>
      `<b class="${Math.abs(v) < 0.005 ? '' : v > 0 ? 'pos' : 'neg'}">${wheel} ${sgn(v)}</b>`;
    readout.innerHTML = `<h4>Pushing the wheels right now</h4><ol>${rows
      .slice(0, 5)
      .map(
        (r) =>
          `<li><span>${esc(fullName(r.i))}${r.i >= 15 ? ' <em>memory</em>' : ''}</span>${push('L', r.l)}${push('R', r.r)}</li>`,
      )
      .join(
        '',
      )}</ol><p class="mn-ro-note">How much power that input is adding to each wheel: the power now, minus the power with the input set to zero.</p>`;
  }

  function setTime(next: number, now = performance.now()) {
    if (!match) return;
    t = Math.max(0, Math.min(match.time, next));
    const f = frameAt(t);
    if (f !== shownFrame) onFrameChange(f, now);
    scrub.value = String(f);
    clock.textContent = `${secs(t)} s`;
  }

  function loop(now: number) {
    raf = 0;
    if (dead || !visible) return;
    const dt = Math.min(0.05, (now - last) / 1000 || 0);
    last = now;
    if (match && playing) {
      if (t >= match.time) {
        if (!holdUntil) holdUntil = now + 2600;
        else if (now > holdUntil) {
          holdUntil = 0;
          shownFrame = -1;
          setTime(0, now);
        }
      } else setTime(t + dt * speed, now);
    }
    drawNet(now);
    drawRing();
    if (playing || pulses.length) raf = requestAnimationFrame(loop);
  }
  const kick = () => {
    if (!raf && visible && !dead) {
      last = performance.now();
      raf = requestAnimationFrame(loop);
    }
  };
  const redraw = () => {
    drawNet(performance.now());
    drawRing();
  };

  function setPlaying(p: boolean) {
    playing = p;
    playBtn.textContent = p ? 'Pause' : 'Play';
    playBtn.setAttribute('aria-label', p ? 'Pause' : 'Play');
    if (p) {
      if (match && frameAt(t) >= match.acts.length - 1) setTime(0);
      kick();
    } else {
      renderReadout();
    }
  }
  function select(i: number, pin: boolean) {
    if (pin) pinned = pinned === i ? -1 : i;
    else hover = i;
    inpEls.forEach((el) => el.classList.toggle('on', +el.dataset.i! === sel()));
    inpEls.forEach((el) => el.setAttribute('aria-pressed', String(+el.dataset.i! === pinned)));
    stage.classList.toggle('mn-focus', sel() >= 0);
    shownFrame = -1;
    setTime(t);
    renderReadout();
    if (pin)
      say.textContent = pinned < 0 ? '' : card.innerText.replaceAll('→', 'to').replace(/\s+/g, ' ');
    if (!raf) redraw();
  }

  let loadTok = 0,
    shownPick = 0;
  const mark = (k: number) =>
    sec.querySelectorAll<HTMLButtonElement>('.mn-pick').forEach((b, j) => {
      b.classList.toggle('on', j === k);
      b.setAttribute('aria-pressed', String(j === k));
    });
  async function loadMatch(k: number) {
    const p = picks[k];
    if (!p || !net) return;
    const tok = ++loadTok; // only the latest pick may show
    mark(k);
    result.textContent = 'Simulating the match';
    try {
      const m = await simulate(data, net, p);
      if (dead || tok !== loadTok) return;
      match = m;
      shownPick = k;
      shownFrame = -1;
      holdUntil = 0;
      pulses.length = 0;
      scrub.max = String(m.acts.length - 1);
      sec.querySelector('.mn-oppname')!.textContent = m.oppName;
      (sec.querySelector('.mn-dot.opp') as HTMLElement).style.background = m.oppColor;
      result.textContent =
        m.winner === null
          ? `Draw after ${secs(m.time)} s`
          : m.winner === m.mySlot
            ? `My network won at ${secs(m.time)} s`
            : `${m.oppName} won at ${secs(m.time)} s`;
      drawScrub();
      // reduced motion: show the frame where the contact timer is highest
      let start = 0;
      if (reduce) {
        let best = -1;
        m.acts.forEach((a, j) => {
          if (a[0][30] > best) {
            best = a[0][30];
            start = j / 20;
          }
        });
      }
      setTime(start);
      redraw();
      if (playing) kick();
    } catch (err) {
      if (dead || tok !== loadTok) return;
      result.textContent = failed('Could not load this match.', err);
      if (match) mark(shownPick); // the match before it is still on screen
    }
  }

  const onPick = (e: Event) => {
    const b = (e.target as HTMLElement).closest<HTMLButtonElement>('.mn-pick');
    if (b) loadMatch(+b.dataset.k!);
  };
  sec.querySelector('.mn-picks')!.addEventListener('click', onPick);
  playBtn.addEventListener('click', () => setPlaying(!playing));
  scrub.addEventListener('input', () => {
    if (!match) return;
    const at = +scrub.value;
    if (playing) setPlaying(false); // the arrow keys stop it too, or it would run on past them
    holdUntil = 0;
    setTime(at / 20 + 0.001);
    if (!raf) redraw();
  });
  scrub.addEventListener('pointerdown', () => {
    if (playing) setPlaying(false);
  });
  inpEls.forEach((el) => {
    const i = +el.dataset.i!;
    el.addEventListener('pointerenter', () => select(i, false));
    el.addEventListener('pointerleave', () => select(-1, false));
    el.addEventListener('focus', () => select(i, false));
    el.addEventListener('blur', () => select(-1, false));
    el.addEventListener('click', () => select(i, true));
  });
  const nearestInput = (e: PointerEvent) => {
    const r = cv.getBoundingClientRect(),
      x = e.clientX - r.left,
      y = e.clientY - r.top;
    if (x > xs[0] + 18 || !ys[0]) return -1;
    let best = -1,
      bd = 1e9;
    ys[0].forEach((yy, i) => {
      const d = Math.abs(yy - y);
      if (d < bd) {
        bd = d;
        best = i;
      }
    });
    return bd <= (compact ? 7 : 9) ? best : -1;
  };
  const onMove = (e: PointerEvent) => {
    if (e.pointerType !== 'mouse') return;
    const i = nearestInput(e);
    if (i !== hover) select(i, false);
    cv.style.cursor = i >= 0 ? 'pointer' : '';
  };
  const onLeave = () => {
    if (hover >= 0) select(-1, false);
  };
  const onClick = (e: PointerEvent) => {
    const i = nearestInput(e);
    if (i >= 0) select(i, true);
    else if (pinned >= 0) select(pinned, true);
  };
  cv.addEventListener('pointermove', onMove);
  cv.addEventListener('pointerleave', onLeave);
  cv.addEventListener('click', onClick as EventListener);
  const onKey = (e: KeyboardEvent) => {
    if (e.key === 'Escape' && pinned >= 0) select(pinned, true);
  };
  sec.addEventListener('keydown', onKey);

  let sized = 0;
  const ro = new ResizeObserver(() => {
    cancelAnimationFrame(sized);
    sized = requestAnimationFrame(() => {
      layout();
      drawScrub();
      drawRing();
    });
  });
  ro.observe(stage);
  ro.observe(ringCv);
  const io = new IntersectionObserver(
    (es) => {
      visible = es.some((e) => e.isIntersecting);
      if (visible) kick();
    },
    { rootMargin: '80px' },
  );
  io.observe(sec.querySelector('.mn-live')!);

  (async () => {
    try {
      if (!me) throw new Error('my entry is missing from the data');
      net = (await loadBot(me)) as Net;
      if (dead) return;
      stage.querySelector('.mn-loading')!.remove();
      stage.classList.add('mn-ready');
      layout();
      await loadMatch(0);
    } catch (err) {
      const l = stage.querySelector('.mn-loading');
      if (l) l.textContent = failed('Could not load my network.', err);
    }
  })();
  if (reduce) setPlaying(false);

  return () => {
    dead = true;
    cancelAnimationFrame(raf);
    cancelAnimationFrame(sized);
    ro.disconnect();
    io.disconnect();
    sec.removeEventListener('keydown', onKey);
  };
}

// evolution strategy demo: the real update rule on a made-up 2D score
function mountES(sec: HTMLElement, reduce: boolean): () => void {
  const cv = sec.querySelector<HTMLCanvasElement>('.mn-es-canvas')!,
    g = cv.getContext('2d')!,
    steps = [...sec.querySelectorAll<HTMLElement>('.mn-steps li')];
  const genEl = sec.querySelector<HTMLElement>('.mn-es-gen')!,
    lineEl = sec.querySelector<HTMLElement>('.mn-es-line')!,
    sigEl = sec.querySelector<HTMLElement>('.mn-es-sigma')!;
  // a broad hill, a high peak and a decoy
  const score = (x: number, y: number) =>
    1.0 * Math.exp(-((x - 0.5) ** 2 + (y - 0.42) ** 2) / 0.07) +
    0.55 * Math.exp(-((x + 0.42) ** 2 + (y - 0.5) ** 2) / 0.05) +
    0.5 * Math.exp(-((x - 0.05) ** 2 + (y + 0.15) ** 2) / 0.45) -
    0.12 * (x * x + y * y);
  let seed = 7;
  const rnd = () => {
    seed = (seed * 16807) % 2147483647;
    return seed / 2147483647;
  };
  const normal = () =>
    Math.sqrt(-2 * Math.log(Math.max(1e-9, rnd()))) * Math.cos(2 * Math.PI * rnd());
  type Line = {
    name: string;
    th: [number, number];
    m: [number, number];
    v: [number, number];
    n: number;
    trail: [number, number][];
  };
  const starts: [number, number][] = [
    [-0.68, -0.62],
    [0.72, -0.58],
  ];
  const fresh = (): Line[] =>
    starts.map((s, k) => ({
      name: k ? 'line B' : 'line A',
      th: [s[0], s[1]],
      m: [0, 0],
      v: [0, 0],
      n: 0,
      trail: [[s[0], s[1]]],
    }));
  let lines = fresh(),
    gen = 0,
    cur: {
      line: Line;
      sigma: number;
      pts: { x: number; y: number; rank: number }[];
      next: [number, number];
    } | null = null;
  const SIG = [0.025, 0.055, 0.1, 0.18];
  function generation() {
    gen++;
    const line = lines[(gen - 1) % 2],
      sigma = SIG[gen % 4],
      vis = sigma * 2.2,
      dirs: [number, number][] = [];
    for (let i = 0; i < 24; i++) dirs.push([normal(), normal()]);
    const pts: { x: number; y: number; f: number; rank: number }[] = [];
    dirs.forEach((d) =>
      [1, -1].forEach((sn) => {
        const x = line.th[0] + sn * vis * d[0],
          y = line.th[1] + sn * vis * d[1];
        pts.push({ x, y, f: score(x, y) + (rnd() - 0.5) * 0.03, rank: 0 });
      }),
    );
    const order = pts.map((_, i) => i).sort((a, b) => pts[a].f - pts[b].f);
    order.forEach((idx, r) => (pts[idx].rank = r / (pts.length - 1) - 0.5));
    const grad: [number, number] = [0, 0];
    dirs.forEach((d, i) => {
      const w = pts[2 * i].rank - pts[2 * i + 1].rank;
      grad[0] += (w * d[0]) / (24 * vis);
      grad[1] += (w * d[1]) / (24 * vis);
    });
    line.n++;
    const lr = 0.055,
      next: [number, number] = [0, 0];
    for (let j = 0; j < 2; j++) {
      line.m[j] = 0.9 * line.m[j] + 0.1 * grad[j];
      line.v[j] = 0.999 * line.v[j] + 0.001 * grad[j] ** 2;
      next[j] = Math.max(
        -0.95,
        Math.min(
          0.95,
          line.th[j] +
            (lr * (line.m[j] / (1 - 0.9 ** line.n))) /
              (Math.sqrt(line.v[j] / (1 - 0.999 ** line.n)) + 1e-8),
        ),
      );
    }
    cur = { line, sigma, pts, next };
    genEl.textContent = `generation ${gen}`;
    lineEl.textContent = line.name;
    sigEl.textContent = `σ ${sigma}`;
  }
  function commit() {
    if (!cur) return;
    cur.line.th = cur.next;
    cur.line.trail.push([cur.next[0], cur.next[1]]);
    if (gen >= 64) {
      lines = fresh();
      gen = 0;
    }
  }

  let W = 0,
    H = 0,
    dpr = 1,
    bg: HTMLCanvasElement | null = null;
  const X = (x: number) => W / 2 + x * (W / 2 - 10),
    Y = (y: number) => H / 2 - y * (H / 2 - 10);
  function size() {
    W = cv.clientWidth;
    H = cv.clientHeight;
    if (!W || !H) return;
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    cv.width = Math.round(W * dpr);
    cv.height = Math.round(H * dpr);
    bg = document.createElement('canvas');
    bg.width = cv.width;
    bg.height = cv.height;
    const b = bg.getContext('2d')!,
      img = b.createImageData(bg.width, bg.height);
    const band = (px: number, py: number) =>
      Math.floor(
        (score((px / dpr - W / 2) / (W / 2 - 10), -(py / dpr - H / 2) / (H / 2 - 10)) + 0.3) * 9,
      );
    const prev = new Int16Array(bg.width);
    for (let py = 0; py < bg.height; py++) {
      let left = band(0, py);
      for (let px = 0; px < bg.width; px++) {
        const v = band(px, py);
        const edge = (px && v !== left) || (py && v !== prev[px]);
        prev[px] = v;
        left = v;
        if (edge) {
          const o = (py * bg.width + px) * 4,
            hot = Math.min(1, Math.max(0, v / 11));
          img.data[o] = 242 + (255 - 242) * hot;
          img.data[o + 1] = 240 - (240 - 106) * hot;
          img.data[o + 2] = 234 - (234 - 61) * hot;
          img.data[o + 3] = 55 + 95 * hot;
        }
      }
    }
    b.putImageData(img, 0, 0);
  }
  function draw(phase: number, u: number) {
    if (!W) return;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, W, H);
    if (bg) g.drawImage(bg, 0, 0, W, H);
    for (const l of lines) {
      g.strokeStyle = 'rgba(242,240,234,.5)';
      g.lineWidth = 1.2;
      g.beginPath();
      l.trail.forEach(([x, y], i) => (i ? g.lineTo(X(x), Y(y)) : g.moveTo(X(x), Y(y))));
      g.stroke();
      g.fillStyle = 'rgba(242,240,234,.9)';
      const [hx, hy] = l.th;
      g.beginPath();
      g.arc(X(hx), Y(hy), 3.5, 0, 7);
      g.fill();
    }
    if (!cur) return;
    const { line, pts, next } = cur,
      cx = X(line.th[0]),
      cy = Y(line.th[1]);
    const ease = (v: number) => 1 - Math.pow(1 - Math.max(0, Math.min(1, v)), 3);
    const spread =
      phase === 0 ? ease(u) : phase >= 3 ? 1 - ease(u * 1.4) * (phase === 4 ? 1 : 0.0) : 1;
    pts.forEach((p, i) => {
      const x = cx + (X(p.x) - cx) * spread,
        y = cy + (Y(p.y) - cy) * spread;
      let col = 'rgba(242,240,234,.75)',
        r = 2.4;
      if (phase === 1) {
        const fl = 0.45 + 0.55 * Math.abs(Math.sin(u * 9 + i));
        col = `rgba(242,240,234,${fl.toFixed(2)})`;
      }
      if (phase >= 2) {
        const k = p.rank * 2,
          a = phase === 4 ? Math.max(0, 1 - u * 1.6) : phase === 2 ? ease(u * 1.5) : 1;
        col = rgba(k >= 0 ? POS : NEG, (0.35 + 0.65 * Math.abs(k)) * a + (1 - a) * 0.2);
        r = 2 + Math.abs(k) * 2;
      }
      if (phase === 0) {
        g.strokeStyle = 'rgba(242,240,234,.1)';
        g.lineWidth = 0.6;
        g.beginPath();
        g.moveTo(cx, cy);
        g.lineTo(x, y);
        g.stroke();
      }
      g.fillStyle = col;
      g.beginPath();
      g.arc(x, y, r, 0, 7);
      g.fill();
    });
    g.strokeStyle = 'rgba(255,106,61,.9)';
    g.lineWidth = 1.5;
    g.beginPath();
    g.arc(cx, cy, 6, 0, 7);
    g.stroke();
    if (phase >= 3) {
      const k = phase === 3 ? ease(u) : 1,
        nx = cx + (X(next[0]) - cx) * k,
        ny = cy + (Y(next[1]) - cy) * k;
      g.strokeStyle = 'rgba(255,106,61,.95)';
      g.lineWidth = 2;
      g.beginPath();
      g.moveTo(cx, cy);
      g.lineTo(nx, ny);
      g.stroke();
      const a = Math.atan2(ny - cy, nx - cx);
      if (Math.hypot(nx - cx, ny - cy) > 4) {
        g.fillStyle = 'rgba(255,106,61,.95)';
        g.beginPath();
        g.moveTo(nx, ny);
        g.lineTo(nx - 7 * Math.cos(a - 0.45), ny - 7 * Math.sin(a - 0.45));
        g.lineTo(nx - 7 * Math.cos(a + 0.45), ny - 7 * Math.sin(a + 0.45));
        g.closePath();
        g.fill();
      }
    }
  }

  const DUR = [700, 650, 600, 750, 380],
    TOTAL = DUR.reduce((a, b) => a + b, 0);
  let raf = 0,
    visible = false,
    t0 = 0,
    lastPhase = -1,
    dead = false;
  const mark = (p: number) => steps.forEach((li, i) => li.classList.toggle('on', i === p));
  function loop(now: number) {
    raf = 0;
    if (dead || !visible) return;
    let e = now - t0;
    if (e >= TOTAL) {
      commit();
      generation();
      t0 = now;
      e = 0;
    }
    let p = 0,
      acc = 0;
    while (p < 4 && e >= acc + DUR[p]) {
      acc += DUR[p];
      p++;
    }
    if (p !== lastPhase) {
      lastPhase = p;
      mark(p);
    }
    draw(p, (e - acc) / DUR[p]);
    raf = requestAnimationFrame(loop);
  }
  const ro = new ResizeObserver(() => {
    size();
    if (reduce || !raf) draw(reduce ? 3 : lastPhase < 0 ? 3 : lastPhase, 1);
  });
  ro.observe(cv);
  if (reduce) {
    for (let i = 0; i < 27; i++) {
      generation();
      if (i < 26) commit();
    }
    size();
    draw(3, 1);
    return () => {
      dead = true;
      ro.disconnect();
    };
  }
  generation();
  sec.querySelector('.mn-es')!.classList.add('mn-playing');
  const io = new IntersectionObserver(
    (es) => {
      visible = es.some((x) => x.isIntersecting);
      if (visible && !raf) {
        t0 = performance.now();
        raf = requestAnimationFrame(loop);
      }
    },
    { threshold: 0.2 },
  );
  io.observe(cv);
  return () => {
    dead = true;
    cancelAnimationFrame(raf);
    ro.disconnect();
    io.disconnect();
  };
}

// training chart
function mountChart(sec: HTMLElement, reduce: boolean): () => void {
  const host = sec.querySelector<HTMLElement>('.mn-chart-svg')!,
    fig = sec.querySelector<HTMLElement>('.mn-chart')!;
  function build() {
    const pad = getComputedStyle(host),
      W = host.clientWidth - parseFloat(pad.paddingLeft) - parseFloat(pad.paddingRight);
    if (W <= 0) return;
    const narrow = W < 560,
      H = narrow ? 300 : 340;
    const L = narrow ? 40 : 52,
      R = W - (narrow ? 8 : 16),
      top0 = 18,
      top1 = narrow ? 170 : 200,
      bot0 = top1 + 40,
      bot1 = H - 26;
    const x = (gen: number) => L + (gen / GENERATIONS) * (R - L),
      yc = (s: number) => top1 - ((s - 0.2) / 0.8) * (top1 - top0),
      yf = (f: number) => bot1 - ((f + 0.4) / 1.5) * (bot1 - bot0);
    const champ = CHAMP.map((v, i) => `${x(i * 20).toFixed(1)},${yc(v / 1000).toFixed(1)}`).join(
      ' ',
    );
    const fit = FIT.map(
      (v, i) => `${x(Math.min(GENERATIONS, i * 40 + 20)).toFixed(1)},${yf(v / 1000).toFixed(1)}`,
    ).join(' ');
    const ticks = narrow ? [0, 2000, 4000, 6000] : [0, 1000, 2000, 3000, 4000, 5000, 6000];
    const promo = PROMOTIONS.map(([gen]) => {
      const after = CHAMP[Math.min(CHAMP.length - 1, gen / 20 + 1)] / 1000;
      return `<line x1="${x(gen)}" x2="${x(gen)}" y1="${top0}" y2="${bot1}" class="mn-c-pl"/><circle cx="${x(gen)}" cy="${yc(after)}" r="4" class="mn-c-pd"/>`;
    }).join('');
    host.innerHTML = `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" aria-hidden="true">
      ${[0.25, 0.5, 0.75, 1].map((s) => `<line x1="${L}" x2="${R}" y1="${yc(s)}" y2="${yc(s)}" class="mn-c-grid"/><text x="${L - 8}" y="${yc(s) + 4}" text-anchor="end" class="mn-c-t">${s * 100}%</text>`).join('')}
      ${[0, 0.5, 1].map((f) => `<line x1="${L}" x2="${R}" y1="${yf(f)}" y2="${yf(f)}" class="mn-c-grid${f === 0 ? ' zero' : ''}"/><text x="${L - 8}" y="${yf(f) + 4}" text-anchor="end" class="mn-c-t">${f === 0 ? '0' : sgn(f, 1)}</text>`).join('')}
      ${promo}
      <polyline points="${fit}" class="mn-c-fit" pathLength="1"/>
      <polyline points="${champ}" class="mn-c-champ" pathLength="1"/>
      ${ticks.map((gen) => `<text x="${x(gen)}" y="${H - 6}" text-anchor="${gen === 0 ? 'start' : 'middle'}" class="mn-c-t">${fmt(gen)}</text>`).join('')}
      <text x="${R}" y="${yc(0.5) - 8}" text-anchor="end" class="mn-c-k">Champion score on fresh positions</text>
      <text x="${x(5920)}" y="${yc(1) - 10}" text-anchor="middle" class="mn-c-e">entered</text>
      <text x="${L + 6}" y="${bot0 - 10}" class="mn-c-k">Practice score</text>
    </svg>`;
  }
  const ro = new ResizeObserver(build);
  ro.observe(host);
  build();
  // animate once on first view, then just redraw on resize
  if (reduce || !('IntersectionObserver' in window)) {
    fig.classList.add('mn-drawn');
    return () => ro.disconnect();
  }
  let timer = 0;
  const io = new IntersectionObserver(
    (es) => {
      if (!es.some((e) => e.isIntersecting)) return;
      io.disconnect();
      fig.classList.add('mn-draw');
      timer = window.setTimeout(() => fig.classList.add('mn-drawn'), 2600);
    },
    { threshold: 0.35 },
  );
  io.observe(host);
  return () => {
    ro.disconnect();
    io.disconnect();
    clearTimeout(timer);
  };
}
