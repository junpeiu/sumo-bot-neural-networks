import { type Data, esc } from '../data';
import { METHOD } from '../content';
import { type Cleanup } from '../ui/shared';
import { myNetworkMarkup, mountMyNetwork } from './my-network';
import { mountToc } from '../ui/toc';

export function method(app: HTMLElement, data: Data): Cleanup {
  // a model's name does not break after its hyphen (the added character has no width)
  const text = (x: string) => esc(x).replace(/GPT-(?=\d)/g, 'GPT-\u2060');
  const li = (xs: string[]) => xs.map((x) => `<li>${text(x)}</li>`).join('');
  // the contents list is built from the h2s
  app.innerHTML = `<div class="page method-page"><header class="method-head"><h1>Method</h1><p class="lede">${esc(METHOD.intro)} How each network was built and trained is on its own page under <a class="link" href="#/bots">Bots</a>.</p></header>
    <nav class="toc" aria-label="On this page"><p class="toc-title">On this page</p><ol></ol></nav>
    <div class="method-body">
    ${METHOD.sections.map((sec) => `<h2>${esc(sec.title)}</h2><ul class="plain">${li(sec.items)}</ul>`).join('')}
    ${myNetworkMarkup(data)}
    <h2>${esc(METHOD.evolution.title)}</h2><p>${esc(METHOD.evolution.intro)}</p><ol class="plain">${li(METHOD.evolution.steps)}</ol><p>${esc(METHOD.evolution.outro)}</p>
    <h2>${esc(METHOD.reinforcement.title)}</h2><p>${esc(METHOD.reinforcement.intro)}</p><ol class="plain">${li(METHOD.reinforcement.steps)}</ol><p>${esc(METHOD.reinforcement.outro)}</p>
    <p class="fine">Results generated ${esc(new Date(data.generated).toLocaleDateString('en-GB', { year: 'numeric', month: 'long', day: 'numeric' }))}.</p></div></div>`;
  const stopNet = mountMyNetwork(app, data),
    stopToc = mountToc(app.querySelector<HTMLElement>('.method-page')!);
  return () => {
    stopNet();
    stopToc();
  };
}
