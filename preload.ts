// lets the browser fetch the results, the letters and the opened page's own code together with the
// main script, rather than after it has run. pages live in the hash, so a line of script picks them
import type { Plugin } from 'vite';

const DATA = [
  'index.json',
  'replays.json',
  'results/summary-open.json',
  'results/baselines-open.json',
  'results/intervals-open.json',
  'results/facing-open.json',
];
// address, its modules, and files that only this page needs
const PAGES: Record<string, { code: string[]; files?: string[] }> = {
  '': { code: [], files: ['film/first.webp'] },
  leaderboard: { code: ['pages/leaderboard'] },
  matches: {
    code: ['pages/matches'],
    files: ['results/roundrobin-open.json', 'results/practice-open.json'],
  },
  bots: { code: ['pages/bots'] },
  bot: { code: ['pages/bot'] },
  method: { code: ['pages/method'] },
  arena: { code: ['pages/arena', 'world/arena3d'], files: ['world/island.glb'] },
  drive: { code: ['pages/drive', 'world/arena3d'], files: ['world/island.glb'] },
};

export function preload(): Plugin {
  return {
    name: 'preload',
    apply: 'build',
    transformIndexHtml: {
      order: 'post',
      handler(html, { bundle = {} }) {
        const files = Object.values(bundle),
          chunks = files.filter((f) => f.type === 'chunk'),
          found = new Set<string>();
        // a module's chunk, the ones it imports, and their styles
        const collect = (name: string) => {
          const c = chunks.find((x) => x.fileName === name);
          if (!c || c.isEntry || found.has(name)) return;
          found.add(name);
          c.viteMetadata?.importedCss.forEach((css) => found.add(css));
          c.imports.forEach(collect);
        };
        const pages = Object.fromEntries(
          Object.entries(PAGES).map(([page, { code, files: extra = [] }]) => {
            found.clear();
            for (const m of code) {
              const c = chunks.find((x) => x.facadeModuleId?.endsWith(`/src/${m}.ts`));
              if (!c) throw new Error(`preload: nothing was built from ${m}.ts`);
              collect(c.fileName);
            }
            return [page, [...found, ...extra]];
          }),
        );
        const font = files.find((f) => f.fileName.endsWith('.woff2'))!.fileName;
        const link = `<link rel="preload" as="font" type="font/woff2" crossorigin href="./${font}" />`;
        // the results and the island are fetched here and read by data.ts, as Safari does not reuse a preload for them
        const script = `<script>{
  const pages = {__proto__:null,${JSON.stringify(pages).slice(1)};
  window.early = {};
  for (const f of [${DATA.map((f) => `'${f}'`)}, ...(pages[location.hash.replace(/^#\\//, '').split(/[/?]/)[0]] ?? [])]) {
    if (/json$|glb$/.test(f)) {
      (early[f] = fetch('./' + f)).catch(() => {});
      continue;
    }
    const l = document.createElement('link'), as = { css: 'style', webp: 'image' }[f.split('.').pop()];
    l.rel = as ? 'preload' : 'modulepreload';
    if (as) l.as = as;
    if (as === 'image') l.fetchPriority = 'high';
    else l.crossOrigin = '';
    l.href = './' + f;
    document.head.append(l);
  }
}</script>`;
        return html.replace('<title>', `${link}\n${script}\n<title>`);
      },
    },
  };
}
