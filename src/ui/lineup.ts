// the group picture on the Bots page: every robot in the ring, first place at the front.
// the picture and the place of each robot in it come from showcase/pathtrace/lineup.py
import { type Data, esc, loadLineup } from '../data';
import { nth } from './shared';

const SHAPES = ['wide', 'tall'] as const; // tall is for phones

export function mountLineup(box: HTMLElement, data: Data) {
  let gone = false;
  loadLineup().then(
    (pic) => {
      if (gone) return;
      box.innerHTML = SHAPES.map((shape) => {
        const { width, height, spots } = pic[shape];
        const files =
          shape === 'wide'
            ? 'src="./lineup/wide-1400.webp" srcset="./lineup/wide-1400.webp 1400w, ./lineup/wide-2400.webp 2400w" sizes="min(100vw, 1680px)"'
            : 'src="./lineup/tall.webp"';
        // the list under the picture has the same links, so these stay out of the tab order
        return `<div class="photo-${shape}" style="aspect-ratio:${width}/${height}"><img ${files} width="${width}" height="${height}" alt="" loading="lazy" />${spots
          .map((p) => {
            const e = data.byId.get(p.id),
              s = data.standings.find((x) => x.id === p.id);
            return e && s
              ? `<a class="spot" tabindex="-1" href="#/bot/${esc(e.id)}" style="left:${p.x}%;top:${p.y}%;width:${p.w}%;--bot:${esc(e.color)}"><span class="spot-tag"><i class="dot"></i>${esc(e.name)}<small>${nth(s.rank)}, ${s.pointsPct.toFixed(1)}%</small></span></a>`
              : '';
          })
          .join('')}</div>`;
      }).join('');
      for (const img of box.querySelectorAll('img')) {
        const show = () => img.parentElement!.classList.add('in');
        if (img.complete && img.naturalWidth) show();
        else img.addEventListener('load', show, { once: true });
        img.addEventListener('error', () => img.parentElement!.remove(), { once: true });
      }
    },
    () => box.remove(), // no picture, no gap
  );
  return () => {
    gone = true;
  };
}
