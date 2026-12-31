// Link previews need full web addresses. SITE_URL overrides the published site's own address.
import type { Plugin } from 'vite';

const SITE = 'https://sumo-bot-neural-networks.junpei-urataa.workers.dev';

export function siteUrl(): Plugin {
  const env = process.env,
    full = (at = '') => at && `${/^https?:/.test(at) ? '' : 'https://'}${at}`.replace(/\/$/, ''),
    home = full(env.SITE_URL || env.VERCEL_PROJECT_PRODUCTION_URL || SITE);
  return {
    name: 'site-url',
    apply: 'build',
    transformIndexHtml: {
      order: 'post',
      handler(html) {
        return html
          .replaceAll('content="./og.jpg"', `content="${home}/og.jpg"`)
          .replace(
            '<meta property="og:type"',
            `<link rel="canonical" href="${home}/" />\n<meta property="og:url" content="${home}/" />\n<meta property="og:type"`,
          );
      },
    },
  };
}
