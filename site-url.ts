// Link previews need full web addresses. The host tells the build its address; SITE_URL overrides it.
import type { Plugin } from 'vite';

export function siteUrl(): Plugin {
  const env = process.env,
    full = (at = '') => at && `${/^https?:/.test(at) ? '' : 'https://'}${at}`.replace(/\/$/, ''),
    home = full(env.SITE_URL || env.VERCEL_PROJECT_PRODUCTION_URL),
    // Cloudflare gives this one deployment's address: right for the picture, not for the canonical link
    files = home || full(env.CF_PAGES_URL);
  return {
    name: 'site-url',
    apply: 'build',
    transformIndexHtml: {
      order: 'post',
      handler(html) {
        if (files) html = html.replaceAll('content="./og.jpg"', `content="${files}/og.jpg"`);
        if (home)
          html = html.replace(
            '<meta property="og:type"',
            `<link rel="canonical" href="${home}/" />\n<meta property="og:url" content="${home}/" />\n<meta property="og:type"`,
          );
        return html;
      },
    },
  };
}
