import { defineConfig } from 'vite';
import { preload } from './preload.ts';
import { siteUrl } from './site-url.ts';
import { words } from './words.ts';
// public/ holds the tournament data, networks, film and 3D world; it is served at the site root.
export default defineConfig({ base: './', publicDir: 'public', build: { outDir: 'dist', emptyOutDir: true, chunkSizeWarningLimit: 900 }, plugins: [words('public'), siteUrl(), preload()] });
