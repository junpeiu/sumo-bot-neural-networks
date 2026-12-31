// the all-time record of visitors against each robot, and a count of page views. both live in a
// Supabase project made with showcase/database/setup.sql.
// paste its project URL and its publishable key here. the publishable key is meant to be public,
// the secret key must never be put here. while either is empty, nothing is sent or shown
const PROJECT = {
  url: 'https://aegotoxcfarhutwdabhx.supabase.co',
  key: 'sb_publishable_h6niZ7yTNt0fsaksJW_3wA_xDT79I_V',
};

const env = import.meta.env,
  url = ((env.VITE_SUPABASE_URL as string) || PROJECT.url).replace(/\/+$/, ''),
  key = (env.VITE_SUPABASE_KEY as string) || PROJECT.key;
export const connected = !!url && !!key;
// on your own computer the record is read but nothing is added to it
const rehearsal = /^(localhost|127\.0\.0\.1|\[::1\])$/.test(location.hostname) && !env.VITE_COUNT;

export type Record3 = [number, number, number]; // wins, draws, losses, for the visitors
const isRecord = (v: unknown): v is Record3 =>
  Array.isArray(v) && v.length === 3 && v.every((n) => Number.isInteger(n) && n >= 0);

async function call(name: string, body: object, wait: number): Promise<unknown> {
  const res = await fetch(`${url}/rest/v1/rpc/${name}`, {
    method: 'POST',
    headers: { apikey: key, 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    keepalive: true, // still arrives if the page is closed right after
    credentials: 'omit',
    signal: AbortSignal.timeout(wait),
  });
  if (!res.ok) throw new Error(`${name}: ${res.status}`);
  const text = await res.text();
  return text ? JSON.parse(text) : null;
}

// the record against every robot, or null if it cannot be had
let all: Promise<Map<string, Record3> | null> | null = null;
export function readRecord(): Promise<Map<string, Record3> | null> {
  if (!connected) return Promise.resolve(null);
  return (all ??= call('drive_record', {}, 8000).then(
    (r) =>
      new Map(Object.entries(r as object).filter((e): e is [string, Record3] => isRecord(e[1]))),
    () => {
      all = null; // ask again on the next visit to the page
      return null;
    },
  ));
}

export type Drive = {
  bot: string;
  net: string;
  controls: number;
  seed: number;
  side: number;
  result: 'win' | 'draw' | 'loss';
  ticks: number;
  log: string;
};
// adds a match and gives the record with it in, or null if it could not be added
export async function recordDrive(d: Drive): Promise<Record3 | null> {
  if (!connected) return null;
  const known = await readRecord();
  try {
    let now: unknown;
    if (rehearsal) {
      const r: Record3 = [...(known?.get(d.bot) ?? ([0, 0, 0] as Record3))];
      r[['win', 'draw', 'loss'].indexOf(d.result)]++;
      now = r;
    } else now = await call('record_drive', d, 10000);
    if (!isRecord(now)) return null;
    known?.set(d.bot, now);
    return now;
  } catch {
    return null;
  }
}

// page views. nothing is stored on the visitor's device and nothing sent says who they are, so
// the same person coming back tomorrow cannot be recognised
const nav = navigator as Navigator & { globalPrivacyControl?: boolean };
const counting =
  connected &&
  !rehearsal &&
  !nav.webdriver && // automated browsers
  !nav.globalPrivacyControl &&
  nav.doNotTrack !== '1';
const device = () =>
  !matchMedia('(pointer: coarse)').matches
    ? 'computer'
    : Math.min(screen.width, screen.height) < 600
      ? 'phone'
      : 'tablet';
// the site this visit came from: ?utm_source= in the link, or else the page that linked here
function source() {
  const tagged = new URLSearchParams(location.search).get('utm_source');
  try {
    const host = tagged || (document.referrer ? new URL(document.referrer).host : '');
    return host === location.host
      ? ''
      : host
          .toLowerCase()
          .replace(/^www\./, '')
          .replace(/[^a-z0-9.-]/g, '')
          .slice(0, 60);
  } catch {
    return '';
  }
}
let last = '';
export function countView(page: string) {
  if (!counting || page === last) return;
  const how = performance.getEntriesByType('navigation')[0] as PerformanceNavigationTiming,
    arrival = !last && how?.type === 'navigate'; // a reload is not a new visit
  last = page;
  call(
    'count_view',
    { page, source: arrival ? source() : '', device: device(), arrival },
    8000,
  ).catch(
    () => {}, // a missed count does not matter
  );
}
// something that happened on a page, counted like a view
export function countEvent(name: string) {
  if (counting)
    call('count_view', { page: name, source: '', device: device(), arrival: false }, 8000).catch(
      () => {},
    );
}
