// the visitor's own record from the Drive page, kept in this browser
export type Tally = Record<string, [number, number, number]>; // wins, draws, losses per opponent
const STORE = 'sumo-drive';
export const readTally = (): Tally => {
  try {
    const t = Object.entries(JSON.parse(localStorage.getItem(STORE) ?? '{}') ?? {});
    return Object.fromEntries(
      t.filter(([, v]) => Array.isArray(v) && v.length === 3 && v.every((n) => n >= 0)),
    ) as Tally;
  } catch {
    return {};
  }
};
export const saveTally = (t: Tally) => {
  try {
    localStorage.setItem(STORE, JSON.stringify(t));
  } catch {
    // private window: the record lasts until the page closes
  }
};
