// the arena code, so replays run the same as in the tournament
export * from '../../engine/simulation';
import { MEMORY_NAMES as NAMES } from '../../engine/temporal';
import { SENSOR_NAMES } from '../../engine/simulation';
// the arena calls the first 15 "Recent change 1" to 15. here they say what changed
export const MEMORY_NAMES = [
  ...SENSOR_NAMES.map((n) => `Change in ${n.toLowerCase()}`),
  ...NAMES.slice(SENSOR_NAMES.length),
];
