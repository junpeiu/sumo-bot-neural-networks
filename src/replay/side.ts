// one side of a match from its id: an entrant (network downloaded) or a practice bot
import { type Data, loadBot, PRACTICE_BOTS } from '../data';
import type { Side } from './engine';

export const SCRIPT_COLOR = '#7b8794';
export async function loadSide(data: Data | Omit<Data, 'practice'>, id: string): Promise<Side> {
  if (PRACTICE_BOTS.includes(id)) return { name: id, color: SCRIPT_COLOR, script: id };
  const e = data.byId.get(id);
  if (!e) throw new Error(`Unknown bot ${id}`);
  return { name: e.name, color: e.color, net: await loadBot(e) };
}
