import { readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const RESERVATION_PATH = resolve(__dirname, '../../../reservation.json');

export interface SeedReservation {
  entrant: string;
  training: [number, number];
  development: [number, number];
  final: [number, number];
  doNotUse: [number, number];
}

export const RESERVATION: SeedReservation = JSON.parse(readFileSync(RESERVATION_PATH, 'utf8'));

export const TRAINING_RANGE: readonly [number, number] = RESERVATION.training;
export const DEV_RANGE: readonly [number, number] = RESERVATION.development;
export const FINAL_RANGE: readonly [number, number] = RESERVATION.final;
export const DO_NOT_USE_RANGE: readonly [number, number] = RESERVATION.doNotUse;

export function assertNotForbidden(seed: number): void {
  if (!Number.isInteger(seed)) throw new Error(`Seed must be an integer, got ${seed}`);
  if (seed >= DO_NOT_USE_RANGE[0] && seed <= DO_NOT_USE_RANGE[1]) {
    throw new Error(`CRITICAL VIOLATION: Attempted to use doNotUse seed ${seed}`);
  }
}

export function assertTrainingSeed(seed: number): void {
  assertNotForbidden(seed);
  if (seed < TRAINING_RANGE[0] || seed > TRAINING_RANGE[1]) {
    throw new Error(`Seed ${seed} outside training range [${TRAINING_RANGE[0]}, ${TRAINING_RANGE[1]}]`);
  }
}

export function assertDevSeed(seed: number): void {
  assertNotForbidden(seed);
  if (seed < DEV_RANGE[0] || seed > DEV_RANGE[1]) {
    throw new Error(`Seed ${seed} outside development range [${DEV_RANGE[0]}, ${DEV_RANGE[1]}]`);
  }
}

export function assertFinalSeed(seed: number): void {
  assertNotForbidden(seed);
  if (seed < FINAL_RANGE[0] || seed > FINAL_RANGE[1]) {
    throw new Error(`Seed ${seed} outside final range [${FINAL_RANGE[0]}, ${FINAL_RANGE[1]}]`);
  }
}

export function sampleTrainingSeed(rng: () => number): number {
  const span = TRAINING_RANGE[1] - TRAINING_RANGE[0] + 1;
  const seed = TRAINING_RANGE[0] + Math.floor(rng() * span);
  assertTrainingSeed(seed);
  return seed;
}

export function getDevSeeds(count: number, offset = 0): number[] {
  const seeds: number[] = [];
  for (let i = 0; i < count; i++) {
    const s = DEV_RANGE[0] + offset + i;
    assertDevSeed(s);
    seeds.push(s);
  }
  return seeds;
}

export function getFinalSeeds(): number[] {
  const seeds: number[] = [];
  for (let s = FINAL_RANGE[0]; s <= FINAL_RANGE[1]; s++) {
    assertFinalSeed(s);
    seeds.push(s);
  }
  return seeds;
}
