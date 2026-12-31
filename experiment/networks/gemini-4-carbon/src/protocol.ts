import type { ArchetypeId } from './features.ts';

export type OpponentKind = 'policy' | 'agent' | 'hof';

export interface MatchSpec {
  seed: number;
  /** Trainable agent index (0..numAgents-1) playing on `agentSide` */
  agentIdx: number;
  agentArchetype: ArchetypeId;
  agentSide: 0 | 1;
  opponentKind: OpponentKind;
  /**
   * For 'policy': name in POLICIES ('Dummy' | 'Charger' | 'Circler' | 'Guardian')
   * For 'agent': stringified agentIdx ('0'..'3') — if trainBothSides=true, opponent also collects rollout!
   * For 'hof': stringified hofIdx in worker's synced HoF table
   */
  opponentId: string;
  opponentArchetype?: ArchetypeId;
  trainBothSides: boolean;
  /** Optional endgame curriculum: if > 0, start at a multiple-of-3 tick near ring shrink */
  endgameCurriculum: boolean;
  rngSeed: number;
}

export interface AgentSyncPayload {
  agentIdx: number;
  archetype: ArchetypeId;
  actorSizes: number[];
  criticSizes: number[];
  actorParams: Float64Array;
  criticParams: Float64Array;
  logStd: [number, number];
}

export interface HofSyncEntry {
  hofId: string;
  sizes: number[];
  params: Float64Array;
}

export interface AgentRolloutChunk {
  agentIdx: number;
  steps: number;
  obs: Float64Array; // steps * 15
  criticObs: Float64Array; // steps * 27
  actRaw: Float64Array; // steps * 2
  oldLogProb: Float64Array; // steps
  adv: Float64Array; // steps
  ret: Float64Array; // steps
}

export interface MatchStatRecord {
  agentIdx: number;
  opponentKey: string; // e.g. 'policy:Guardian', 'agent:1', 'hof:12'
  score: number; // 1, 0.5, 0
  ticks: number;
}

export interface RolloutRequest {
  type: 'rollout';
  agents: AgentSyncPayload[];
  newHofEntries: HofSyncEntry[];
  matches: MatchSpec[];
  gamma: number;
  gaeLambda: number;
}

export interface RolloutResponse {
  type: 'rolloutResult';
  chunks: AgentRolloutChunk[];
  stats: MatchStatRecord[];
  totalTicks: number;
}

export interface SetPpoShardRequest {
  type: 'setPpoShard';
  actorSizes: number[];
  criticSizes: number[];
  steps: number;
  obs: Float64Array;
  criticObs: Float64Array;
  actRaw: Float64Array;
  oldLogProb: Float64Array;
  adv: Float64Array; // Already globally normalized advantages!
  ret: Float64Array;
}

export interface SetPpoShardResponse {
  type: 'ppoShardReady';
}

export interface PpoGradRequest {
  type: 'ppoGrad';
  actorParams: Float64Array;
  criticParams: Float64Array;
  logStd: [number, number];
  indices: Int32Array;
  clipEps: number;
  entCoef: number;
  vfCoef: number;
  mirrorAugment: boolean;
}

export interface PpoGradResponse {
  type: 'ppoGradResult';
  actorGradParams: Float64Array;
  criticGradParams: Float64Array;
  logStdGrad: [number, number];
  approxKlSum: number;
  clipCount: number;
  vfLossSum: number;
  sampleCount: number;
}

export interface EvalTaskSpec {
  candidateIdx: number;
  opponentKind: 'policy' | 'hof' | 'custom';
  opponentId: string;
  seeds: number[];
}

export interface EvalMatchesRequest {
  type: 'evalMatches';
  candidateSizes: number[];
  candidates: Float64Array[]; // Array of flat actor parameter vectors
  newHofEntries?: HofSyncEntry[];
  customOpponents?: { id: string; sizes: number[]; params: Float64Array }[];
  tasks: EvalTaskSpec[];
}

export interface EvalTaskResult {
  candidateIdx: number;
  opponentId: string;
  games: number;
  wins: number;
  draws: number;
  losses: number;
  points: number;
  totalTicks: number;
}

export interface EvalMatchesResponse {
  type: 'evalMatchesResult';
  results: EvalTaskResult[];
}

export interface FitnessMatchupSpec {
  opponentKind: 'policy' | 'hof' | 'custom';
  opponentId: string;
  seeds: number[];
  weight: number;
  endgameCurriculum: boolean;
}

export interface EvalFitnessRequest {
  type: 'evalFitness';
  candidateSizes: number[];
  candidates: Float64Array[]; // Worker's assigned slice of candidates
  species: 0 | 1 | 2; // 0 = Apex, 1 = Vanguard, 2 = Sentinel
  newHofEntries?: HofSyncEntry[];
  customOpponents?: { id: string; sizes: number[]; params: Float64Array }[];
  matchups: FitnessMatchupSpec[];
}

export interface CandidateFitnessSummary {
  fitness: number;
  points: number;
  games: number;
  totalTicks: number;
  oppPoints: number[]; // Points per matchup index (for updating PFSP scores!)
  oppGames: number[];
}

export interface EvalFitnessResponse {
  type: 'evalFitnessResult';
  summaries: CandidateFitnessSummary[];
}

export type WorkerRequest =
  | RolloutRequest
  | SetPpoShardRequest
  | PpoGradRequest
  | EvalMatchesRequest
  | EvalFitnessRequest;
export type WorkerResponse =
  | RolloutResponse
  | SetPpoShardResponse
  | PpoGradResponse
  | EvalMatchesResponse
  | EvalFitnessResponse;
