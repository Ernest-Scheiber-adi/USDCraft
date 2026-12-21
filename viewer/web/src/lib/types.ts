// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// This file is derived from Articraft (https://github.com/mattzh72/articraft),
// copyright the Articraft contributors, licensed under the Apache License, Version 2.0,
// and has been modified by NVIDIA.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// SPDX-License-Identifier: Apache-2.0

import type { PlaybackDocument } from "@/lib/simulation-playback";

export type AgentHarness = "codex" | "claude" | "copilot" | "provider";
export type SourceFilter = AgentHarness | null;

export type InputKind = "text" | "text_image";
export type InputKindFilter = InputKind | null;
export type RatingFilter = 1 | 2 | 3 | 4 | 5 | "unrated" | null;

export type AppMode = "generation" | "reconstruction";

export type AuthorTimelineEvent = {
  turn: number;
  tool: string;
  ok: boolean;
  revision: number | null;
  tool_elapsed_seconds: number | null;
  response_elapsed_seconds: number | null;
  recall: number | null;
};

export type AuthorTimeline = {
  record_id: string;
  source: "provider_events";
  events: AuthorTimelineEvent[];
};

export type AxialExcessSlice = {
  stack_slice: number;
  side: string;
  excess_cells: number;
  bounds_min_xyz_m: number[];
  bounds_max_xyz_m: number[];
};

export type AxialGeometry = {
  record_id: string;
  source: "provider_events";
  grid_bounds_min_xyz_m: number[];
  grid_bounds_max_xyz_m: number[];
  stack_pitch_m: number | null;
  excess_slices: AxialExcessSlice[];
};

export type AxialDiagnostic = {
  binding_status?: "current" | "stale" | "unverified";
  calls: number;
  revision: number | null;
  first_recall: number | null;
  recall: number | null;
  input_cells: number | null;
  matched_cells: number | null;
  missing_cells: number | null;
  candidate_only_cells: number | null;
  exterior_excess_cells: number | null;
  exterior_excess_fraction: number | null;
  surface_fit_p50_mm: number | null;
  surface_fit_p90_mm: number | null;
  surface_faces_off_plane: number | null;
  candidate_openings: number | null;
  unmodelled_source_openings: number | null;
};

export type ProviderApiStyle = "responses" | "chat-completions";

/** The Author's declared simulation fidelity (`model.meta`), from the record metadata. */
export type SimulationFidelity = {
  fidelity: string;
  limitations: string[];
};

export type ReconstructionRecordSummary = {
  record_id: string;
  // Absent or null when the model declares no simulation fidelity.
  simulation_fidelity?: SimulationFidelity | null;
  pipeline: "reconstruction";
  status: "reconstruction_ready" | null;
  input_kind: "mesh_image" | "mesh_image_text" | null;
  title: string;
  prompt_preview: string;
  rating: number | null;
  created_at: string | null;
  updated_at: string | null;
  viewer_asset_updated_at: string | null;
  provider: string | null;
  model_id: string | null;
  agent_harness: AgentHarness | null;
  reasoning_effort: string | null;
  thinking_level: string | null;
  turn_count: number | null;
  input_tokens: number | null;
  output_tokens: number | null;
  total_cost_usd: number | null;
  active_revision_id: string | null;
  revision_count: number;
  input_count: number;
  source_available: boolean;
  candidate_available: boolean;
  duration_seconds?: number | null;
  runtime_source?: string | null;
  // Provider wire protocol; null on the Codex arm.
  api_style?: ProviderApiStyle | null;
  image_observation?: string | null;
  // The enforced Provider turn budget; the Codex arm has no turn limit and records none.
  max_turns?: number | null;
  mesh_cleanup?: "run" | "skipped" | null;
  scale_source?: string | null;
  scale_meters_per_unit?: number | null;
  scale_estimate_category?: string | null;
  scale_estimate_longest_m?: number | null;
  batch_id?: string | null;
  batch_row_id?: string | null;
  axial_diagnostic?: AxialDiagnostic | null;
  materialization_status: ListMaterializationStatus;
  materialization_displayable: boolean;
  materialization_validated: boolean;
  materialization_issues: MaterializationIssue[];
  has_compile_report: boolean;
  has_provenance: boolean;
  has_cost: boolean;
  has_traces: boolean;
};

export type ReconstructionRecordEvidence = {
  role: string;
  name: string;
  label: string;
  relative_path: string;
  file_url: string;
  media_kind: "image" | "mesh" | "text" | "json" | "binary";
  byte_count: number;
  sha256: string | null;
  metadata: Record<string, unknown>;
};

export type ReconstructionRecordAsset = {
  available: boolean;
  label: string;
  file_url: string | null;
  base_file_url: string | null;
  format: string | null;
  revision_key: string | null;
};

export type ReconstructionRecordDetail = {
  summary: ReconstructionRecordSummary;
  source: ReconstructionRecordAsset;
  candidate: ReconstructionRecordAsset;
  inputs: ReconstructionRecordEvidence[];
  record: Record<string, unknown>;
  reconstruction_manifest: Record<string, unknown> | null;
  evidence_manifest: Record<string, unknown> | null;
  request_text: string | null;
  // "default" when request_text is the Host's default Reconstruction request.
  request_prompt?: "default" | "custom" | null;
  // User guidance recorded in `reconstruction.json` `input.guidance`.
  guidance_status?: "present" | "absent" | "unrecorded";
  guidance?: string | null;
  provenance: Record<string, unknown> | null;
  compile_report: Record<string, unknown> | null;
};


export type MaterializationStatus =
  | "available"
  | "missing"
  | "compile_failed"
  | "contract_invalid";

// The Viewer record list may defer the full canonical contract check for a row; this marks that
// placeholder. It is never a canonical classification and never means "available".
export type ListMaterializationStatus = MaterializationStatus | "not_validated";

export type MaterializationIssue = {
  path: string;
  message: string;
};

export type RecordSummary = {
  record_id: string;
  // Absent or null when the model declares no simulation fidelity.
  simulation_fidelity?: SimulationFidelity | null;
  pipeline: "generation";
  status: "generation_ready" | null;
  input_kind: InputKind | null;
  rating: number | null;
  title: string;
  prompt_preview: string;
  created_at: string | null;
  updated_at: string | null;
  viewer_asset_updated_at: string | null;
  provider: string | null;
  model_id: string | null;
  agent_harness: AgentHarness | null;
  runtime_source?: string | null;
  api_style?: ProviderApiStyle | null;
  image_observation?: string | null;
  has_traces: boolean;
  thinking_level: string | null;
  batch_id?: string | null;
  batch_row_id?: string | null;
  turn_count: number | null;
  input_tokens: number | null;
  output_tokens: number | null;
  total_cost_usd: number | null;
  active_revision_id: string | null;
  revision_count: number;
  materialization_status: ListMaterializationStatus;
  materialization_displayable: boolean;
  materialization_validated: boolean;
  materialization_issues: MaterializationIssue[];
  has_compile_report: boolean;
  has_provenance: boolean;
  has_cost: boolean;
};

export type RecordInputImage = {
  path: string | null;
};

export type DeleteRecordResult = {
  status: "deleted";
  record_id: string;
  materialization_deleted: boolean;
  cleanup_pending: boolean;
};

export type WorkbenchEntry = {
  record_id: string;
  added_at: string;
  label: string | null;
  tags: string[];
  archived: boolean;
  record: RecordSummary | null;
};

export type ViewerStatus = {
  status: "ok";
  repo_root: string | null;
  /** True when the server runs with `--read-only`: rating and deletion are refused and hidden. */
  read_only: boolean;
  /** Whether this Viewer can start simulations; stored ones play back either way. */
  simulation?: SimulationStatus;
};

export type SimulationStatus = {
  enabled: boolean;
  reason: string | null;
  engine_versions: Record<string, string>;
  gpu: string | null;
};

export type SimulationState =
  | "queued"
  | "starting_engine"
  | "simulating"
  | "converting"
  | "done"
  | "failed"
  | "cancelled";

export type SimulationRun = {
  sim_id: string;
  record_id: string;
  pipeline: "generation" | "reconstruction";
  scenario: string;
  title?: string;
  target: string | null;
  state: SimulationState;
  created_at: string;
  started_at?: string;
  finished_at?: string;
  materialization_sha256: string | null;
  engine_versions?: Record<string, string>;
  gpu?: string | null;
  timings: Record<string, number>;
  log_tail: string[];
  error: string | null;
  run_status?: string | null;
  run_failure?: unknown;
  grip_target?: string | null;
  playback: { json: string; bin: string; playback_bytes?: number } | null;
  stale: boolean;
  playback_available: boolean;
  /** "eval" for a playback that `usdcraft eval` wrote (read-only here); absent for the Viewer's own. */
  source?: "eval";
  /** The eval's verdict of an eval run: the problem or flag, both null when it passed. */
  verdict?: { problem: string | null; flag: string | null };
};

export type SimulationScenario = { id: string; title: string; description: string };

export type SimulationList = {
  record_id: string;
  materialization_sha256: string | null;
  runs: SimulationRun[];
  active: SimulationRun[];
  queue: string[];
  scenarios: SimulationScenario[];
};

export type SimulationDetail = SimulationRun & {
  playback_document?: PlaybackDocument | null;
};

export type ViewerBootstrap = {
  repo_root: string;
  generated_at: string;
  workbench_entries: WorkbenchEntry[];
};

export type RecordTextFile = {
  record_id: string;
  file_path: string;
  content: string;
  truncated: boolean;
  byte_count: number;
  preview_byte_limit: number | null;
};

export type InspectorTab = "inspect" | "render" | "code" | "metadata";
export type ReconstructionInspectorTab =
  | InspectorTab
  | "inputs"
  | "diagnostics"
  | "interactions"
  | "simulation";

export type Vec3 = [number, number, number];

/** Kinds written by the current format; files from earlier versions may also name others. */
export type InteractionKind =
  | "receive"
  | "support"
  | "insert"
  | "hang"
  | "pour"
  | "pull"
  | "push"
  | "rotate"
  | "turn"
  | "toggle"
  | "press";

/**
 * A feature's region in the plane across the approach: a disk or a rectangle. The current format
 * gives no in-plane orientation, so a rectangle may be drawn at any rotation about the approach.
 */
export type InteractionExtent = { radius_m: number } | { size_m: [number, number] };

/** Where an operation acts, in the frame of its `body`: the point and the approach direction. */
export type InteractionPose = {
  position_m: Vec3;
  approach_axis: Vec3;
};

/** The joint an operation drives, its axis in the interaction's body frame and its end values. */
export type InteractionJoint = {
  name: string;
  type: string;
  axis_in_body?: Vec3;
  origin_in_body_m?: Vec3;
  limits?: [number | null, number | null];
  start: number | null;
  target: number | null;
};

/** One declared operation on a rigid body, in the frame of `body`. */
export type InteractionRecord = {
  name: string;
  kind: InteractionKind;
  part: string | null;
  body: string | null;
  pose: InteractionPose;
  extent?: InteractionExtent;
  joint?: InteractionJoint;
  issues?: string[];
};

/**
 * What a feature lies on: a rigid body, the segment bodies of a cable (its box in the frame of
 * `aabb_body`), or vertices of the render mesh of a dynamic surface or volume.
 */
export type InteractionTarget =
  | { type: "rigid"; body: string }
  | { type: "cable"; bodies?: string[]; aabb_body?: string; body?: string }
  | { type: "surface" | "volume"; prim_path: string; vertices: number[] };

/** A functional piece of one body's geometry: whole prims or a face subset of each mesh. */
export type InteractionFeature = {
  name: string;
  function: string;
  description: string;
  body: string | null;
  target?: InteractionTarget | null;
  prims: Array<{ role: "visual" | "collision"; path: string; subset: string | null }>;
  face_count: number;
  aabb_in_body_m: [Vec3, Vec3] | null;
  serves?: string[];
  issues?: string[];
};

export type InteractionAnnotationLink = {
  body: string;
  center_of_mass_in_body_m?: Vec3 | null;
  lifted_center_of_mass_in_body_m?: Vec3 | null;
  /** Written by format versions 1 to 5 only: the authored part name, which is the URDF link. */
  part_name?: string | null;
};

export type InteractionAnnotationFlexible = {
  name: string;
  type: "cable" | "surface" | "volume";
  representation: string;
  prim_path: string;
  mass_kg: number | null;
  segments?: number;
  joints?: number;
  length_m?: number;
};

/**
 * One record's training annotations. The Viewer reads every format version from 1 to the current
 * one and shows only the fields they share with the current version; anything else is ignored.
 */
export type InteractionAnnotationDocument = {
  schema: string;
  schema_version: number;
  source?: { record_id?: string | null; usd_file?: string; usd_sha256?: string };
  asset?: { links?: InteractionAnnotationLink[]; flexibles?: InteractionAnnotationFlexible[] };
  interactions: InteractionRecord[];
  features?: InteractionFeature[];
  /** Rotational symmetry about the root +Z axis; null when undeclared. */
  symmetry?: { order: number | "continuous" } | null;
  signal_device?: unknown;
  warnings?: string[];
};

export type InteractionAnnotationsResponse = {
  available: boolean;
  command: string;
  stale: boolean;
  issue: string | null;
  annotations: InteractionAnnotationDocument | null;
};

/** One declared soft part; quantities in SI units, null when the asset does not declare them. */
export type PhysicsSoftPart = {
  name: string;
  kind: "rod" | "surface" | "volume" | "inflated";
  representation: string | null;
  prim: string | null;
  provenance: string | null;
  thickness_m: number | null;
  area_density_kg_m2: number | null;
  density_kg_m3: number | null;
  youngs_modulus_pa: number | null;
  poissons_ratio: number | null;
  mass_kg: number | null;
  inflation_fill: string | null;
  gauge_pressure_pa: number | null;
  radius_m: number | null;
  length_m: number | null;
  segment_count: number | null;
  linear_density_kg_m: number | null;
  bending_stiffness_n_m2: number | null;
  closed: boolean | null;
  start_part: string | null;
  end_part: string | null;
};

/** A declared liquid; `positions` is a flat x, y, z list of rest particles in the asset frame. */
export type PhysicsLiquid = {
  name: string;
  liquid: string | null;
  container: string | null;
  container_prim: string | null;
  fill: number | null;
  volume_m3: number | null;
  mass_kg: number | null;
  particle_count: number;
  particle_spacing_m: number | null;
  render_spacing_m: number | null;
  surface_height_m: number | null;
  cavity_bottom_m: number | null;
  cavity_top_m: number | null;
  color: [number, number, number] | null;
  opacity: number | null;
  ior: number | null;
  roughness: number | null;
  positions: number[];
  downsampled: boolean;
  issue: string | null;
};

export type PhysicsMount = { part: string; part_prim: string | null; reason: string | null };

export type PhysicsAttachment = {
  name: string;
  part_a: string;
  part_b: string;
  prim_a: string | null;
  prim_b: string | null;
};

export type PhysicsSummary = {
  available: boolean;
  issue: string | null;
  backend: string | null;
  soft_parts: PhysicsSoftPart[];
  liquids: PhysicsLiquid[];
  mounts: PhysicsMount[];
  attachments: PhysicsAttachment[];
};

export type ViewerState = {
  bootstrap: ViewerBootstrap | null;
  recordCache: Record<string, RecordSummary>;
  selectedRecordId: string | null;
  selectedRecordSummary: RecordSummary | null;
  selectedInspectorTab: InspectorTab;
  inspectorOpen: boolean;
  loading: boolean;
  error: string | null;
  searchQuery: string;
  sourceFilter: SourceFilter;
  modelFilter: string | null;
  inputKindFilter: InputKindFilter;
  ratingFilter: RatingFilter;
  workbenchNotice: string | null;
};

export type ViewerAction =
  | { type: "SET_BOOTSTRAP"; payload: ViewerBootstrap }
  | { type: "UPSERT_RECORDS"; payload: RecordSummary[] }
  | { type: "SET_SELECTED_RECORD_SUMMARY"; payload: RecordSummary | null }
  | { type: "SELECT_RECORD"; payload: string | null }
  | { type: "SET_INSPECTOR_TAB"; payload: InspectorTab }
  | { type: "TOGGLE_INSPECTOR" }
  | { type: "SET_LOADING"; payload: boolean }
  | { type: "SET_ERROR"; payload: string | null }
  | { type: "SET_SEARCH"; payload: string }
  | { type: "SET_SOURCE_FILTER"; payload: SourceFilter }
  | { type: "SET_MODEL_FILTER"; payload: string | null }
  | { type: "SET_INPUT_KIND_FILTER"; payload: InputKindFilter }
  | { type: "SET_RATING_FILTER"; payload: RatingFilter }
  | { type: "SET_WORKBENCH_NOTICE"; payload: string | null }
  | {
      type: "DELETE_RECORD_LOCAL";
      payload: { recordId: string; nextRecordId?: string | null };
    };
