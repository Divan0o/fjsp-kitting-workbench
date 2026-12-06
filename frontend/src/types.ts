export type CollabMode = 'human_in_loop' | 'pure_solver' | 'pure_llm'

export type LayerStatus = 'pass' | 'fail' | 'skipped' | 'bypassed' | 'pending'

export interface BatchInfo {
  batch_id: number
  arrival: number
  qty: number
  updated_cid?: string
}

export interface MaterialInfo {
  name: string
  unit: string
  shared: boolean
  batches: BatchInfo[]
}

export interface OperationDef {
  op_id: number
  name: string
  machines: Record<string, number>
  bom: Record<string, number>
}

export interface JobDef {
  job_id: string
  name: string
  due_date: number
  weight: number
  urgent: boolean
  operations: OperationDef[]
}

export interface MachineUnavailable {
  cid: string
  machine: string
  start: number
  end: number
  desc: string
}

export interface HardDeadline {
  cid: string
  job_id: string
  deadline: number
  desc: string
}

export interface KittingPriority {
  cid: string
  job_id: string
  op_id: number
  material_id: string
  batch_id: number
  qty: number
  desc: string
}

export interface AssignmentRule {
  cid: string
  job_id: string
  op_id: number
  machine: string
  mode: 'FORCE' | 'FORBID'
  desc: string
}

export interface ObjectiveConfig {
  mode: 'WEIGHTED_SUM' | 'EPSILON_CONSTRAINT'
  alpha: number
  beta: number
  makespan_ub: number | null
}

export interface ShopState {
  name: string
  machines: string[]
  materials: Record<string, MaterialInfo>
  jobs: JobDef[]
  machine_unavailable: MachineUnavailable[]
  hard_deadlines: HardDeadline[]
  kitting_priorities: KittingPriority[]
  assignment_rules: AssignmentRule[]
  objective: ObjectiveConfig
}

export interface AllocationItem {
  material_id: string
  batch_id: number
  qty: number
  arrival: number
}

export interface ScheduleItem {
  job_id: string
  job_name: string
  urgent: boolean
  weight: number
  due_date: number
  op_id: number
  op_name: string
  machine: string
  start: number
  end: number
  duration: number
  kit_ready: number
  allocations: AllocationItem[]
}

export interface JobMetric {
  job_id: string
  name: string
  urgent: boolean
  due_date: number
  completion: number
  tardiness: number
  weight: number
}

export interface ConflictCoreItem {
  cid: string
  desc: string
  kind: string
}

export interface RelaxationOption {
  action_id: string
  label: string
  type: string
  cid?: string
  new_ub?: number
}

export interface AuditViolation {
  type: string
  message: string
}

export interface AuditResult {
  feasible: boolean
  violation_count: number
  violations: AuditViolation[]
}

export interface SolutionData {
  status: string
  engine: string
  solve_time_ms: number
  makespan: number | null
  weighted_tardiness: number | null
  schedule: ScheduleItem[]
  job_metrics: JobMetric[]
  batch_usage: Record<string, Record<string, number>>
  conflict_core: ConflictCoreItem[]
  relaxation_options: RelaxationOption[]
  audit?: AuditResult
}

export interface ConservationItem {
  material_id: string
  name: string
  unit: string
  shared: boolean
  total_supply: number
  total_demand: number
  deficit: number
  ok: boolean
}

export interface ValidationError {
  layer: number
  cid: string
  code: string
  conflict_type?: string
  message: string
  suggestion?: string
}

export interface ValidationState {
  layer1: { status: LayerStatus; errors: ValidationError[] }
  layer2: { status: LayerStatus; errors: ValidationError[] }
  layer3: {
    status: LayerStatus
    conflict_core: ConflictCoreItem[]
    relaxation_options: RelaxationOption[]
  }
}

export interface RetryTraceError {
  cid: string
  code: string
  message: string
}

export interface RetryTraceItem {
  round: number
  source: string
  status: string
  errors: RetryTraceError[]
  fixed_summary: string
}

export interface ScenarioPreset {
  id: string
  tag: string
  title: string
  text: string
}

export interface HistoryItem {
  id: number
  time: string
  source: string
  summary: string
  status: string
  makespan: number | null
  weighted_tardiness: number | null
}

export interface ParetoPoint {
  makespan_ub: number
  makespan: number
  weighted_tardiness: number
}

export interface ParsedPayload {
  request_id: string
  intent_summary: string
  clarification_needed: string[]
  operations: Array<Record<string, unknown>>
  relaxation_applied?: Record<string, unknown>
}

export interface WorkbenchSnapshot {
  engine_available: string
  collab_mode: CollabMode
  parser_mode: string
  max_retries: number
  retry_trace: RetryTraceItem[]
  state: ShopState
  baseline: SolutionData
  solution: SolutionData
  conservation: ConservationItem[]
  last_json: ParsedPayload
  validation: ValidationState
  explanation: string
  warning: string | null
  presets: ScenarioPreset[]
  history: HistoryItem[]
  pareto_points: ParetoPoint[]
}

export interface LlmConfig {
  base_url: string
  model: string
  api_key: string
}
