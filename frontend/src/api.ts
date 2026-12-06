import type { CollabMode, LlmConfig, WorkbenchSnapshot } from './types'

async function requestJson<T>(url: string, options?: RequestInit): Promise<T> {
  const resp = await fetch(url, {
    headers: { 'Content-Type': 'application/json' },
    ...options,
  })
  if (!resp.ok) {
    let detail = `HTTP ${resp.status}`
    try {
      const err = await resp.json()
      detail = err.detail || detail
    } catch {
      // ignore non-json error body
    }
    throw new Error(detail)
  }
  return resp.json() as Promise<T>
}

export function fetchState(): Promise<WorkbenchSnapshot> {
  return requestJson<WorkbenchSnapshot>('/api/state')
}

export function parseAndSolve(params: {
  text: string
  llm_config?: LlmConfig | null
  reset_first?: boolean
  mode?: CollabMode
  structured_payload?: Record<string, unknown>
  max_retries?: number
}): Promise<WorkbenchSnapshot> {
  return requestJson<WorkbenchSnapshot>('/api/parse_and_solve', {
    method: 'POST',
    body: JSON.stringify(params),
  })
}

export function relaxConstraint(params: {
  action_id?: string
  type: string
  cid?: string
  new_ub?: number
}): Promise<WorkbenchSnapshot> {
  return requestJson<WorkbenchSnapshot>('/api/relax', {
    method: 'POST',
    body: JSON.stringify(params),
  })
}

export function updateEpsilon(params: {
  mode: 'WEIGHTED_SUM' | 'EPSILON_CONSTRAINT'
  alpha?: number
  beta?: number
  makespan_ub?: number | null
}): Promise<WorkbenchSnapshot> {
  return requestJson<WorkbenchSnapshot>('/api/epsilon', {
    method: 'POST',
    body: JSON.stringify(params),
  })
}

export function perturbShop(params: {
  kind: 'MACHINE_UNAVAILABLE_ADD' | 'MACHINE_UNAVAILABLE_REMOVE' | 'MATERIAL_BATCH_UPDATE'
  machine_id?: string
  start?: number
  end?: number
  cid?: string
  material_id?: string
  batch_id?: number
  new_arrival_time?: number | null
  new_quantity?: number | null
}): Promise<WorkbenchSnapshot> {
  return requestJson<WorkbenchSnapshot>('/api/perturb', {
    method: 'POST',
    body: JSON.stringify(params),
  })
}

export function resetWorkbench(): Promise<WorkbenchSnapshot> {
  return requestJson<WorkbenchSnapshot>('/api/reset', {
    method: 'POST',
  })
}
