// Statuses of a running analysis job (see backend/retrieval/api.py).
export const ACTIVE = new Set(['queued', 'scanning', 'analysing', 'labelling', 'reading', 'learning'])
