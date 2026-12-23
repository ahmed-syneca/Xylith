import { useEffect, useMemo, useRef, useState } from 'react'
import './App.css'
import './graph.css'

const API = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000'
const MAX_BATCH_FILES = 600  // same limit as the backend's ingest route
async function request(path, options = {}) {
  const response = await fetch(`${API}${path}`, options)
  if (!response.ok) {
    const detail = (await response.json().catch(() => ({}))).detail
    throw new Error(typeof detail === 'string' ? detail : detail ? JSON.stringify(detail) : response.statusText)
  }
  return response.json()
}

function imageIndexSummary(index) {
  if (index.needs_reindex) return `Previous image vectors need re-indexing for ${index.model}.`
  const parts = [`Visual index: ${index.status}`]
  if (index.stage) parts.push(index.stage.replaceAll('_', ' '))
  if (index.current_filename) parts.push(index.current_filename)
  parts.push(`${index.completed || 0}/${index.total || 0} processed`)
  parts.push(`${index.indexed || 0} searchable`)
  if (index.errors?.length) parts.push(`${index.errors.length} issues`)
  return parts.join(' · ')
}

function batchSummary(batch) {
  const parts = [batch.status, `${batch.completed || 0}/${batch.total || 0}`, `${batch.failed || 0} failed`]
  if (batch.stage) parts.push(batch.stage.replaceAll('_', ' '))
  if (batch.current_filename) parts.push(batch.current_filename)
  return parts.join(' · ')
}

export default function App() {
  const [workspaces, setWorkspaces] = useState([])
  const [workspace, setWorkspace] = useState(null)
  const [assets, setAssets] = useState([])
  const [files, setFiles] = useState([])
  const [name, setName] = useState('')
  const [query, setQuery] = useState('')
  const [results, setResults] = useState([])
  const [graph, setGraph] = useState({ nodes: [], edges: [] })
  const [graphScope, setGraphScope] = useState('Run a search to see its graph')
  const [evaluation, setEvaluation] = useState(null)
  const [batch, setBatch] = useState(null)
  const [tab, setTab] = useState('ingest')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [reviewState, setReviewState] = useState({})
  const [imageIndex, setImageIndex] = useState(null)
  const [queuedVisualQuery, setQueuedVisualQuery] = useState('')

  const refreshWorkspaces = async () => setWorkspaces(await request('/api/workspaces'))
  const refreshAssets = async () => {
    if (workspace) {
      const data = await request(`/api/workspaces/${workspace.id}/assets`)
      setAssets(data.assets)
      setBatch(current => {
        if (current && ['queued', 'running'].includes(current.status)) return current
        return [...(data.batches || [])].sort((a, b) => (a.created_at || '').localeCompare(b.created_at || '')).at(-1) || null
      })
    }
  }
  useEffect(() => { refreshWorkspaces().catch(e => setError(e.message)) }, [])
  useEffect(() => { if (workspace) refreshAssets().catch(e => setError(e.message)) }, [workspace?.id])
  useEffect(() => {
    setImageIndex(null)
    if (workspace) request(`/api/workspaces/${workspace.id}/images/index`)
      .then(setImageIndex).catch(e => setError(e.message))
  }, [workspace?.id])
  useEffect(() => {
    if (!workspace || !imageIndex || !['queued', 'running'].includes(imageIndex.status)) return
    const timer = setInterval(() => {
      request(`/api/workspaces/${workspace.id}/images/index`)
        .then(setImageIndex).catch(e => setError(e.message))
    }, 1200)
    return () => clearInterval(timer)
  }, [workspace?.id, imageIndex?.status])
  useEffect(() => {
    if (!batch || !workspace || !['queued', 'running'].includes(batch.status)) return
    const timer = setInterval(async () => {
      try {
        const next = await request(`/api/workspaces/${workspace.id}/batches/${batch.id}`)
        setBatch(next)
        if (!['queued', 'running'].includes(next.status)) refreshAssets()
      } catch (e) { setError(e.message) }
    }, 1200)
    return () => clearInterval(timer)
  }, [batch?.id, batch?.status, workspace?.id])

  const pending = useMemo(() => assets.filter(x => x.status === 'needs_review'), [assets])
  async function createWorkspace(event) {
    event.preventDefault(); setBusy(true); setError('')
    try { const created = await request('/api/workspaces', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ name }) }); setWorkspace(created); setName(''); await refreshWorkspaces() }
    catch (e) { setError(e.message) } finally { setBusy(false) }
  }
  async function uploadFiles(event) {
    event.preventDefault(); if (!workspace || !files.length) return
    if (files.length > MAX_BATCH_FILES) { setError(`A batch can contain at most ${MAX_BATCH_FILES} files; ${files.length} are selected. Upload them in smaller batches.`); return }
    setBusy(true); setError('')
    try { const body = new FormData(); files.forEach(file => body.append('files', file)); setBatch(await request(`/api/workspaces/${workspace.id}/ingest`, { method: 'POST', body })); setFiles([]) }
    catch (e) { setError(e.message) } finally { setBusy(false) }
  }
  async function runSearch(searchQuery) {
    setBusy(true); setError('')
    setResults([])
    setGraph({ nodes: [], edges: [] })
    setGraphScope('Building current search graph…')
    try {
      const response = await request(`/api/workspaces/${workspace.id}/search`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: searchQuery, mode: 'hybrid', limit: 20 }),
      })
      setResults(response.results)
      const fullGraph = await request(`/api/workspaces/${workspace.id}/graph?limit=500`)
      const resultIds = new Set(response.results.map(item => item.id))
      const currentEdges = fullGraph.edges.filter(edge => resultIds.has(edge.source) || resultIds.has(edge.target))
      const currentIds = new Set(resultIds)
      currentEdges.forEach(edge => { currentIds.add(edge.source); currentIds.add(edge.target) })
      setGraph({
        nodes: fullGraph.nodes.filter(node => currentIds.has(node.id)),
        edges: currentEdges,
      })
      setGraphScope(`Current results for “${searchQuery}” · ${response.results.length} assets`)
    }
    catch (e) { setError(e.message) } finally { setBusy(false) }
  }
  async function search(event) {
    event.preventDefault()
    if (!workspace) return
    const searchQuery = query.trim()
    if (!searchQuery) return
    const imageIndexKnown = imageIndex !== null
    const hasImageAssets = (imageIndex?.total || 0) > 0
    const hasVisualIndex = imageIndexKnown && (!hasImageAssets || ((imageIndex?.indexed || 0) > 0 && !imageIndex?.needs_reindex))
    const indexing = ['queued', 'running'].includes(imageIndex?.status)
    const indexingFinished = ['completed', 'partial', 'failed'].includes(imageIndex?.status) && !imageIndex?.needs_reindex
    if (!hasVisualIndex && !indexingFinished) {
      setQueuedVisualQuery(searchQuery)
      setResults([])
      setGraph({ nodes: [], edges: [] })
      setGraphScope('Preparing images for visual search…')
      if (!indexing) {
        try {
          setImageIndex(await request(`/api/workspaces/${workspace.id}/images/index`, { method: 'POST' }))
        } catch (e) {
          setQueuedVisualQuery('')
          setError(e.message)
        }
      }
      return
    }
    if (!hasVisualIndex) {
      setError('No visual image vectors were indexed. Check the visual index status above for errors.')
      setResults([])
      setGraph({ nodes: [], edges: [] })
      setGraphScope('Visual index is unavailable')
      return
    }
    await runSearch(searchQuery)
  }
  useEffect(() => {
    if (!queuedVisualQuery || !imageIndex) return
    if (['queued', 'running'].includes(imageIndex.status)) return
    const searchQuery = queuedVisualQuery
    setQueuedVisualQuery('')
    if ((imageIndex.indexed || 0) > 0 || (imageIndex.total || 0) === 0) {
      runSearch(searchQuery)
    } else {
      setError('Visual indexing finished without indexed images. Check the visual index status above for errors.')
    }
  }, [queuedVisualQuery, imageIndex?.status, imageIndex?.indexed])
  useEffect(() => {
    if (workspace && tab === 'playground') {
      setGraph({ nodes: [], edges: [] })
      setResults([])
      setGraphScope('Run a search to see its graph')
    }
  }, [workspace?.id, tab])
  async function indexWorkspaceImages() {
    setError('')
    try {
      setImageIndex(await request(`/api/workspaces/${workspace.id}/images/index`, { method: 'POST' }))
    } catch (e) { setError(e.message) }
  }
  async function resumeBatch() {
    if (!workspace || !batch) return
    setError('')
    try {
      setBatch(await request(`/api/workspaces/${workspace.id}/batches/${batch.id}/resume`, { method: 'POST' }))
    } catch (e) { setError(e.message) }
  }
  async function runEvaluation() { setEvaluation(await request(`/api/workspaces/${workspace.id}/evaluate`, { method: 'POST' })) }
  async function review(asset, patch) {
    const key = asset.id
    setReviewState(current => ({ ...current, [key]: { busy: true, message: '' } }))
    setError('')
    setAssets(current => current.map(item => item.id === key ? {
      ...item,
      ...(patch.metadata ? { metadata: patch.metadata } : {}),
      ...(patch.approved ? { approved: true, status: patch.status || 'approved' } : {}),
    } : item))
    try {
      await request(`/api/workspaces/${workspace.id}/assets/${key}`, {
        method: 'PATCH', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(patch),
      })
      await refreshAssets()
      setReviewState(current => ({ ...current, [key]: { busy: false, message: patch.approved ? 'Approved ✓' : 'Saved ✓' } }))
    } catch (e) {
      await refreshAssets().catch(() => {})
      setReviewState(current => ({ ...current, [key]: { busy: false, message: 'Could not save' } }))
      setError(e.message)
    }
  }
  async function exportKb() {
    const response = await fetch(`${API}/api/workspaces/${workspace.id}/export?format=zip`)
    if (!response.ok) throw new Error('Export failed')
    const url = URL.createObjectURL(await response.blob())
    const a = document.createElement('a'); a.href = url; a.download = `${workspace.name.replace(/[^\w-]+/g, '-')}-knowledge-base.xylith-kb.zip`; a.click(); URL.revokeObjectURL(url)
  }
  async function finalize() {
    setError('')
    try { const result = await request(`/api/workspaces/${workspace.id}/finalize`, { method: 'POST' }); setWorkspace(result); await refreshWorkspaces() }
    catch (e) { setError(e.message) }
  }

  return <main className="shell">
    <header className="topbar"><div><p className="eyebrow">XYLITH · KNOWLEDGE STUDIO</p><h1>Build a knowledge base from your media</h1><p className="sub">Batch extraction, graph and vector search, human review, and portable exports.</p></div><span className="status"><i /> Local workspace</span></header>
    {error && <div className="error">{error}<button onClick={() => setError('')}>Dismiss</button></div>}
    <section className="workspace-bar panel"><div><label htmlFor="workspace">Active workspace</label><select id="workspace" value={workspace?.id || ''} onChange={e => setWorkspace(workspaces.find(w => w.id === e.target.value) || null)}><option value="">Choose a workspace</option>{workspaces.map(w => <option key={w.id} value={w.id}>{w.name}</option>)}</select></div><form onSubmit={createWorkspace}><input aria-label="New workspace name" value={name} onChange={e => setName(e.target.value)} placeholder="New workspace name" required /><button className="primary" disabled={busy}>Create workspace</button></form>{workspace && <button className="quiet" onClick={() => exportKb().catch(e => setError(e.message))}>Export KB ↓</button>}</section>
    {!workspace ? <section className="empty panel"><div className="empty-icon">✳</div><h2>Create your first workspace</h2><p>Every workspace keeps its assets, extracted metadata, vectors, and graph relationships separate.</p></section> : <>
      <nav className="tabs">{[['ingest', 'Ingest'], ['review', `Review · ${pending.length}`], ['playground', 'Playground'], ['evaluate', 'Evaluate & export']].map(([id, label]) => <button className={tab === id ? 'active' : ''} key={id} onClick={() => setTab(id)}>{label}</button>)}</nav>
      {tab === 'ingest' && <section className="panel content"><div className="section-head"><div><p className="eyebrow">01 · INGEST</p><h2>Add images and documents</h2></div><span className="muted">PNG · JPG · WEBP · TIFF · PDF · up to 30 MB each</span></div><form className="dropzone" onSubmit={uploadFiles}><input type="file" accept="image/*,.pdf" multiple onChange={e => setFiles([...e.target.files])} /><strong>{files.length ? `${files.length} files selected` : 'Choose a batch of assets'}</strong><span>EXIF and document parsing, then OCR with layout metadata when needed.</span><button className="primary" disabled={busy || !files.length || workspace.status === 'finalized'}>{busy ? 'Working…' : 'Start batch extraction'}</button></form>{batch && <div className="batch"><div className="batch-title"><strong>Batch {batch.id.slice(0, 8)}</strong><span>{batchSummary(batch)}</span>{['interrupted', 'failed', 'partial'].includes(batch.status) && <button className="quiet" onClick={resumeBatch}>Resume batch</button>}</div><div className="progress"><span style={{ width: `${Math.round((batch.progress || 0) * 100)}%` }} /></div>{batch.prepared > 0 && <p className="muted">{batch.prepared} files have completed metadata extraction.</p>}{batch.errors?.length > 0 && <details className="index-errors"><summary>{batch.errors.length} issue(s) recorded — show details</summary><ul>{batch.errors.slice(0, 10).map((item, index) => <li key={`${item.asset_id || item.filename || 'batch-error'}-${index}`}>{item.filename || item.asset_id || 'Batch issue'}: {item.error || item.errors?.[0]?.error || 'See batch log'}</li>)}</ul></details>}</div>}<div className="section-head asset-heading"><h3>Assets <span className="count">{assets.length}</span></h3><button className="quiet" onClick={refreshAssets}>Refresh</button></div><AssetList assets={assets} workspaceId={workspace.id} />
      </section>}
      {tab === 'review' && <section className="panel content"><div className="section-head"><div><p className="eyebrow">02 · HUMAN REVIEW</p><h2>Inspect and correct extraction</h2></div><span className="muted">{pending.length} awaiting approval</span></div><AssetList assets={assets} workspaceId={workspace.id} review onReview={review} reviewState={reviewState} /></section>}
        {tab === 'playground' && <section className="panel content"><div className="section-head"><div><p className="eyebrow">03 · PLAYGROUND</p><h2>Explore your knowledge base</h2></div><div className="playground-actions"><button className="quiet" disabled={imageIndex?.status === 'queued' || imageIndex?.status === 'running'} onClick={indexWorkspaceImages}>{imageIndex?.status === 'queued' || imageIndex?.status === 'running' ? 'Indexing images…' : ['interrupted', 'failed', 'partial'].includes(imageIndex?.status) ? 'Retry image indexing' : imageIndex?.needs_reindex ? 'Re-index images' : 'Index existing images'}</button></div></div>{imageIndex && <p className="muted">{imageIndexSummary(imageIndex)}</p>}{imageIndex?.errors?.length > 0 && <details className="index-errors"><summary>Show indexing errors</summary><ul>{imageIndex.errors.slice(0, 10).map((item, index) => <li key={`${item.asset_id || item.filename || 'error'}-${index}`}>{item.filename || item.asset_id || 'Index error'}: {item.error || item.errors?.[0]?.error || 'Unknown error'}</li>)}</ul></details>}<form className="search" onSubmit={search}><input value={query} onChange={e => setQuery(e.target.value)} placeholder="Search descriptions, objects, dates, or OCR text…" /><button className="primary" disabled={busy}>{busy ? 'Searching…' : 'Search hybrid'}</button></form><section className="graph-panel"><div className="graph-heading"><div><h3>Current search graph</h3><span className="muted">{graphScope} · {graph.nodes.length} nodes · {graph.edges.length} relationships</span></div><span className="graph-legend"><i className="legend-asset" /> Assets <i className="legend-entity" /> Entities</span></div><GraphDiagram graph={graph} /></section><div className="playground-results"><h3>Current retrieval results <span className="count">{results.length}</span></h3>{results.length ? <AssetList assets={results.map(x => ({ ...x, metadata: x.metadata || {}, text: x.text || x.document || '', id: x.id }))} workspaceId={workspace.id} compact /> : graphScope.startsWith('Current results for') && <p className="muted">No images matched this color or item type in the indexed workspace. Try a broader query or add matching products.</p>}</div></section>}
      {tab === 'evaluate' && <section className="panel content"><div className="section-head"><div><p className="eyebrow">04 · VALIDATE</p><h2>Check coverage and export</h2></div><button className="primary" onClick={() => runEvaluation().catch(e => setError(e.message))}>Run fast checks</button></div><p className="muted">Checks required metadata, OCR coverage, schema shape, and assets awaiting review.</p>{evaluation && <div className="metrics"><Metric label="Assets" value={evaluation.asset_count} /><Metric label="Coverage" value={`${Math.round(evaluation.coverage * 100)}%`} /><Metric label="Schema" value={evaluation.schema_valid ? 'Valid' : 'Issues'} /><Metric label="Findings" value={evaluation.issue_count} /></div>}{evaluation && <div className="issues">{evaluation.issues.map((issue, i) => <div key={`${issue.asset_id}-${i}`}><code>{issue.code}</code><span>{issue.asset_id}</span></div>)}</div>}<div className="export-card"><div><h3>Portable bundle · xylith.kb.export v1.0.0</h3><p>ZIP contains the JSON manifest, schema, and original assets.</p><p>Workspace status: {workspace.status || 'active'}</p></div><div className="export-actions"><button className="quiet" onClick={() => exportKb().catch(e => setError(e.message))}>Download ZIP</button><button className="primary" disabled={!evaluation || evaluation.issue_count > 0 || workspace.status === 'finalized'} onClick={finalize}>{workspace.status === 'finalized' ? 'Finalized' : 'Finalize workspace'}</button></div></div></section>}
    </>}
    <footer>ChromaDB · Kuzu · PaddleOCR · EXIF metadata</footer>
  </main>
}

function Metric({ label, value }) { return <div className="metric"><span>{label}</span><strong>{value}</strong></div> }
function GraphDiagram({ graph }) {
  const [zoom, setZoom] = useState(1)
  const [selectedId, setSelectedId] = useState(null)
  const scrollRef = useRef(null)
  const drag = useRef(null)
  const width = 1100
  const { positions, height } = useMemo(() => {
    const assets = graph.nodes.filter(node => node.type === 'Asset')
    const entities = graph.nodes.filter(node => node.type !== 'Asset')
    const rowHeight = 88
    const next = new Map()
    assets.forEach((node, index) => next.set(node.id, { x: 90, y: 58 + index * rowHeight }))
    entities.forEach((node, index) => next.set(node.id, { x: 730, y: 58 + index * rowHeight }))
    return { positions: next, height: Math.max(520, Math.max(assets.length, entities.length) * rowHeight + 100) }
  }, [graph.nodes])
  const selected = graph.nodes.find(node => node.id === selectedId)
  const labels = useMemo(() => new Map(graph.nodes.map(node => [node.id, node.label || node.name || node.id])), [graph.nodes])

  if (!graph.nodes.length) return <div className="list-empty">Run a search to display the graph for its current results.</div>

  return <div className="graph-viewer">
    <div className="graph-controls"><span>Drag empty canvas to pan · Select a node to inspect it</span><div><button className="quiet" aria-label="Zoom out" onClick={() => setZoom(value => Math.max(0.6, +(value - 0.2).toFixed(1)))}>−</button><span>{Math.round(zoom * 100)}%</span><button className="quiet" aria-label="Zoom in" onClick={() => setZoom(value => Math.min(2, +(value + 0.2).toFixed(1)))}>+</button><button className="quiet" onClick={() => { setZoom(1); setSelectedId(null); if (scrollRef.current) { scrollRef.current.scrollLeft = 0; scrollRef.current.scrollTop = 0 } }}>Reset</button></div></div>
    <div className="graph-scroll" ref={scrollRef}
      onPointerDown={event => {
        if (event.target.closest('.graph-node')) return
        drag.current = { x: event.clientX, y: event.clientY, left: event.currentTarget.scrollLeft, top: event.currentTarget.scrollTop }
        event.currentTarget.setPointerCapture(event.pointerId)
      }}
      onPointerMove={event => {
        if (!drag.current) return
        event.currentTarget.scrollLeft = drag.current.left - (event.clientX - drag.current.x)
        event.currentTarget.scrollTop = drag.current.top - (event.clientY - drag.current.y)
      }}
      onPointerUp={() => { drag.current = null }}
      onPointerCancel={() => { drag.current = null }}>
      <svg className="graph-svg" width={width * zoom} height={height * zoom} viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Interactive knowledge graph diagram">
        <text className="graph-column-label" x="90" y="28">ASSETS</text><text className="graph-column-label" x="730" y="28">EXTRACTED ENTITIES</text>
        {graph.edges.map((edge, index) => {
          const from = positions.get(edge.source), to = positions.get(edge.target)
          if (!from || !to) return null
          const startX = from.x + 260, endX = to.x
          const middleX = (startX + endX) / 2
          return <g key={`${edge.source}-${edge.target}-${index}`} className="graph-edge"><path d={`M ${startX} ${from.y + 28} C ${middleX} ${from.y + 28}, ${middleX} ${to.y + 28}, ${endX} ${to.y + 28}`} /><text x={middleX} y={(from.y + to.y) / 2 + 24}>{edge.type || 'RELATED'}</text></g>
        })}
        {graph.nodes.map(node => {
          const point = positions.get(node.id)
          const isAsset = node.type === 'Asset'
          const isSelected = selectedId === node.id
          const label = String(node.label || node.name || node.id)
          return <g key={node.id} className={`graph-node ${isAsset ? 'asset-node' : 'entity-node'} ${isSelected ? 'selected' : ''}`} transform={`translate(${point.x} ${point.y})`} onClick={() => setSelectedId(node.id)} role="button" tabIndex={0} onKeyDown={event => { if (event.key === 'Enter' || event.key === ' ') setSelectedId(node.id) }}>
            <rect width="260" height="58" rx="12" /><text className="node-label" x="14" y="25">{label.length > 30 ? `${label.slice(0, 27)}…` : label}</text><text className="node-kind" x="14" y="45">{node.type || 'Entity'}</text>
          </g>
        })}
      </svg>
    </div>
    {selected && <div className="graph-node-details"><strong>{selected.label || selected.name || selected.id}</strong><span>{selected.type || 'Entity'} · {graph.edges.filter(edge => edge.source === selected.id || edge.target === selected.id).length} connections</span><div>{graph.edges.filter(edge => edge.source === selected.id || edge.target === selected.id).slice(0, 8).map((edge, index) => <p key={index}>{edge.type}: {labels.get(edge.source) || edge.source} → {labels.get(edge.target) || edge.target}</p>)}</div></div>}
  </div>
}
function AssetList({ assets, workspaceId, review = false, onReview, reviewState = {}, compact = false }) {
  const [visibleCount, setVisibleCount] = useState(24)
  if (!assets.length) return <div className="list-empty">No assets yet.</div>
  const visibleAssets = assets.slice(0, visibleCount)
  return <><div className={`asset-list ${compact ? 'compact' : ''}`}>{visibleAssets.map(asset => {
    const action = reviewState[asset.id] || {}
    // Each record names its own workspace; the list can briefly be the previous workspace's after switching.
    const fileWorkspace = asset.workspace_id || workspaceId
    return <article className="asset" key={asset.id}><div className="asset-top"><div><strong>{asset.filename || asset.id}</strong><span>{asset.media_type} · {asset.status || 'retrieved'}</span></div>{review && <div className="review-action"><button className="approve" disabled={action.busy || asset.approved} onClick={() => onReview(asset, { approved: true, status: 'approved' })}>{action.busy ? 'Approving…' : asset.approved ? 'Approved ✓' : 'Approve'}</button>{action.message && <span role="status">{action.message}</span>}</div>}</div>{fileWorkspace && asset.media_type?.startsWith('image/') && <img className="asset-preview" src={`${API}/api/workspaces/${fileWorkspace}/assets/${asset.id}/file`} alt={asset.filename || 'Uploaded image preview'} loading="lazy" decoding="async" width="180" height="180" />}{fileWorkspace && asset.media_type === 'application/pdf' && <a className="file-link" href={`${API}/api/workspaces/${fileWorkspace}/assets/${asset.id}/file`} target="_blank" rel="noreferrer">Open PDF preview</a>}{asset.score != null && <span className="score">score {Number(asset.score).toFixed(3)} · {(asset.retrieved_by || []).join(' + ')}</span>}{asset.text && <p className="excerpt">{asset.text.slice(0, compact ? 420 : 800)}{asset.text.length > (compact ? 420 : 800) ? '…' : ''}</p>}{asset.metadata && <details><summary>Extracted metadata</summary><pre>{JSON.stringify(asset.metadata, null, 2)}</pre></details>}{review && <MetadataEditor asset={asset} reviewState={action} onSave={metadata => onReview(asset, { metadata })} />}</article>
  })}</div>{visibleCount < assets.length && <button className="quiet load-more" onClick={() => setVisibleCount(count => count + 24)}>Load 24 more ({assets.length - visibleCount} remaining)</button>}</>
}
function MetadataEditor({ asset, onSave, reviewState = {} }) { const [value, setValue] = useState(JSON.stringify(asset.metadata || {}, null, 2)); return <details><summary>Edit metadata JSON</summary><div className="editor"><textarea value={value} onChange={e => setValue(e.target.value)} rows={7} /><button className="quiet" disabled={reviewState.busy} onClick={() => { try { onSave(JSON.parse(value)) } catch { window.alert('Enter valid JSON first.') } }}>{reviewState.busy ? 'Saving…' : 'Save correction'}</button>{reviewState.message && <span role="status">{reviewState.message}</span>}</div></details> }
