import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  AlertTriangle, ArrowLeft, CalendarDays, CheckSquare, ClipboardCheck, ExternalLink, FolderPlus, Hash, Quote, RefreshCw,
  Search, ShieldCheck, X,
} from 'lucide-react'
import './search.css'
import { AnalysePanel, JobCard } from './AnalysePanel.jsx'
import { ACTIVE } from './jobs.js'
import { Card } from './Card.jsx'
import { SkyHero } from './SkyHero.jsx'
import { ActiveFilters, EntityView, Facets, Facts } from './Knowledge.jsx'
import { AddFactDialog, CurateView, Notice, RemoveFactDialog, SelectionBar } from './Curate.jsx'
import { CHANNEL, ICON, R, displayName, get, getActor, groupName, plural, post, setKindNames, shortDate, typeLabel } from './common.js'

const KIND_LABEL = { concept: 'concept', colour: 'colour', date: 'date', event: 'event', number: 'number', text: 'text' }
function lastChecked(c) {
  const runs = Object.values(c.sources || {}).map(s => s.last_run).filter(Boolean)
  if (c.job?.finished_at) runs.push(c.job.finished_at)
  return runs.sort().pop() || ''
}

function readHash() {
  const params = new URLSearchParams(window.location.hash.split('?')[1] || '')
  const ids = (params.get('f') || '').split(',').map(Number).filter(Boolean)
  return { c: params.get('c') || '', q: params.get('q') || '', a: Number(params.get('a')) || null, f: ids, e: Number(params.get('e')) || null,
    v: params.get('v') || '' }
}
// Filters (f) and the open entity page (e) stay in the URL until changed, so a link reproduces the view.
function writeHash(c, q, a = null, keep = {}) {
  const prev = new URLSearchParams(window.location.hash.split('?')[1] || '')
  const same = prev.get('c') === c
  const params = new URLSearchParams()
  if (c) params.set('c', c)
  if (q) params.set('q', q)
  if (a) params.set('a', a)
  const f = 'f' in keep ? keep.f : same ? prev.get('f') : null
  const e = 'e' in keep ? keep.e : same ? prev.get('e') : null
  const v = 'v' in keep ? keep.v : same ? prev.get('v') : null
  if (f) params.set('f', f)
  if (e) params.set('e', e)
  if (v) params.set('v', v)
  const next = `#search?${params.toString()}`
  if (window.location.hash !== next) window.history.replaceState(null, '', next)
}

function summariseWindows(windows) {
  if (!windows?.length) return null
  const sorted = [...windows].sort((a, b) => a[0].localeCompare(b[0]))
  if (sorted.length === 1) return sorted[0][0] === sorted[0][1] ? sorted[0][0] : `${sorted[0][0]} → ${sorted[0][1]}`
  // merge touching windows for display
  const merged = []
  for (const [a, b] of sorted) {
    const last = merged[merged.length - 1]
    const dayAfter = last && new Date(new Date(last[1]).getTime() + 86400000).toISOString().slice(0, 10)
    if (last && a <= dayAfter) last[1] = b > last[1] ? b : last[1]
    else merged.push([a, b])
  }
  if (merged.length <= 2) return merged.map(([a, b]) => `${a} → ${b}`).join(', ')
  return `${merged.length} windows, e.g. ${merged[0][0]} → ${merged[0][1]}`
}

export default function RetrievalSearch() {
  const initial = readHash()
  const [collections, setCollections] = useState([])
  const [coll, setColl] = useState(initial.c)
  // Per-collection data is stored with the collection it belongs to, so switching collection
  // shows nothing stale without having to reset state inside an effect.
  const [info, setInfo] = useState(null)
  const overview = info?.coll === coll ? info.overview : null
  const examples = info?.coll === coll ? info.examples : []
  const [query, setQuery] = useState(initial.q)
  const [result, setResult] = useState(null)
  const [clusterState, setCluster] = useState(null)
  const cluster = clusterState?.coll === coll ? clusterState : null
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [selected, setSelectedState] = useState(initial.a)
  const setSelected = id => { setSelectedState(id); writeHash(coll, result?.query || query, id) }
  const ran = useRef(false)
  const [filterIds, setFilterIds] = useState(initial.f)
  const [entityId, setEntityId] = useState(initial.e)
  const [browseState, setBrowse] = useState(null)  // images and counts when there is no query
  const [curating, setCurating] = useState(initial.v === 'curate')
  const [version, setVersion] = useState(0)       // bumps after every correction, so every view refetches
  const [notice, setNotice] = useState(null)
  const [selecting, setSelecting] = useState(false)
  const [picked, setPicked] = useState(() => new Set())
  const [dialog, setDialog] = useState(null)      // 'add' | 'remove'
  const togglePick = id => setPicked(s => { const n = new Set(s); if (n.has(id)) n.delete(id); else n.add(id); return n })
  const pick = { on: selecting, set: picked, toggle: togglePick }
  const browseKey = `${coll}|${filterIds.join(',')}`
  const browse = browseState?.key === browseKey ? browseState : null
  const [showAnalyse, setShowAnalyse] = useState(false)
  const [watching, setWatching] = useState(() => new Set())  // jobs started or seen running in this page
  const current = collections.find(c => c.name === coll)
  const anyActive = collections.some(c => c.job && ACTIVE.has(c.job.status))
  const jobs = collections.map(c => c.job).filter(j => j && (ACTIVE.has(j.status) || watching.has(j.collection)))

  const refreshCollections = useCallback(() => get('/collections').then(list => {
    setCollections(list)
    setWatching(w => {
      const running = list.filter(c => c.job && ACTIVE.has(c.job.status) && !w.has(c.name))
      return running.length ? new Set([...w, ...running.map(c => c.name)]) : w
    })
    return list
  }), [])

  useEffect(() => {
    refreshCollections().then(list => {
      if (!coll && list.length) setColl(list[0].name)
      if (!list.length) setShowAnalyse(true)
    }).catch(e => setError(e.message))
  }, []) // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {  // live progress while anything is being analysed
    if (!anyActive) return
    const timer = setInterval(() => { refreshCollections().catch(() => {}) }, 1500)
    return () => clearInterval(timer)
  }, [anyActive, refreshCollections])

  // Reload the browse view and examples when the selected collection finishes an analysis.
  const finishedAt = current?.job && !ACTIVE.has(current.job.status) ? current.job.finished_at : null
  const hasImages = (current?.assets || 0) > 0
  useEffect(() => {
    if (!coll || !hasImages) return
    Promise.all([get(`/collections/${coll}/overview`), get(`/collections/${coll}/examples`)])
      .then(([o, e]) => setInfo({ coll, overview: o, examples: e }))
      .catch(e => setError(e.message))
  }, [coll, finishedAt, hasImages])

  async function startRescan(name) {
    try {
      await get(`/collections/${name}/index`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' })
      setWatching(w => new Set([...w, name]))
      await refreshCollections()
    } catch (e) { setError(e.message) }
  }
  async function cancelJob(name) {
    try { await get(`/collections/${name}/index/cancel`, { method: 'POST' }); await refreshCollections() } catch (e) { setError(e.message) }
  }
  function dismissJob(name) { setWatching(w => { const n = new Set(w); n.delete(name); return n }) }
  async function analysisStarted(name) {
    setShowAnalyse(false)
    setWatching(w => new Set([...w, name]))
    await refreshCollections().catch(e => setError(e.message))
  }

  const run = useCallback(async (q, c = coll, f = filterIds) => {
    const text = (q ?? query).trim()
    if (!text || !c) return
    setBusy(true); setError(''); setCluster(null); setEntityId(null)
    try {
      const t0 = performance.now()
      const out = await post(`/collections/${c}/search`, { query: text, limit: 60, entities: f })
      out.roundtrip_ms = Math.round(performance.now() - t0)
      setResult(out)
      writeHash(c, text, null, { e: null })
    } catch (e) { setError(e.message) } finally { setBusy(false) }
  }, [coll, query, filterIds])

  // Names people gave kinds (Curate › Kinds) are used wherever a kind is shown.
  const [, setKindsLoaded] = useState('')
  useEffect(() => {
    if (!coll) return
    let live = true
    get(`/collections/${coll}/types`).then(list => { if (live) { setKindNames(list); setKindsLoaded(`${coll}:${version}`) } }).catch(() => {})
    return () => { live = false }
  }, [coll, version])

  // Without a query: the images matching the filters (newest first) and counts for the sidebar.
  const searching = !!result
  useEffect(() => {
    if (!coll || !hasImages || searching) return
    let live = true
    post(`/collections/${coll}/browse`, { entities: filterIds, limit: 120 })
      .then(out => { if (live) setBrowse({ key: `${coll}|${filterIds.join(',')}`, ...out }) })
      .catch(e => setError(e.message))
    return () => { live = false }
  }, [coll, filterIds, hasImages, searching, finishedAt, version])

  // Every correction goes through here: sent with the person's name, confirmed in a notice with Undo,
  // and followed by a refresh of whatever is on screen.
  const act = useCallback(async (path, body, describe) => {
    try {
      const out = await post(`/collections/${coll}${path}`, { ...body, actor: getActor() })
      setNotice({ text: describe(out), audit: out.audit })
      setVersion(v => v + 1)
      if (result) run(result.query)
      return out
    } catch (e) { setError(e.message); return null }
  }, [coll, result, run])
  const undo = useCallback(async auditId => {
    try {
      await post(`/collections/${coll}/history/${auditId}/undo`, { actor: getActor() })
      setNotice({ text: 'Undone' })
      setVersion(v => v + 1)
      if (result) run(result.query)
    } catch (e) { setError(e.message) }
  }, [coll, result, run])
  function stopSelecting() { setSelecting(false); setPicked(new Set()) }
  function openCurate() {
    setCurating(true); setEntityId(null); stopSelecting()
    writeHash(coll, result?.query || '', null, { v: 'curate', e: null }); window.scrollTo({ top: 0 })
  }
  function closeCurate() { setCurating(false); writeHash(coll, result?.query || '', null, { v: null }) }

  async function moreBrowse() {
    try {
      const out = await post(`/collections/${coll}/browse`, { entities: filterIds, limit: 120, offset: browse.results.length })
      setBrowse(b => ({ ...b, results: [...b.results, ...out.results] }))
    } catch (e) { setError(e.message) }
  }
  function applyFilters(next) {
    setFilterIds(next); setEntityId(null); setCluster(null)
    writeHash(coll, result?.query || '', null, { f: next.join(','), e: null })
    if (result) run(result.query, coll, next)
  }
  const toggleFilter = id => applyFilters(filterIds.includes(id) ? filterIds.filter(x => x !== id) : [...filterIds, id])
  function openEntity(id) {
    setSelectedState(null); setEntityId(id); setCurating(false)
    writeHash(coll, result?.query || '', null, { e: String(id), v: null })
    window.scrollTo({ top: 0 })
  }
  function closeEntity() { setEntityId(null); writeHash(coll, result?.query || '', null, { e: null }) }
  function clearSearch() { setResult(null); setQuery(''); writeHash(coll, '', null, {}) }

  useEffect(() => {  // run the query from the URL once the collection is known
    if (!ran.current && coll && initial.q) { ran.current = true; run(initial.q, coll) }
  }, [coll]) // eslint-disable-line react-hooks/exhaustive-deps

  function pickExample(q) { setQuery(q); run(q) }
  function switchCollection(name) {
    setColl(name); setResult(null); setQuery(''); setFilterIds([]); setEntityId(null); setCurating(false); stopSelecting()
    writeHash(name, '', null, { f: null, e: null, v: null })
  }
  async function openCluster(c) {
    setResult(null); setQuery(''); setEntityId(null)
    try { setCluster({ ...c, coll, items: await get(`/collections/${coll}/clusters/${c.id}?limit=120`) }) } catch (e) { setError(e.message) }
  }

  const learn = overview?.learn
  const grid = result ? result.results : cluster ? cluster.items : null
  const facets = (result ? result.facets : browse?.facets) || []

  return <div className="rs">
    <SkyHero coll={coll} onOpen={openCluster}
      prints={(overview?.clusters || []).filter(c => c.covers?.length).slice(0, 5).map(c => ({ id: c.covers[0], cluster: c }))}>
      <h1>Image search</h1>
      <p>Find any picture in the archive by what it shows, the words and numbers printed on it, or the date it was made</p>
      {collections.length > 0 && <span className="rec">{plural(collections.reduce((n, c) => n + (c.assets || 0), 0), 'image')} across {plural(collections.length, 'collection')} · originals never changed</span>}
    </SkyHero>

    <div className="rs-section-head">
      <h2>Collections</h2>
      <div className="rs-section-actions">
        {hasImages && <button className="quiet" aria-pressed={curating} onClick={() => curating ? closeCurate() : openCurate()}>
          <ClipboardCheck {...ICON} />Curate
        </button>}
        <button className="quiet" aria-expanded={showAnalyse} onClick={() => setShowAnalyse(v => !v)}>
          <FolderPlus {...ICON} />Analyse a folder
        </button>
      </div>
    </div>
    <section className="rs-collections">
      {collections.map(c => {
        const running = c.job && ACTIVE.has(c.job.status)
        const folders = Object.keys(c.sources || {})
        const checked = lastChecked(c)
        return <div key={c.name} className={`rs-coll ${c.name === coll ? 'active' : ''}`}>
          <button className="rs-coll-main" onClick={() => switchCollection(c.name)} aria-pressed={c.name === coll}>
            <strong>{displayName(c.name)}</strong>
            {running ? <span className="live"><i />{c.job.status === 'analysing' && c.job.progress?.todo
              ? `Analysing · ${Math.round((100 * c.job.progress.done) / c.job.progress.todo)}%` : displayName(c.job.status)}</span>
              : <span className="rec">{plural(c.assets, 'image')}{checked ? ` · checked ${shortDate(checked)}` : ''}</span>}
          </button>
          {folders.length > 0 && !running && <button className="rs-coll-rescan" onClick={() => startRescan(c.name)}
            title={`Analyse new or changed images in:\n${folders.join('\n')}`}><RefreshCw {...ICON} />Check for new images</button>}
        </div>
      })}
    </section>

    {showAnalyse && <AnalysePanel api={get} collections={collections} onStarted={analysisStarted} onClose={() => setShowAnalyse(false)} />}

    {jobs.length > 0 && <section className="rs-jobs">
      {jobs.map(j => <JobCard key={j.collection} job={j} onCancel={() => cancelJob(j.collection)} onDismiss={() => dismissJob(j.collection)}
        onOpen={() => { switchCollection(j.collection); dismissJob(j.collection) }} />)}
    </section>}

    {current && current.assets === 0 && !showAnalyse && <p className="rs-empty">This collection has no images yet{current.job && ACTIVE.has(current.job.status) ? '. They appear here as the analysis finishes' : ''}</p>}

    <form className="rs-search" role="search" onSubmit={e => { e.preventDefault(); run() }}>
      <label>
        <Search {...ICON} />
        <input value={query} onChange={e => setQuery(e.target.value)} placeholder={current ? `Search ${displayName(current.name).toLowerCase()}` : 'Search'} aria-label="Search" />
      </label>
      <button className="primary" disabled={busy || !query.trim()}>{busy ? 'Searching…' : 'Search'}</button>
    </form>

    {examples.length > 0 && <section className="rs-examples" aria-label="Example searches">
      <span>Try</span>
      {examples.map(e => <button key={e.kind + e.query} title={e.why} onClick={() => pickExample(e.query)}>
        {e.query}<em>{KIND_LABEL[e.kind] || e.kind}</em>
      </button>)}
    </section>}

    {error && <div className="error" role="alert">{error}<button onClick={() => setError('')}>Dismiss</button></div>}

    {hasImages && <div className={`rs-body ${facets.length && !curating ? '' : 'solo'}`}>
      {facets.length > 0 && !curating && <Facets coll={coll} facets={facets} palette={overview?.palette} selected={filterIds}
        scope={result ? 'these results' : filterIds.length ? 'the filtered images' : 'the whole collection'}
        onToggle={toggleFilter} onOpenEntity={openEntity} onClear={() => applyFilters([])} />}

      <div className="rs-main">
        {!entityId && !curating && <ActiveFilters facets={facets} selected={filterIds} palette={overview?.palette} onToggle={toggleFilter} />}

        {curating ? <CurateView coll={coll} version={version} act={act} onBack={closeCurate} onUndo={undo}
          onOpenAsset={id => setSelected(id)} onOpenEntity={openEntity} />
          : entityId ? <EntityView key={`${coll}:${entityId}:${version}`} coll={coll} id={entityId} palette={overview?.palette}
          onBack={closeEntity} onFilter={id => applyFilters(filterIds.includes(id) ? filterIds : [...filterIds, id])}
          onOpenEntity={openEntity} onOpenAsset={id => setSelected(id)} act={act} pick={pick} />
          : <>
            {result && <Understood result={result} palette={overview?.palette} />}

            {grid && <section>
              <div className="rs-grid-head">
                <h2>{result ? plural(result.results.length, 'result') : displayName(groupName(cluster.terms))}</h2>
                {cluster && <button className="link" onClick={() => setCluster(null)}><ArrowLeft {...ICON} />All groups</button>}
                <span className="rs-head-actions">
                  {grid.length > 0 && !selecting && <button className="link" onClick={() => setSelecting(true)}><CheckSquare {...ICON} />Select</button>}
                  {result && <button className="link" onClick={clearSearch}><X {...ICON} />Clear search</button>}
                </span>
              </div>
              {grid.length === 0 && <p className="rs-empty">Nothing matched{filterIds.length ? ' with these filters. Try removing one' : '. Try fewer words, or remove the date'}</p>}
              <div className="rs-grid">
                {grid.map((r, i) => <Card key={r.id} r={r} rank={result ? i + 1 : null} coll={coll} onOpen={() => setSelected(r.id)}
                  onPick={selecting ? () => togglePick(r.id) : undefined} picked={picked.has(r.id)} />)}
              </div>
            </section>}

            {!grid && filterIds.length > 0 && browse && <section>
              <div className="rs-grid-head">
                <h2>{plural(browse.total, 'image')}</h2>
                <span className="rs-head-actions">
                  {!selecting && browse.total > 0 && <button className="link" onClick={() => setSelecting(true)}><CheckSquare {...ICON} />Select</button>}
                  <span className="rec">newest first</span>
                </span>
              </div>
              {browse.total === 0 && <p className="rs-empty">No image has all of these. Try removing a filter</p>}
              <div className="rs-grid">
                {browse.results.map(r => <Card key={r.id} r={r} coll={coll} onOpen={() => setSelected(r.id)}
                  onPick={selecting ? () => togglePick(r.id) : undefined} picked={picked.has(r.id)} />)}
              </div>
              {browse.results.length < browse.total && <div className="rs-more">
                <button className="quiet" onClick={moreBrowse}>Show more</button>
                <span className="rec">{browse.results.length.toLocaleString()} of {browse.total.toLocaleString()}</span>
              </div>}
            </section>}

            {!grid && !filterIds.length && overview && <section>
              <div className="rs-grid-head">
                <h2>Groups in this collection</h2>
                <span className="rec">{plural(overview.clusters.length, 'group')} · {overview.date_range[0]} → {overview.date_range[1]}</span>
              </div>
              <div className="rs-cluster-grid">
                {overview.clusters.map(c => <button key={c.id} className="rs-cluster" onClick={() => openCluster(c)}>
                  <div className="covers">{c.covers.slice(0, 4).map(id => <img key={id} loading="lazy" src={`${R}/collections/${coll}/assets/${id}/thumb`} alt="" />)}</div>
                  <strong>{displayName(groupName(c.terms))}</strong>
                  <span className="rec">{plural(c.size, 'image')}</span>
                </button>)}
              </div>
            </section>}
          </>}
      </div>
    </div>}

    {learn && <details className="rs-foot">
      <summary>How this collection was learned</summary>
      <p>{plural(learn.vocab, 'term')} found in names, metadata and printed text, {learn.visual_terms.toLocaleString()} of them confirmed by the pictures · {plural(learn.propagated_tags, 'tag')} shared between look-alike images · {plural(learn.clusters, 'group')}</p>
      <p>Search weights: {Object.entries(overview.weights || {}).map(([k, v]) => `${CHANNEL[k]?.label || k} ${v}`).join(' · ')}</p>
    </details>}

    {selected && <Detail key={`${coll}:${selected}`} coll={coll} id={selected} query={result?.parsed} palette={overview?.palette}
      onClose={() => setSelected(null)} onOpen={setSelected} onEntity={openEntity} act={act} version={version} />}

    {selecting && <SelectionBar count={picked.size} onClear={() => setPicked(new Set())} onDone={stopSelecting}
      onAll={() => setPicked(new Set([...picked, ...(entityId ? [...document.querySelectorAll('[data-asset]')].map(n => Number(n.dataset.asset)) : (grid || browse?.results || []).map(r => r.id))]))}
      onAdd={() => setDialog('add')} onRemove={() => setDialog('remove')} />}
    {dialog === 'add' && <AddFactDialog coll={coll} count={picked.size} onClose={() => setDialog(null)}
      onSubmit={(type, label) => act('/facts/add', { asset_ids: [...picked], type, label },
        o => `Added ${typeLabel(o.entity.type)} “${o.entity.label}” to ${plural(o.added, 'image')}${o.already ? ` (${o.already} already had it)` : ''}`)
        .then(o => { if (o) setDialog(null) })} />}
    {dialog === 'remove' && <RemoveFactDialog coll={coll} ids={[...picked]} onClose={() => setDialog(null)}
      onRemove={f => act('/facts/reject', { asset_ids: [...picked], entity_id: f.id },
        o => `Removed ${typeLabel(f.type)} “${f.label}” from ${plural(o.rejected, 'image')}`).then(o => { if (o) setDialog(null) })} />}
    <Notice notice={notice} onUndo={undo} onClose={() => setNotice(null)} />
  </div>
}

function Understood({ result, palette }) {
  const p = result.parsed
  const when = summariseWindows(p.windows)
  return <section className="rs-understood">
    <span>Read as</span>
    {p.notes.filter(n => n.startsWith('event')).map(n => <span key={n} className="chip"><CalendarDays {...ICON} />{n.replace('event ', '').replace(/ -> .*/, '')}</span>)}
    {when && <span className="chip" title={p.windows.map(w => w.join(' → ')).join('\n')}><CalendarDays {...ICON} />{when}</span>}
    {[...new Set(p.colours)].map(c => <span key={c} className="chip"><i style={{ background: palette?.[c] || c }} />{c}</span>)}
    {p.raw_identifiers.map(x => <span key={x} className="chip num"><Hash {...ICON} />{x}</span>)}
    {p.content && <span className="chip"><Quote {...ICON} />{p.content}</span>}
    {result.relaxed_date_filter && <span className="chip warn"><AlertTriangle {...ICON} />Nothing in that date range, showing the best matches from any date</span>}
    <span className="timing" title={`Round trip ${result.roundtrip_ms} ms\n${Object.entries(result.timing_ms).map(([k, v]) => `${k}: ${v} ms`).join('\n')}`}>
      {Math.round(result.timing_ms.total)} ms
    </span>
  </section>
}

function norm(s) { return (s || '').toLowerCase().replace(/[^0-9a-z]/g, '') }

function Detail({ coll, id, query, palette, onClose, onOpen, onEntity, act, version }) {
  const [data, setData] = useState(null)
  const [similar, setSimilar] = useState([])
  const [tab, setTab] = useState('overview')
  const [boxes, setBoxes] = useState(true)
  const [verify, setVerify] = useState(null)
  const [error, setError] = useState('')

  useEffect(() => {
    get(`/collections/${coll}/assets/${id}`).then(setData).catch(e => setError(e.message))
  }, [coll, id, version])
  useEffect(() => {
    get(`/collections/${coll}/assets/${id}/similar?limit=12`).then(setSimilar).catch(() => {})
  }, [coll, id])
  useEffect(() => {
    const onKey = e => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  const needles = useMemo(() => {
    if (!query) return []
    const words = (query.content || '').split(/\s+/).filter(w => w.length >= 3).map(norm)
    return [...new Set([...words, ...query.raw_identifiers.map(norm)])].filter(Boolean)
  }, [query])

  if (error) return <Modal onClose={onClose}><div className="error">{error}</div></Modal>
  if (!data) return <Modal onClose={onClose}><p className="muted rs-loading">Loading…</p></Modal>
  const rec = data.record, raw = rec.raw, d = rec.derived
  const words = d.ocr?.words || []
  const W = raw.image.width, H = raw.image.height
  const hit = w => needles.some(n => norm(w.text).includes(n) && n.length >= 2)

  return <Modal onClose={onClose}>
    <div className="rs-detail">
      <div className="rs-detail-img">
        <div className="mount"><div className="frame">
          <img src={`${R}/collections/${coll}/assets/${id}/file`} alt={raw.file.filename} />
          {boxes && words.length > 0 && <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none">
            {words.map((w, i) => <rect key={i} x={w.box[0]} y={w.box[1]} width={w.box[2]} height={w.box[3]}
              className={hit(w) ? 'hit' : w.conf >= 60 ? 'ok' : 'low'}><title>{`${w.text} (${Math.round(w.conf)}%, ${w.pass})`}</title></rect>)}
          </svg>}
        </div></div>
        <div className="row">
          {words.length > 0 ? <label><input type="checkbox" checked={boxes} onChange={e => setBoxes(e.target.checked)} />Outline printed text · {plural(words.length, 'word')}</label> : <span />}
          <a className="link" href={`${R}/collections/${coll}/assets/${id}/file`} target="_blank" rel="noreferrer">Open original<ExternalLink {...ICON} /></a>
        </div>
      </div>
      <div className="rs-detail-info">
        <h2 title={raw.file.relative_path}>{raw.file.filename}</h2>
        <span className="rec">{[d.date, `${raw.image.width}×${raw.image.height}`, raw.file.sha256.slice(0, 12)].join(' · ')}</span>
        <nav className="tabs">{[['overview', 'Overview'], ['facts', `Facts (${new Set((data.entities || []).filter(e => !e.rejected).map(e => e.id)).size})`], ['text', `Text in image (${words.length})`], ['meta', 'All metadata'], ['similar', 'More like this']].map(([k, l]) =>
          <button key={k} className={tab === k ? 'active' : ''} onClick={() => setTab(k)}>{l}</button>)}</nav>

        {tab === 'overview' && <div className="kv">
          <div><span>Date</span><b>{d.date} <small>from {d.date_source}</small></b></div>
          <div><span>All dates found</span><b>{d.date_candidates.map(c => `${c.date} (${c.source})`).join(', ')}</b></div>
          <div><span>File</span><b>{raw.file.relative_path} · {(raw.file.bytes / 1024).toFixed(0)} KB · {raw.image.width}×{raw.image.height} {raw.image.format}</b></div>
          <div><span>SHA-256</span><b className="mono">{raw.file.sha256}</b></div>
          <div><span>Record integrity</span><b>
            {verify ? (verify.ok
              ? <span className="verify ok"><ShieldCheck {...ICON} />Original unchanged · checksum matches</span>
              : <span className="verify bad"><AlertTriangle {...ICON} />{verify.reason || 'Checksum differs from the analysed file'}</span>)
              : <button className="quiet" onClick={() => get(`/collections/${coll}/assets/${id}/verify`).then(setVerify).catch(e => setVerify({ ok: false, reason: e.message }))}>Verify checksum</button>}
          </b></div>
          <div><span>Colours</span><b className="swatches">{d.colours.foreground.map(c => <span key={c.name}><i style={{ background: palette?.[c.name] || c.name }} />{c.name} {Math.round(c.share * 100)}%</span>)}
            {d.colours.background && <small> background {d.colours.background}</small>}</b></div>
          <div><span>Learned tags</span><b>{data.learned_tags.length ? data.learned_tags.map(t => `${t.term} (${Math.round(t.conf * 100)}%)`).join(', ') : '—'}</b></div>
          <div><span>Group</span><b>{data.cluster ? displayName(groupName(JSON.parse(data.cluster.terms))) : '—'}</b></div>
          <div><span>Image model</span><b>{d.embedding_model}</b></div>
          <div><span>Text reading</span><b>{d.ocr.engine || d.ocr.skipped || '—'} {d.ocr.passes ? `(${d.ocr.passes.join(' + ')})` : ''}</b></div>
          <div><span>Near-duplicate hash</span><b className="mono">{d.phash}</b></div>
        </div>}

        {tab === 'facts' && <Facts entities={data.entities} palette={palette} onOpenEntity={onEntity} act={act} assetId={id} />}

        {tab === 'text' && <div className="rs-ocr">
          {words.length === 0 ? <p className="muted">No text was found in this image.</p> :
            <p>{d.ocr.text.split(/(\s+)/).map((t, i) => needles.some(n => n.length >= 2 && norm(t).includes(n)) ? <mark key={i}>{t}</mark> : t)}</p>}
        </div>}

        {tab === 'meta' && <pre className="rs-json">{JSON.stringify({ file: raw.file, image: raw.image, exif: raw.exif, iptc: raw.iptc, info: raw.info }, null, 2)}</pre>}

        {tab === 'similar' && <div className="rs-similar">
          {similar.map(s => <button key={s.id} onClick={() => onOpen(s.id)} title={`similarity ${s.score.toFixed(3)}`}>
            <img loading="lazy" src={`${R}/collections/${coll}/assets/${s.id}/thumb`} alt="" />
          </button>)}
        </div>}
      </div>
    </div>
  </Modal>
}

function Modal({ children, onClose }) {
  return <div className="rs-modal" onMouseDown={e => e.target === e.currentTarget && onClose()}>
    <div className="rs-modal-body">
      <button className="rs-close" onClick={onClose} aria-label="Close"><X {...ICON} /></button>
      {children}
    </div>
  </div>
}
