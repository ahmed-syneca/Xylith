import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  AlertTriangle, ArrowLeft, CalendarDays, CheckSquare, ClipboardCheck, ExternalLink, FolderPlus, Hash, Quote, RefreshCw,
  MessageSquareText, Search, ShieldCheck, X,
} from 'lucide-react'
import './search.css'
import { AnalysePanel, JobCard } from './AnalysePanel.jsx'
import { AskPanel, readBy, readerTag } from './AskPanel.jsx'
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
  // one panel at a time, like tabs: 'ask' (Documents), 'mirage' (Documents, Mirage alone) or 'analyse'
  const [panel, setPanel] = useState(null)
  const showAnalyse = panel === 'analyse', showAsk = panel === 'ask', showMirage = panel === 'mirage'
  const togglePanel = p => setPanel(v => (v === p ? null : p))
  // with a Documents tab open, only the collections that tab read are listed
  const shownCollections = showAsk ? collections.filter(c => readBy(c, 'full'))
    : showMirage ? collections.filter(c => readBy(c, 'mirage')) : collections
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
      if (!list.length) setPanel('analyse')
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
    setPanel(v => (v === 'analyse' ? null : v))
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

  async function moreSearch() {
    try {
      const out = await post(`/collections/${coll}/search`, { query: result.query, limit: 60, offset: result.results.length, entities: filterIds })
      setResult(r => ({ ...r, results: [...r.results, ...out.results], has_more: out.has_more }))
    } catch (e) { setError(e.message) }
  }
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
        <button className="quiet" aria-expanded={showAsk} onClick={() => togglePanel('ask')}>
          <MessageSquareText {...ICON} />Documents
        </button>
        <button className="quiet" aria-expanded={showMirage} onClick={() => togglePanel('mirage')}
          title="Read documents with Mirage alone (no PaddleOCR), to compare">
          <MessageSquareText {...ICON} />Documents (Mirage only)
        </button>
        <button className="quiet" aria-expanded={showAnalyse} onClick={() => togglePanel('analyse')}>
          <FolderPlus {...ICON} />Analyse a folder
        </button>
      </div>
    </div>
    {(showAsk || showMirage) && !shownCollections.length && <p className="rs-note">
      No collection has been read {showMirage ? 'with Mirage alone' : 'with Mirage + PaddleOCR'} yet: load documents below.</p>}
    <section className="rs-collections">
      {shownCollections.map(c => {
        const running = c.job && ACTIVE.has(c.job.status)
        const folders = Object.keys(c.sources || {})
        const checked = lastChecked(c)
        return <div key={c.name} className={`rs-coll ${c.name === coll ? 'active' : ''}`}>
          <button className="rs-coll-main" onClick={() => switchCollection(c.name)} aria-pressed={c.name === coll}>
            <strong>{displayName(c.name)}</strong>
            {running ? <span className="live"><i />{['analysing', 'labelling', 'reading'].includes(c.job.status) && c.job.progress?.todo
              ? `${displayName(c.job.status)}${c.job.mode === 'mirage' ? ' (Mirage only)' : c.job.mode === 'documents' ? ' (Mirage + PaddleOCR)' : ''} · ${Math.round((100 * c.job.progress.done) / c.job.progress.todo)}%` : displayName(c.job.status)}</span>
              : <span className="rec">{plural(c.assets, 'image')}{checked ? ` · checked ${shortDate(checked)}` : ''}</span>}
            {readerTag(c) && <span className={`rs-coll-reader ${c.read?.full && c.read?.mirage ? 'both' : c.read?.mirage ? 'mirage' : 'full'}`}
              title={`Documents read: ${c.read.full || 0} with Mirage + PaddleOCR, ${c.read.mirage || 0} with Mirage alone`}>{readerTag(c)}</span>}
          </button>
          {folders.length > 0 && !running && <button className="rs-coll-rescan" onClick={() => startRescan(c.name)}
            title={`Analyse new or changed images in:\n${folders.join('\n')}`}><RefreshCw {...ICON} />Check for new images</button>}
        </div>
      })}
    </section>

    {showAsk && <AskPanel coll={coll} collections={collections} onOpen={(name, id) => { if (name !== coll) switchCollection(name); setSelected(id) }}
      onStarted={name => { setWatching(w => new Set([...w, name])); refreshCollections().catch(e => setError(e.message)) }} onClose={() => setPanel(null)} />}
    {showMirage && <AskPanel key="mirage" reader="mirage" coll={coll} collections={collections} onOpen={(name, id) => { if (name !== coll) switchCollection(name); setSelected(id) }}
      onStarted={name => { setWatching(w => new Set([...w, name])); refreshCollections().catch(e => setError(e.message)) }} onClose={() => setPanel(null)} />}

    {showAnalyse && <AnalysePanel api={get} collections={collections} onStarted={analysisStarted} onClose={() => setPanel(null)} />}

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
                <h2>{result ? (result.date_total ? `${plural(result.date_total, 'image')} from this date` : plural(result.results.length, 'result')) : displayName(groupName(cluster.terms))}</h2>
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
              {result?.has_more && <div className="rs-more">
                <button className="quiet" onClick={moreSearch}>Show more</button>
                <span className="rec">{result.results.length.toLocaleString()} shown{result.date_total ? ` of ${result.date_total.toLocaleString()}` : ''}</span>
              </div>}
            </section>}

            {!grid && browse && (filterIds.length > 0 || !overview?.clusters?.length || browse.total <= 120) && <section>
              <div className="rs-grid-head">
                <h2>{filterIds.length ? plural(browse.total, 'image') : `All ${plural(browse.total, 'image')}`}</h2>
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

            {!grid && !filterIds.length && overview?.clusters?.length > 0 && <section>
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
      {learn.grouped_by
        ? <p>{plural(learn.vocab, 'term')} found in names, metadata and printed text · {plural(learn.labelled, 'image')} named by Mirage · {plural(learn.clusters, 'group')}, one per object Mirage named</p>
        : <p>{plural(learn.vocab, 'term')} found in names, metadata and printed text, {learn.visual_terms.toLocaleString()} of them confirmed by the pictures · {plural(learn.propagated_tags, 'tag')} shared between look-alike images · {plural(learn.clusters, 'group')}</p>}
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

// One colour per detected object, in order (as in Mirage's own viewer)
const DET_COLORS = ['#f2876b', '#5cc8f0', '#8ad96b', '#f5c851', '#d98ff0', '#5ee0c1', '#f07fa8', '#a3a8ff']

function Detail({ coll, id, query, palette, onClose, onOpen, onEntity, act, version }) {
  const [data, setData] = useState(null)
  const [similar, setSimilar] = useState(null)
  const [tab, setTab] = useState('overview')
  const [boxes, setBoxes] = useState(true)
  const [objs, setObjs] = useState(true)
  const [verify, setVerify] = useState(null)
  const [error, setError] = useState('')

  useEffect(() => {
    get(`/collections/${coll}/assets/${id}`).then(setData).catch(e => setError(e.message))
  }, [coll, id, version])
  useEffect(() => {
    setSimilar(null)
    get(`/collections/${coll}/assets/${id}/similar?limit=24`).then(setSimilar).catch(() => setSimilar({ labelled: true, results: [] }))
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
  const W = raw.image.width, H = raw.image.height
  const vl = data.vlm_labels
  // Words in the picture: Tesseract's if it ran, else the ones Mirage read (box 0-1000 -> pixels)
  const mirageWords = (vl?.text || []).filter(t => Array.isArray(t.bbox) && t.bbox.length === 4).map(t => ({
    text: t.text, conf: 100 * t.score, pass: 'Mirage',
    box: [t.bbox[0] * W / 1000, t.bbox[1] * H / 1000, (t.bbox[2] - t.bbox[0]) * W / 1000, (t.bbox[3] - t.bbox[1]) * H / 1000],
  }))
  // ... or, best of all, the lines the Documents tab read (Mirage + PaddleOCR), one per line
  const dt = data.doc_text
  const docWords = (dt?.lines || []).filter(t => Array.isArray(t.bbox) && t.bbox.length === 4).map(t => ({
    text: t.text, conf: 100 * t.score, pass: t.read_by,
    box: [t.bbox[0] * W / 1000, t.bbox[1] * H / 1000, (t.bbox[2] - t.bbox[0]) * W / 1000, (t.bbox[3] - t.bbox[1]) * H / 1000],
  }))
  const docRead = docWords.length > 0
  const tesseract = !docRead && (d.ocr?.words || []).length > 0
  const words = docRead ? docWords : tesseract ? d.ocr.words : mirageWords
  const wordsText = docRead ? docWords.map(w => w.text).join('\n') : tesseract ? d.ocr.text : mirageWords.map(w => w.text).join(' ')
  const readBy = docRead ? (docWords.some(w => w.pass === 'paddleocr') ? 'Mirage + PaddleOCR' : 'Mirage') : tesseract ? d.ocr.engine : 'Mirage'
  const caption = vl?.caption || dt?.caption, scene = vl?.scene || dt?.scene, regions = vl?.regions?.length ? vl.regions : dt?.regions
  const listOf = v => typeof v === 'string' ? v : Array.isArray(v) ? v.map(listOf).filter(Boolean).join(', ')
    : v && typeof v === 'object' ? Object.entries(v).map(([k, x]) => `${k.replace(/_/g, ' ')}: ${listOf(x)}`).join(' · ') : v == null ? '' : String(v)
  const hit = w => needles.some(n => norm(w.text).includes(n) && n.length >= 2)
  // Objects the vision model detected: box [x1, y1, x2, y2] and outline polygon, on a 0-1000 scale
  const dets = (data.vlm_labels?.detections || []).map((o, i) => ({ ...o, i, c: DET_COLORS[i % DET_COLORS.length] }))
    .filter(o => Array.isArray(o.bbox) && o.bbox.length === 4)
  const byIndex = Object.fromEntries(dets.map(o => [o.i, o]))
  const rels = (data.vlm_labels?.relations || []).filter(r => byIndex[r.subject] && byIndex[r.object])
  // boxes are on a 0-1000 scale of each side; draw in units of equal size so arrowheads keep their shape
  const sy = H / W
  const centre = o => [(o.bbox[0] + o.bbox[2]) / 2, ((o.bbox[1] + o.bbox[3]) / 2) * sy]

  return <Modal onClose={onClose}>
    <div className="rs-detail">
      <div className="rs-detail-img">
        <div className="mount"><div className="frame">
          <img src={`${R}/collections/${coll}/assets/${id}/file`} alt={raw.file.filename} />
          {boxes && words.length > 0 && <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none">
            {words.map((w, i) => <rect key={i} x={w.box[0]} y={w.box[1]} width={w.box[2]} height={w.box[3]}
              className={hit(w) ? 'hit' : w.conf >= 60 ? 'ok' : 'low'}><title>{`${w.text} (${Math.round(w.conf)}%, ${w.pass})`}</title></rect>)}
          </svg>}
          {objs && dets.length > 0 && <svg className="dets" viewBox={`0 0 1000 ${1000 * sy}`} preserveAspectRatio="none">
            <defs><marker id="det-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
              <path d="M0 0L10 5L0 10z" fill="#e8e8e8" /></marker></defs>
            {dets.map(o => <rect key={o.i} x={o.bbox[0]} y={o.bbox[1] * sy} width={o.bbox[2] - o.bbox[0]} height={(o.bbox[3] - o.bbox[1]) * sy}
              stroke={o.c} className={o.kind}><title>{`${o.name} (${Math.round(o.score * 100)}%)${o.color ? `, ${o.color}` : ''}`}</title></rect>)}
            {rels.map((r, k) => {
              const [x1, y1] = centre(byIndex[r.subject]), [x2, y2] = centre(byIndex[r.object])
              return <line key={k} x1={x1} y1={y1} x2={x2} y2={y2} className="rel" markerEnd="url(#det-arrow)" />
            })}
          </svg>}
          {objs && dets.map(o => <span key={o.i} className="det-label" style={{ left: `${o.bbox[0] / 10}%`, top: `${o.bbox[1] / 10}%`, borderColor: o.c }}>
            {o.name}<b style={{ color: o.c }}>{Math.round(o.score * 100)}%</b></span>)}
          {objs && rels.map((r, k) => {
            const [x1, y1] = centre(byIndex[r.subject]), [x2, y2] = centre(byIndex[r.object])
            return <span key={k} className="rel-label" style={{ left: `${(x1 + x2) / 20}%`, top: `${(y1 + y2) / (20 * sy)}%` }}>{r.predicate}</span>
          })}
        </div></div>
        <div className="row">
          <span className="toggles">
            {dets.length > 0 && <label><input type="checkbox" checked={objs} onChange={e => setObjs(e.target.checked)} />Show detected objects · {plural(dets.length, 'object')}{rels.length > 0 ? ` · ${plural(rels.length, 'relation')}` : ''}</label>}
            {words.length > 0 && <label><input type="checkbox" checked={boxes} onChange={e => setBoxes(e.target.checked)} />Outline printed text · {plural(words.length, 'word')}</label>}
          </span>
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
          {d.date_candidates.length > 1 && <div><span>All dates found</span><b>{d.date_candidates.map(c => `${c.date} (${c.source})`).join(', ')}</b></div>}
          {data.document && <>
            <div><span>Document</span><b>{data.document.document} <small>text read by {data.document.text_from === 'tesseract' ? 'Tesseract' : data.document.text_from === 'mirage + paddleocr' ? 'Mirage + PaddleOCR' : 'Mirage'}</small></b></div>
            {data.document.people.length > 0 && <div><span>People named</span><b>{data.document.people.map(p =>
              `${p.name}${p.role ? ` (${p.role})` : ''}${p.address ? `, ${p.address}` : ''}`).join(' · ')}</b></div>}
            {data.document.fields.filter(f => f.label !== 'Name').map(f => <div key={f.label}><span>{f.label}</span><b>{String(f.value)}</b></div>)}
            {data.document.dates.length > 0 && <div><span>Dates in it</span><b>{data.document.dates.join(', ')}</b></div>}
            {data.document.amounts.length > 0 && <div><span>Amounts</span><b>{data.document.amounts.join(', ')}</b></div>}
          </>}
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
          {caption && <div><span>Mirage saw</span><b>{caption}</b></div>}
          {scene && Object.keys(scene).length > 0 && <div><span>Scene</span><b>{listOf(scene)}</b></div>}
          <div><span>Detected</span><b>{dets.length ? dets.map(o => `${o.name}${o.color ? ` (${o.color})` : ''} ${Math.round(o.score * 100)}%`).join(', ') : data.vlm_labels ? 'Nothing detected' : dt ? 'Not looked for: read as a document' : 'Not labelled yet'}</b></div>
          {dets.some(o => o.attributes && Object.keys(o.attributes).length) && <div><span>Details</span><b>{dets.filter(o => o.attributes && Object.keys(o.attributes).length)
            .map(o => <span key={o.i} className="det-attr"><i style={{ background: o.c }} />{o.name}{o.position ? ` (${o.position})` : ''}: {listOf(o.attributes)}</span>)}</b></div>}
          <div><span>Text in image</span><b>{words.length ? words.map(w => `“${w.text}” ${Math.round(w.conf)}%`).join(', ') : 'None found'} <small>{docRead || tesseract || vl ? `read by ${readBy}` : d.ocr.skipped || ''}</small></b></div>
          {regions?.length > 0 && <div><span>Regions</span><b>{listOf(regions)}</b></div>}
          {vl?.events?.length > 0 && <div><span>Events</span><b>{listOf(vl.events)}</b></div>}
          {vl?.notes?.length > 0 && <div><span>Mirage's notes</span><b>{vl.notes.join(' · ')}</b></div>}
          {rels.length > 0 && <div><span>Relations</span><b>{rels.map(r => `${byIndex[r.subject].name} ${r.predicate} ${byIndex[r.object].name}`).join(' · ')}</b></div>}
          <div><span>Seen by AI</span><b>{data.vlm_labels ? [[data.vlm_labels.object || 'no object named', data.vlm_labels.object_conf], [data.vlm_labels.color, data.vlm_labels.color_conf]].filter(([v]) => v).map(([v, c]) => c != null && c < 1 ? `${v} (${Math.round(c * 100)}%)` : v).join(' · ') : dt ? 'Not looked for: read as a document' : 'Not labelled yet'}</b></div>
          {data.learned_tags.some(t => !t.source.startsWith('vlm') && t.source !== 'doc') && <div><span>Learned tags</span><b>{data.learned_tags.filter(t => !t.source.startsWith('vlm') && t.source !== 'doc').map(t => `${t.term} (${Math.round(t.conf * 100)}%)`).join(', ')}</b></div>}
          <div><span>Group</span><b>{data.cluster ? displayName(groupName(JSON.parse(data.cluster.terms))) : '—'}</b></div>
          <div><span>Vision model</span><b>{data.vlm_labels?.model || '—'} <small>names objects, colours, boxes, relations</small></b></div>
          <div><span>Near-duplicate hash</span><b className="mono">{d.phash}</b></div>
        </div>}

        {tab === 'facts' && <Facts entities={data.entities} palette={palette} onOpenEntity={onEntity} act={act} assetId={id} />}

        {tab === 'text' && <div className="rs-ocr">
          {words.length === 0 ? <p className="muted">No text was found in this image.</p> : <>
            <p className="muted">Read by {readBy}.</p>
            <p style={docRead ? { whiteSpace: 'pre-line' } : undefined}>{wordsText.split(/(\s+)/).map((t, i) => needles.some(n => n.length >= 2 && norm(t).includes(n)) ? <mark key={i}>{t}</mark> : t)}</p></>}
        </div>}

        {tab === 'meta' && <pre className="rs-json">{JSON.stringify({ file: raw.file, image: raw.image, exif: raw.exif, iptc: raw.iptc, info: raw.info }, null, 2)}</pre>}

        {tab === 'similar' && (!similar ? <p className="muted">Comparing Mirage's labels…</p>
          : !similar.labelled ? <p className="muted">Mirage hasn't labelled this image yet, so there is nothing to compare. Run Analyse folder to label it.</p>
          : similar.results.length === 0 ? <p className="muted">No other labelled image shares this object, colour or detected things ({similar.compared_with} labelled images compared).</p>
          : <>
            <p className="muted">Matched on what Mirage saw: object, colour, detected things and relations. {similar.compared_with} labelled images compared.</p>
            <div className="rs-similar">
              {similar.results.map(s => <button key={s.id} onClick={() => onOpen(s.id)} title={`Shared: ${s.shared.join(', ')}`}>
                <img loading="lazy" src={`${R}/collections/${coll}/assets/${s.id}/thumb`} alt="" />
                <span className="why">{s.shared.join(' · ')}</span>
              </button>)}
            </div>
          </>)}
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
