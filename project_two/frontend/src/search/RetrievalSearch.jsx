import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import './search.css'

const API = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000'
const R = `${API}/api/retrieval`

async function get(path, options) {
  const res = await fetch(`${R}${path}`, options)
  if (!res.ok) {
    const body = await res.json().catch(() => ({}))
    throw new Error(typeof body.detail === 'string' ? body.detail : res.statusText)
  }
  return res.json()
}

const CHANNEL = {
  keyword: { label: 'all words', tip: 'Every query word appears in the file name, folder, metadata or text inside the image' },
  keyword_any: { label: 'some words', tip: 'Some of the query words appear' },
  ident: { label: 'number', tip: 'An identifier (part / drawing / product number) matched' },
  ident_weak: { label: 'year as number', tip: 'A year typed in the query also matched as a number' },
  vector: { label: 'looks like', tip: 'The image model judged the picture similar to the query' },
  tags: { label: 'learned tag', tip: 'Tag learned from visually similar images in this collection' },
  colour: { label: 'colour', tip: "Measured dominant colour matches the query's colour" },
}
const KIND_LABEL = { concept: 'Concept', colour: 'Colour', date: 'Date', event: 'Event', number: 'Number', text: 'Text' }

function readHash() {
  const params = new URLSearchParams(window.location.hash.split('?')[1] || '')
  return { c: params.get('c') || '', q: params.get('q') || '', a: Number(params.get('a')) || null }
}
function writeHash(c, q, a = null) {
  const params = new URLSearchParams()
  if (c) params.set('c', c)
  if (q) params.set('q', q)
  if (a) params.set('a', a)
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
  const [overview, setOverview] = useState(null)
  const [examples, setExamples] = useState([])
  const [query, setQuery] = useState(initial.q)
  const [result, setResult] = useState(null)
  const [cluster, setCluster] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [selected, setSelectedState] = useState(initial.a)
  const setSelected = id => { setSelectedState(id); writeHash(coll, result?.query || query, id) }
  const ran = useRef(false)

  useEffect(() => {
    get('/collections').then(list => {
      setCollections(list)
      if (!coll && list.length) setColl(list[0].name)
    }).catch(e => setError(e.message))
  }, []) // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!coll) return
    setOverview(null); setExamples([]); setCluster(null)
    Promise.all([get(`/collections/${coll}/overview`), get(`/collections/${coll}/examples`)])
      .then(([o, e]) => { setOverview(o); setExamples(e) })
      .catch(e => setError(e.message))
  }, [coll])

  const run = useCallback(async (q, c = coll) => {
    const text = (q ?? query).trim()
    if (!text || !c) return
    setBusy(true); setError(''); setCluster(null)
    try {
      const t0 = performance.now()
      const out = await get(`/collections/${c}/search`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ query: text, limit: 60 }),
      })
      out.roundtrip_ms = Math.round(performance.now() - t0)
      setResult(out)
      writeHash(c, text)
    } catch (e) { setError(e.message) } finally { setBusy(false) }
  }, [coll, query])

  useEffect(() => {  // run the query from the URL once the collection is known
    if (!ran.current && coll && initial.q) { ran.current = true; run(initial.q, coll) }
  }, [coll]) // eslint-disable-line react-hooks/exhaustive-deps

  function pickExample(q) { setQuery(q); run(q) }
  function switchCollection(name) { setColl(name); setResult(null); setQuery(''); writeHash(name, '') }
  async function openCluster(c) {
    setResult(null); setQuery('')
    try { setCluster({ ...c, items: await get(`/collections/${coll}/clusters/${c.id}?limit=120`) }) } catch (e) { setError(e.message) }
  }

  const learn = overview?.learn
  const grid = result ? result.results : cluster ? cluster.items : null

  return <div className="rs">
    <header className="rs-head">
      <div>
        <p className="eyebrow">XYLITH · IMAGE SEARCH</p>
        <h1>Find any image by what it is, what it says, or when it was made</h1>
        <p className="sub">File names, dates, every metadata field, text inside images, colours and a small on-CPU image model. No LLMs, no fixed labels.</p>
      </div>
    </header>

    <section className="rs-collections">
      {collections.map(c => <button key={c.name} className={c.name === coll ? 'active' : ''} onClick={() => switchCollection(c.name)}>
        <strong>{c.name}</strong>
        <span>{c.assets.toLocaleString()} images</span>
        {c.learn && <span>{Math.round((c.learn.visually_grounded_share || 0) * 100)}% of its vocabulary is visual</span>}
      </button>)}
      {!collections.length && <p className="muted">No collections yet. Index a folder with <code>python -m retrieval DB index FOLDER</code>.</p>}
    </section>

    <form className="rs-search" onSubmit={e => { e.preventDefault(); run() }}>
      <input value={query} onChange={e => setQuery(e.target.value)} placeholder='Try "diwali 2012 red kurtas", "S-235", "black sunglasses"…' aria-label="Search" />
      <button className="primary" disabled={busy || !query.trim()}>{busy ? 'Searching…' : 'Search'}</button>
    </form>

    {examples.length > 0 && <section className="rs-examples">
      <span className="muted">Examples from this collection:</span>
      {examples.map(e => <button key={e.kind + e.query} title={e.why} onClick={() => pickExample(e.query)}>
        <em>{KIND_LABEL[e.kind] || e.kind}</em>{e.query}
      </button>)}
    </section>}

    {error && <div className="error">{error}<button onClick={() => setError('')}>Dismiss</button></div>}

    {result && <Understood result={result} palette={overview?.palette} />}

    {grid && <section className="rs-grid-wrap">
      <div className="rs-grid-head">
        <h2>{result ? `${result.results.length} results${result.total_candidates > result.results.length ? ` of ${result.total_candidates} candidates` : ''}` : `Cluster: ${cluster.terms.join(' · ') || cluster.id}`}</h2>
        {cluster && <button className="quiet" onClick={() => setCluster(null)}>Back to clusters</button>}
      </div>
      {grid.length === 0 && <p className="list-empty">Nothing matched. Try fewer words, or remove the date.</p>}
      <div className="rs-grid">
        {grid.map((r, i) => <Card key={r.id} r={r} rank={result ? i + 1 : null} coll={coll} onOpen={() => setSelected(r.id)} />)}
      </div>
    </section>}

    {!grid && overview && <section className="rs-clusters">
      <div className="rs-grid-head">
        <h2>Browse what this collection contains</h2>
        <span className="muted">{overview.clusters.length} groups learned from the images themselves · dates {overview.date_range[0]} → {overview.date_range[1]}</span>
      </div>
      <div className="rs-cluster-grid">
        {overview.clusters.map(c => <button key={c.id} className="rs-cluster" onClick={() => openCluster(c)}>
          <div className="covers">{c.covers.slice(0, 4).map(id => <img key={id} loading="lazy" src={`${R}/collections/${coll}/assets/${id}/thumb`} alt="" />)}</div>
          <strong>{c.terms.length ? c.terms.join(' · ') : `group ${c.id}`}</strong>
          <span>{c.size} images</span>
        </button>)}
      </div>
    </section>}

    {learn && <footer className="rs-foot">
      Learned: {learn.vocab} terms · {learn.visual_terms} visual · {learn.propagated_tags} propagated tags · {learn.clusters} clusters ·
      channel weights {Object.entries(overview.weights || {}).map(([k, v]) => `${CHANNEL[k]?.label || k} ${v}`).join(', ')}
    </footer>}

    {selected && <Detail coll={coll} id={selected} query={result?.parsed} palette={overview?.palette}
      onClose={() => setSelected(null)} onOpen={setSelected} />}
  </div>
}

function Understood({ result, palette }) {
  const p = result.parsed
  const when = summariseWindows(p.windows)
  return <section className="rs-understood">
    <span className="muted">Understood as</span>
    {p.notes.filter(n => n.startsWith('event')).map(n => <span key={n} className="chip date">📅 {n.replace('event ', '').replace(/ -> .*/, '')}</span>)}
    {when && <span className="chip date" title={p.windows.map(w => w.join(' → ')).join('\n')}>📅 {when}</span>}
    {[...new Set(p.colours)].map(c => <span key={c} className="chip"><i style={{ background: palette?.[c] || c }} />{c}</span>)}
    {p.raw_identifiers.map(x => <span key={x} className="chip num">#{x}</span>)}
    {p.content && <span className="chip">“{p.content}”</span>}
    {result.relaxed_date_filter && <span className="chip warn">nothing in that date range — showing best matches from any date</span>}
    <span className="timing" title={Object.entries(result.timing_ms).map(([k, v]) => `${k}: ${v} ms`).join('\n')}>
      server {Math.round(result.timing_ms.total)} ms · round-trip {result.roundtrip_ms} ms
    </span>
  </section>
}

function Card({ r, rank, coll, onOpen }) {
  return <button className="rs-card" onClick={onOpen}>
    <img loading="lazy" src={`${R}/collections/${coll}/assets/${r.id}/thumb`} alt={r.filename} />
    <div className="meta">
      <strong title={r.path}>{r.filename}</strong>
      <span>{r.date}{rank ? ` · #${rank}` : ''}{r.duplicates?.length ? ` · +${r.duplicates.length} near-duplicate${r.duplicates.length > 1 ? 's' : ''}` : ''}</span>
      {r.matched_by && <div className="badges">{Object.keys(r.matched_by).map(k => <span key={k} className={`badge ${k}`} title={CHANNEL[k]?.tip}>{CHANNEL[k]?.label || k}</span>)}</div>}
    </div>
  </button>
}

function norm(s) { return (s || '').toLowerCase().replace(/[^0-9a-z]/g, '') }

function Detail({ coll, id, query, palette, onClose, onOpen }) {
  const [data, setData] = useState(null)
  const [similar, setSimilar] = useState([])
  const [tab, setTab] = useState('overview')
  const [boxes, setBoxes] = useState(true)
  const [verify, setVerify] = useState(null)
  const [error, setError] = useState('')

  useEffect(() => {
    setData(null); setSimilar([]); setVerify(null); setError('')
    get(`/collections/${coll}/assets/${id}`).then(setData).catch(e => setError(e.message))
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
        <div className="frame">
          <img src={`${R}/collections/${coll}/assets/${id}/file`} alt={raw.file.filename} />
          {boxes && words.length > 0 && <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none">
            {words.map((w, i) => <rect key={i} x={w.box[0]} y={w.box[1]} width={w.box[2]} height={w.box[3]}
              className={hit(w) ? 'hit' : w.conf >= 60 ? 'ok' : 'low'}><title>{`${w.text} (${Math.round(w.conf)}%, ${w.pass})`}</title></rect>)}
          </svg>}
        </div>
        <div className="row">
          {words.length > 0 && <label><input type="checkbox" checked={boxes} onChange={e => setBoxes(e.target.checked)} /> show text boxes ({words.length} words)</label>}
          <a className="file-link" href={`${R}/collections/${coll}/assets/${id}/file`} target="_blank" rel="noreferrer">Open original ↗</a>
        </div>
      </div>
      <div className="rs-detail-info">
        <h2 title={raw.file.relative_path}>{raw.file.filename}</h2>
        <nav className="tabs">{[['overview', 'Overview'], ['text', `Text in image (${words.length})`], ['meta', 'All metadata'], ['similar', 'More like this']].map(([k, l]) =>
          <button key={k} className={tab === k ? 'active' : ''} onClick={() => setTab(k)}>{l}</button>)}</nav>

        {tab === 'overview' && <div className="kv">
          <div><span>Date</span><b>{d.date} <small>from {d.date_source}</small></b></div>
          <div><span>All dates found</span><b>{d.date_candidates.map(c => `${c.date} (${c.source})`).join(', ')}</b></div>
          <div><span>File</span><b>{raw.file.relative_path} · {(raw.file.bytes / 1024).toFixed(0)} KB · {raw.image.width}×{raw.image.height} {raw.image.format}</b></div>
          <div><span>SHA-256</span><b className="mono">{raw.file.sha256}</b></div>
          <div><span>Integrity</span><b>
            {verify ? (verify.ok ? '✅ original file unchanged' : `⚠️ ${verify.reason || 'checksum differs'}`)
              : <button className="quiet small" onClick={() => get(`/collections/${coll}/assets/${id}/verify`).then(setVerify).catch(e => setVerify({ ok: false, reason: e.message }))}>Verify checksum now</button>}
          </b></div>
          <div><span>Colours</span><b className="swatches">{d.colours.foreground.map(c => <span key={c.name}><i style={{ background: palette?.[c.name] || c.name }} />{c.name} {Math.round(c.share * 100)}%</span>)}
            {d.colours.background && <small> background {d.colours.background}</small>}</b></div>
          <div><span>Learned tags</span><b>{data.learned_tags.length ? data.learned_tags.map(t => `${t.term} (${Math.round(t.conf * 100)}%)`).join(', ') : '—'}</b></div>
          <div><span>Group</span><b>{data.cluster ? JSON.parse(data.cluster.terms).join(' · ') || `group ${data.cluster.id}` : '—'}</b></div>
          <div><span>Image model</span><b>{d.embedding_model}</b></div>
          <div><span>Text reading</span><b>{d.ocr.engine || d.ocr.skipped || '—'} {d.ocr.passes ? `(${d.ocr.passes.join(' + ')})` : ''}</b></div>
          <div><span>Near-duplicate hash</span><b className="mono">{d.phash}</b></div>
        </div>}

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
      <button className="rs-close" onClick={onClose} aria-label="Close">×</button>
      {children}
    </div>
  </div>
}
