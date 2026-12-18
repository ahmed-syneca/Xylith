// Curation: people check, correct and enrich what the system extracted. Every change is recorded in
// the collection's history with the person's name and can be undone; nothing overwrites the originals.
import { useEffect, useMemo, useState } from 'react'
import { ArrowLeft, Check, Download, Eye, EyeOff, FileUp, Maximize2, Pencil, Plus, SlidersHorizontal, Tag, Trash2, Undo2, X } from 'lucide-react'
import { Card } from './Card.jsx'
import {
  ICON, R, UNDOABLE, defaultTypeLabel, describeChange, displayName, evidenceText, get, getActor, plural, post, setActor, typeLabel,
  when,
} from './common.js'

// ----------------------------------------------------------------- the person's name
export function ActorField() {
  const [name, setName] = useState(getActor())
  return <label className="rs-actor">
    <span>Your name</span>
    <input value={name} onChange={e => { setName(e.target.value); setActor(e.target.value.trim()) }}
      placeholder="Shown in the history" maxLength={80} />
  </label>
}

// ----------------------------------------------------------------- bulk selection bar
export function SelectionBar({ count, onAll, onClear, onDone, onAdd, onRemove }) {
  return <div className="rs-selbar" role="region" aria-label="Selected images">
    <span className="rec">{plural(count, 'image')} selected</span>
    <button className="link" onClick={onAll}>Select all shown</button>
    {count > 0 && <button className="link" onClick={onClear}>Clear</button>}
    <span className="grow" />
    <button className="quiet" disabled={!count} onClick={onRemove}><Trash2 {...ICON} />Remove a fact</button>
    <button className="primary" disabled={!count} onClick={onAdd}><Plus {...ICON} />Add a fact</button>
    <button className="link" onClick={onDone}>Done</button>
  </div>
}

function Dialog({ title, children, onClose }) {
  useEffect(() => {
    const onKey = e => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])
  return <div className="rs-modal" onMouseDown={e => e.target === e.currentTarget && onClose()}>
    <div className="rs-dialog" role="dialog" aria-label={title}>
      <div className="rs-dialog-head"><h2>{title}</h2><button className="rs-close" onClick={onClose} aria-label="Close"><X {...ICON} /></button></div>
      {children}
    </div>
  </div>
}

// Add a fact to images: any kind, existing ("Shows", "Campaign") or new.
export function AddFactDialog({ coll, count, onSubmit, onClose }) {
  const [types, setTypes] = useState([])
  const [kind, setKind] = useState('')
  const [value, setValue] = useState('')
  const [values, setValues] = useState({ type: '', list: [] })
  const [busy, setBusy] = useState(false)
  useEffect(() => { get(`/collections/${coll}/types`).then(setTypes).catch(() => {}) }, [coll])
  const known = useMemo(() => types.filter(t => !['pattern', 'year'].includes(t.type)), [types])
  const slug = kind.trim().toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '')
  const match = known.find(t => t.type === slug || typeLabel(t.type).toLowerCase() === kind.trim().toLowerCase())
  const typ = match ? match.type : slug
  useEffect(() => {
    if (!match) return
    let live = true
    get(`/collections/${coll}/entities?type=${match.type}&limit=500`).then(list => { if (live) setValues({ type: match.type, list }) }).catch(() => {})
    return () => { live = false }
  }, [coll, match])
  const suggestions = values.type === typ ? values.list : []
  return <Dialog title={`Add a fact to ${plural(count, 'image')}`} onClose={onClose}>
    <form className="rs-form" onSubmit={async e => { e.preventDefault(); setBusy(true); await onSubmit(typ, value.trim()); setBusy(false) }}>
      <label><span>Kind</span>
        <input list="rs-kinds" value={kind} onChange={e => setKind(e.target.value)} placeholder="Campaign, Product, Shows…" autoFocus required />
        <datalist id="rs-kinds">{known.map(t => <option key={t.type} value={typeLabel(t.type)} />)}</datalist>
        <em>{kind.trim() ? (match ? `Existing kind with ${plural(match.entities, 'value')}` : 'A new kind: it becomes a filter in the sidebar') : 'Pick an existing kind or type a new one'}</em>
      </label>
      <label><span>Value</span>
        <input list="rs-values" value={value} onChange={e => setValue(e.target.value)} placeholder="Diwali 2025" required />
        <datalist id="rs-values">{suggestions.map(v => <option key={v.id} value={v.label} />)}</datalist>
      </label>
      <div className="rs-form-actions">
        <button type="button" className="quiet" onClick={onClose}>Cancel</button>
        <button className="primary" disabled={busy || !kind.trim() || !value.trim()}>{busy ? 'Adding…' : 'Add'}</button>
      </div>
    </form>
  </Dialog>
}

// Remove a fact from images: lists what the selected images carry.
export function RemoveFactDialog({ coll, ids, onRemove, onClose }) {
  const [facts, setFacts] = useState(null)
  const [error, setError] = useState('')
  useEffect(() => { post(`/collections/${coll}/facts/common`, { asset_ids: ids }).then(setFacts).catch(e => setError(e.message)) }, [coll, ids])
  return <Dialog title={`Remove a fact from ${plural(ids.length, 'image')}`} onClose={onClose}>
    <p className="rs-note">The fact stays in the record as removed by you, stops counting in filters, and learning will not put it back. You can undo it from the history</p>
    {error && <div className="error">{error}</div>}
    {!facts ? <p className="rs-note">Loading…</p> : facts.length === 0 ? <p className="rs-note">These images carry no facts</p> :
      <ul className="rs-factlist">{facts.map(f => <li key={f.id}>
        <span className="k">{typeLabel(f.type)}</span><span className="lab">{f.label}</span>
        <span className="n">{f.count === ids.length ? 'all' : `${f.count} of ${ids.length}`}</span>
        <button className="quiet" onClick={() => onRemove(f)}>Remove</button>
      </li>)}</ul>}
  </Dialog>
}

// ----------------------------------------------------------------- notice with undo
export function Notice({ notice, onUndo, onClose }) {
  if (!notice) return null
  return <div className="rs-notice" role="status">
    <span>{notice.text}</span>
    {notice.audit && <button className="link" onClick={() => onUndo(notice.audit)}><Undo2 {...ICON} />Undo</button>}
    <button className="rs-close" onClick={onClose} aria-label="Dismiss"><X {...ICON} /></button>
  </div>
}

// ----------------------------------------------------------------- the curate view
export function CurateView({ coll, version, act, onBack, onOpenAsset, onOpenEntity, onUndo }) {
  const [tab, setTab] = useState('review')
  const [groups, setGroups] = useState(null)
  useEffect(() => { get(`/collections/${coll}/review`).then(setGroups).catch(() => setGroups([])) }, [coll, version])
  return <section className="rs-curate">
    <button className="link" onClick={onBack}><ArrowLeft {...ICON} />Back</button>
    <div className="rs-curate-head">
      <div>
        <h2>Curate {displayName(coll).toLowerCase()}</h2>
        <p className="rs-note">Check what the system inferred, import catalogue data and see every change. Nothing here alters the original files or what was extracted from them</p>
      </div>
      <ActorField />
    </div>
    <nav className="tabs">
      {[['review', `To review${groups ? ` (${groups.reduce((s, g) => s + g.pending, 0).toLocaleString()})` : ''}`], ['kinds', 'Kinds'], ['catalogues', 'Catalogues'], ['history', 'History']].map(([k, l]) =>
        <button key={k} className={tab === k ? 'active' : ''} onClick={() => setTab(k)}>{l}</button>)}
    </nav>
    {tab === 'review' && <Review coll={coll} groups={groups} version={version} act={act} onOpenAsset={onOpenAsset} onOpenEntity={onOpenEntity} />}
    {tab === 'kinds' && <Kinds coll={coll} version={version} act={act} onOpenEntity={onOpenEntity} />}
    {tab === 'catalogues' && <Catalogues coll={coll} version={version} act={act} />}
    {tab === 'history' && <History coll={coll} version={version} onUndo={onUndo} />}
  </section>
}

function Review({ coll, groups, version, act, onOpenAsset, onOpenEntity }) {
  const [pick, setPick] = useState(null)
  const [mode, setMode] = useState('fact')   // 'fact': one value at a time · 'image': one image at a time
  const [focus, setFocus] = useState(false)  // one by one, big, with keys
  const [pos, setPos] = useState(0)          // kept here, so it survives the refetch after each answer
  const current = groups?.find(g => g.id === pick) || groups?.[0]
  if (!groups) return <p className="rs-note">Loading…</p>
  if (!groups.length) return <p className="rs-empty">Nothing to review. Facts the system infers from look-alike images, and suggestions from facts people add, appear here</p>
  const choose = id => { setPick(id); setPos(0) }
  const top = () => requestAnimationFrame(() => document.querySelector('.rs-review-modes')?.scrollIntoView({ block: 'start', behavior: 'smooth' }))
  return <>
    <div className="rs-review-modes" role="group" aria-label="Review">
      <button className={mode === 'fact' ? 'on' : ''} aria-pressed={mode === 'fact'} onClick={() => { setMode('fact'); setPos(0) }}>By fact</button>
      <button className={mode === 'image' ? 'on' : ''} aria-pressed={mode === 'image'} onClick={() => { setMode('image'); setPos(0); top() }}>By image</button>
    </div>
    {mode === 'image' ? <ReviewImages coll={coll} version={version} act={act} pos={pos} setPos={setPos} onOpenAsset={onOpenAsset} onOpenEntity={onOpenEntity} />
      : <div className="rs-review">
        <ul className="rs-review-list">{groups.map(g => <li key={g.id}>
          <button className={g.id === current?.id ? 'on' : ''} onClick={() => choose(g.id)}>
            <span className="k">{typeLabel(g.type)}</span><span className="lab">{g.label}</span><span className="n">{g.pending}</span>
          </button>
        </li>)}</ul>
        {current && <ReviewEntity key={`${current.id}:${version}`} coll={coll} eid={current.id} act={act} focus={focus} setFocus={f => { setFocus(f); if (f) top() }}
          pos={pos} setPos={setPos} onOpenAsset={onOpenAsset} onOpenEntity={onOpenEntity} />}
      </div>}
  </>
}

// Y / N answer, arrow keys move, Escape leaves; never while typing in a field.
function useKeys(on, handlers) {
  useEffect(() => {
    if (!on) return
    const onKey = e => {
      if (e.target.closest?.('input, textarea, select') || e.metaKey || e.ctrlKey || e.altKey) return
      const f = handlers[e.key.length === 1 ? e.key.toLowerCase() : e.key]
      if (f) { e.preventDefault(); f() }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [on, handlers])
}

function ReviewEntity({ coll, eid, act, focus, setFocus, pos, setPos, onOpenAsset, onOpenEntity }) {
  const [data, setData] = useState(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  useEffect(() => { get(`/collections/${coll}/review/${eid}`).then(setData).catch(e => setError(e.message)) }, [coll, eid])
  const items = data?.items || []
  const at = Math.min(pos, Math.max(0, items.length - 1))
  const item = items[at]
  const e = data?.entity
  const fact = e ? `${typeLabel(e.type)} “${e.label}”` : ''
  const confirm = list => act('/facts/confirm', { asset_ids: list, entity_id: e.id }, o => `Confirmed ${fact} on ${plural(o.confirmed, 'image')}`)
  const reject = list => act('/facts/reject', { asset_ids: list, entity_id: e.id }, o => `Removed ${fact} from ${plural(o.rejected, 'image')}`)
  const answer = async yes => { if (!item || busy) return; setBusy(true); await (yes ? confirm : reject)([item.id]); setBusy(false) }
  const keys = useMemo(() => ({
    y: () => answer(true), n: () => answer(false),
    ArrowRight: () => setPos(Math.min(at + 1, items.length - 1)), ArrowLeft: () => setPos(Math.max(at - 1, 0)),
    Escape: () => setFocus(false),
  }), [at, items.length, item, busy]) // eslint-disable-line react-hooks/exhaustive-deps
  useKeys(focus && !!item, keys)
  if (error) return <div className="error">{error}</div>
  if (!data) return <p className="rs-note">Loading…</p>
  const ids = items.map(i => i.id)
  const head = <div className="rs-grid-head">
    <div>
      <h3><span className="k">{typeLabel(e.type)}</span> <button className="link big" onClick={() => onOpenEntity(e.id)}>{e.label}</button></h3>
      <span className="rec">{plural(data.total, 'image')} to check · least certain first</span>
    </div>
    <div className="rs-review-bulk">
      <button className="quiet" title="For junk: kept, but left out of filters, counts, review and learning"
        onClick={() => act(`/entities/${e.id}/hide`, {}, () => `Hid “${e.label}”`)}><EyeOff {...ICON} />Hide</button>
      {focus ? <button className="quiet" onClick={() => setFocus(false)}>Show as grid</button>
        : <button className="quiet" onClick={() => { setFocus(true); setPos(0) }}><Maximize2 {...ICON} />One by one</button>}
      {!focus && <>
        <button className="quiet" onClick={() => reject(ids)}><X {...ICON} />Not {e.label}, all shown</button>
        <button className="primary" onClick={() => confirm(ids)}><Check {...ICON} />Confirm all shown</button>
      </>}
    </div>
  </div>
  const examples = data.examples.length > 0 && <div className="rs-examples-strip">
    <span className="rs-note">Already counted as {e.label}</span>
    {data.examples.map(id => <button key={id} onClick={() => onOpenAsset(id)}><img src={`${R}/collections/${coll}/assets/${id}/thumb`} alt="" loading="lazy" /></button>)}
  </div>
  if (focus && item) return <div className="rs-review-main">
    {head}{examples}
    <div className="rs-focus">
      <button className="rs-focus-img" onClick={() => onOpenAsset(item.id)} aria-label={`Open ${item.filename}`}>
        <img src={`${R}/collections/${coll}/assets/${item.id}/thumb?size=960`} alt={item.filename} />
      </button>
      {items[at + 1] && <img className="rs-preload" src={`${R}/collections/${coll}/assets/${items[at + 1].id}/thumb?size=960`} alt="" />}
      <div className="rs-focus-side">
        <span className="rec">{at + 1} of {data.total.toLocaleString()}</span>
        <h3>Is this {e.label}?</h3>
        <p className="rs-note">{item.filename}<br />{evidenceText(item.evidence)}</p>
        <div className="rs-focus-answer">
          <button className="quiet" disabled={busy} onClick={() => answer(false)}><X {...ICON} />No<kbd>N</kbd></button>
          <button className="primary" disabled={busy} onClick={() => answer(true)}><Check {...ICON} />Yes<kbd>Y</kbd></button>
        </div>
        <div className="rs-focus-nav">
          <button className="link" disabled={at === 0} onClick={() => setPos(at - 1)}><kbd>←</kbd>Previous</button>
          <button className="link" disabled={at >= items.length - 1} onClick={() => setPos(at + 1)}>Skip<kbd>→</kbd></button>
        </div>
      </div>
    </div>
  </div>
  return <div className="rs-review-main">
    {head}{examples}
    <div className="rs-grid">
      {items.map(i => <Card key={i.id} r={i} coll={coll} onOpen={() => onOpenAsset(i.id)} note={evidenceText(i.evidence)}
        actions={<>
          <button className="quiet" onClick={() => reject([i.id])} aria-label={`Not ${e.label}`}><X {...ICON} />No</button>
          <button className="quiet" onClick={() => confirm([i.id])} aria-label={`Confirm ${e.label}`}><Check {...ICON} />Yes</button>
        </>} />)}
    </div>
    {data.total > items.length && <p className="rs-note">{plural(data.total - items.length, 'more image')} after these</p>}
  </div>
}

// One image at a time, with every fact on it that nobody has checked yet.
function ReviewImages({ coll, version, act, pos, setPos, onOpenAsset, onOpenEntity }) {
  const [data, setData] = useState(null)
  const [error, setError] = useState('')
  useEffect(() => {
    let live = true
    get(`/collections/${coll}/review-images?limit=200`).then(d => { if (live) setData(d) }).catch(e => setError(e.message))
    return () => { live = false }
  }, [coll, version])
  const items = data?.items || []
  const at = Math.min(pos, Math.max(0, items.length - 1))
  const item = items[at]
  const keys = useMemo(() => ({
    ArrowRight: () => setPos(Math.min(at + 1, items.length - 1)), ArrowLeft: () => setPos(Math.max(at - 1, 0)),
  }), [at, items.length, setPos])
  useKeys(!!item, keys)
  if (error) return <div className="error">{error}</div>
  if (!data) return <p className="rs-note">Loading…</p>
  if (!item) return <p className="rs-empty">Every image has been checked</p>
  const answer = (f, yes) => act(yes ? '/facts/confirm' : '/facts/reject', { asset_ids: [item.id], entity_id: f.id },
    () => `${yes ? 'Confirmed' : 'Removed'} ${typeLabel(f.type)} “${f.label}” ${yes ? 'on' : 'from'} ${item.filename}`)
  return <div className="rs-focus">
    <button className="rs-focus-img" onClick={() => onOpenAsset(item.id)} aria-label={`Open ${item.filename}`}>
      <img src={`${R}/collections/${coll}/assets/${item.id}/thumb?size=960`} alt={item.filename} />
    </button>
    {items[at + 1] && <img className="rs-preload" src={`${R}/collections/${coll}/assets/${items[at + 1].id}/thumb?size=960`} alt="" />}
    <div className="rs-focus-side">
      <span className="rec">Image {at + 1} of {data.total.toLocaleString()} with unchecked facts</span>
      <h3>{item.filename}</h3>
      <ul className="rs-factlist">{item.facts.map(f => <li key={f.id}>
        <span className="k">{typeLabel(f.type)}</span>
        <button className="link lab" onClick={() => onOpenEntity(f.id)}>{f.label}</button>
        <span className="n">{evidenceText([f])}</span>
        <button className="quiet" onClick={() => answer(f, false)} aria-label={`Not ${f.label}`}><X {...ICON} />No</button>
        <button className="quiet" onClick={() => answer(f, true)} aria-label={`Confirm ${f.label}`}><Check {...ICON} />Yes</button>
      </li>)}</ul>
      <div className="rs-focus-nav">
        <button className="link" disabled={at === 0} onClick={() => setPos(at - 1)}><kbd>←</kbd>Previous image</button>
        <button className="link" disabled={at >= items.length - 1} onClick={() => setPos(at + 1)}>Next image<kbd>→</kbd></button>
      </div>
    </div>
  </div>
}

// ----------------------------------------------------------------- kinds and hidden values
function Kinds({ coll, version, act, onOpenEntity }) {
  const [kinds, setKinds] = useState(null)
  const [hidden, setHidden] = useState([])
  const [editing, setEditing] = useState(null)
  const [name, setName] = useState('')
  useEffect(() => {
    get(`/collections/${coll}/types`).then(setKinds).catch(() => setKinds([]))
    get(`/collections/${coll}/hidden`).then(setHidden).catch(() => setHidden([]))
  }, [coll, version])
  if (!kinds) return <p className="rs-note">Loading…</p>
  const save = k => act(`/types/${k.type}`, { label: name.trim() }, () => name.trim() ? `Renamed the kind to “${name.trim()}”` : 'Name reset')
    .then(o => o && setEditing(null))
  return <div className="rs-kinds">
    <p className="rs-note">Name each kind the way your team says it, or hide a kind that is no use as a filter. Only what is shown changes; every fact is kept</p>
    <ul className="rs-catlist">{kinds.map(k => <li key={k.type} className={k.hidden ? 'off' : ''}>
      {editing === k.type ? <form className="rs-inline" onSubmit={e => { e.preventDefault(); save(k) }}>
        <label><span>Name for “{defaultTypeLabel(k.type)}”</span><input value={name} onChange={e => setName(e.target.value)} placeholder={defaultTypeLabel(k.type)} autoFocus /></label>
        <button type="button" className="quiet" onClick={() => setEditing(null)}>Cancel</button>
        <button className="primary">Save</button>
      </form> : <div>
        <strong>{typeLabel(k.type)}</strong>
        <span className="rec">{plural(k.entities, 'value')} · {plural(k.images, 'image')}{k.label ? ` · shown instead of “${defaultTypeLabel(k.type)}”` : ''}{k.hidden ? ' · hidden' : ''}</span>
      </div>}
      {editing !== k.type && <div className="rs-row-actions">
        <button className="quiet" onClick={() => { setEditing(k.type); setName(k.label || '') }}><Pencil {...ICON} />Rename</button>
        {k.hidden ? <button className="quiet" onClick={() => act(`/types/${k.type}`, { hidden: false }, () => `Showing every ${typeLabel(k.type).toLowerCase()} again`)}><Eye {...ICON} />Show</button>
          : <button className="quiet" onClick={() => act(`/types/${k.type}`, { hidden: true }, () => `Hid the kind “${typeLabel(k.type)}”`)}><EyeOff {...ICON} />Hide</button>}
      </div>}
    </li>)}</ul>
    <h3>Hidden values</h3>
    {hidden.length === 0 ? <p className="rs-note">Nothing hidden. Use Hide on a value’s page, or in the review, for junk such as stray words or scanner names</p>
      : <ul className="rs-catlist">{hidden.map(h => <li key={h.id}>
        <div>
          <button className="link" onClick={() => onOpenEntity(h.id)}><span className="k">{typeLabel(h.type)}</span> {h.label}</button>
          <span className="rec">{plural(h.images, 'image')} · hidden by {h.actor} {when(h.at)}</span>
        </div>
        <button className="quiet" onClick={() => act(`/entities/${h.id}/unhide`, {}, () => `Showing “${h.label}” again`)}><Eye {...ICON} />Show again</button>
      </li>)}</ul>}
  </div>
}

function Catalogues({ coll, version, act }) {
  const [list, setList] = useState(null)
  const [file, setFile] = useState(null)      // {name, text}
  const [preview, setPreview] = useState(null)
  const [key, setKey] = useState('')
  const [facetCols, setFacetCols] = useState([])
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  useEffect(() => { get(`/collections/${coll}/catalogues`).then(setList).catch(e => setError(e.message)) }, [coll, version])

  async function choose(f) {
    if (!f) return
    setError(''); setPreview(null)
    try {
      const text = await f.text()
      const p = await post(`/collections/${coll}/catalogues/preview`, { filename: f.name, text })
      setFile({ name: f.name, text }); setPreview(p); setKey(p.key || '')
      setFacetCols(p.columns.filter(c => c.facet).map(c => c.name))
    } catch (e) { setError(e.message) }
  }
  async function doImport() {
    setBusy(true)
    const out = await act('/catalogues', { filename: file.name, text: file.text, key, facet_columns: facetCols },
      o => `Imported ${o.catalogue.filename}: ${o.catalogue.matched_rows.toLocaleString()} of ${plural(o.catalogue.rows, 'row')} matched, ${plural(o.catalogue.linked_images, 'image')} linked`)
    setBusy(false)
    if (out) { setPreview(null); setFile(null) }
  }
  const keyCol = preview?.columns.find(c => c.name === key)
  return <div className="rs-catalogues">
    <p className="rs-note">A catalogue is a spreadsheet export (CSV) from a product, part or drawing register. Each row whose number appears on an image, in its file name or printed on it, links that image to the row: every column becomes searchable, chosen columns become filters, and the whole row shows on the number's page. Rows that match no image are kept too</p>
    {error && <div className="error" role="alert">{error}<button onClick={() => setError('')}>Dismiss</button></div>}
    {!preview && <label className="rs-upload">
      <FileUp {...ICON} /><span>Choose a CSV file</span>
      <input type="file" accept=".csv,.tsv,.txt,text/csv" onChange={e => choose(e.target.files[0])} />
    </label>}
    {preview && <div className="rs-preview">
      <div className="rs-grid-head">
        <h3>{preview.filename}</h3>
        <span className="rec">{plural(preview.rows, 'row')} · {plural(preview.columns.length, 'column')}</span>
      </div>
      <div className="rs-table-wrap"><table className="rs-table">
        <thead><tr>{preview.columns.map(c => <th key={c.name} className={c.name === key ? 'key' : ''}>{c.name}</th>)}</tr></thead>
        <tbody>{preview.sample.map((r, i) => <tr key={i}>{preview.columns.map(c => <td key={c.name}>{r[c.name]}</td>)}</tr>)}</tbody>
      </table></div>
      <label className="rs-field"><span>Number column</span>
        <select value={key} onChange={e => setKey(e.target.value)}>
          <option value="">Choose…</option>
          {preview.columns.map(c => <option key={c.name} value={c.name}>{c.name} · {c.matches.toLocaleString()} match images</option>)}
        </select>
        <em>{keyCol ? `${keyCol.matches.toLocaleString()} of ${keyCol.distinct.toLocaleString()} values appear on images in this collection` : 'The column whose values (SKU, part or drawing number) appear on the images'}</em>
      </label>
      <fieldset className="rs-field"><span>Columns to use as filters</span>
        <div className="rs-checks">{preview.columns.filter(c => c.name !== key).map(c => <label key={c.name}>
          <input type="checkbox" checked={facetCols.includes(c.name)}
            onChange={e => setFacetCols(v => e.target.checked ? [...v, c.name] : v.filter(x => x !== c.name))} />
          {c.name}<em>{plural(c.distinct, 'value')}</em>
        </label>)}</div>
        <em>Every column is kept, searchable and shown on the number’s page; ticked ones also become filters. You can change this later</em>
      </fieldset>
      <div className="rs-form-actions">
        <button className="quiet" onClick={() => { setPreview(null); setFile(null) }}>Cancel</button>
        <button className="primary" disabled={busy || !key} onClick={doImport}>{busy ? 'Importing…' : `Import ${plural(preview.rows, 'row')}`}</button>
      </div>
    </div>}
    {list && list.length > 0 && <>
      <h3>Imported</h3>
      <ul className="rs-catlist">{list.map(c => <CatalogueRow key={c.id} coll={coll} c={c} act={act} />)}</ul>
    </>}
  </div>
}

function CatalogueRow({ coll, c, act }) {
  const [unmatched, setUnmatched] = useState(null)
  const [cols, setCols] = useState(null)  // editing the filter columns
  return <li>
    <div>
      <strong>{c.filename}</strong>
      <span className="rec">{c.matched_rows.toLocaleString()} of {plural(c.rows, 'row')} matched · {plural(c.linked_images, 'image')} linked · by {c.actor} {when(c.imported_at)}</span>
      <span className="rs-note">Number column {c.key_column}{c.facet_columns.length ? ` · filters: ${c.facet_columns.join(', ')}` : ''}</span>
      {c.rows > c.matched_rows && <details onToggle={e => e.target.open && !unmatched && get(`/collections/${coll}/catalogues/${c.id}/unmatched`).then(setUnmatched)}>
        <summary>{plural(c.rows - c.matched_rows, 'row')} with no matching image</summary>
        {unmatched && <ul className="rs-unmatched">{unmatched.map((u, i) => <li key={i}><code>{u.key}</code> {Object.values(u.row).filter(Boolean).slice(1, 4).join(' · ')}</li>)}</ul>}
      </details>}
      {cols && <fieldset className="rs-field">
        <span>Columns to use as filters</span>
        <div className="rs-checks">{c.columns.filter(x => x !== c.key_column).map(x => <label key={x}>
          <input type="checkbox" checked={cols.includes(x)} onChange={e => setCols(v => e.target.checked ? [...v, x] : v.filter(y => y !== x))} />{x}
        </label>)}</div>
        <div className="rs-form-actions">
          <button className="quiet" onClick={() => setCols(null)}>Cancel</button>
          <button className="primary" onClick={() => act(`/catalogues/${c.id}/columns`, { facet_columns: cols }, () => `Filters from ${c.filename} changed`).then(o => o && setCols(null))}>Save</button>
        </div>
      </fieldset>}
    </div>
    <div className="rs-row-actions">
      {!cols && <button className="quiet" onClick={() => setCols(c.facet_columns)}><SlidersHorizontal {...ICON} />Filters</button>}
      <button className="quiet" onClick={() => act(`/catalogues/${c.id}/remove`, {}, () => `Removed catalogue ${c.filename}`)}><Trash2 {...ICON} />Remove</button>
    </div>
  </li>
}

function History({ coll, version, onUndo }) {
  const [items, setItems] = useState(null)
  useEffect(() => { get(`/collections/${coll}/history?limit=300`).then(setItems).catch(() => setItems([])) }, [coll, version])
  if (!items) return <p className="rs-note">Loading…</p>
  const exports = <div className="rs-export">
    <a className="quiet" href={`${R}/collections/${coll}/export.csv`} download><Download {...ICON} />All facts (CSV)</a>
    <a className="quiet" href={`${R}/collections/${coll}/export.csv?people=true`} download><Download {...ICON} />People’s changes (CSV)</a>
  </div>
  if (!items.length) return <>{exports}<p className="rs-empty">No changes yet. Every fact people add, confirm or remove, every rename, merge and catalogue import is listed here and can be undone</p></>
  return <>{exports}<ol className="rs-history">{items.map(h => <li key={h.id} className={h.undone_by ? 'undone' : ''}>
    <span className="rec">{when(h.at)}</span>
    <span className="who">{h.actor}</span>
    <span className="what"><Tag {...ICON} />{describeChange(h)}</span>
    {h.undone_by ? <span className="rs-note">Undone</span>
      : UNDOABLE.has(h.action) ? <button className="link" onClick={() => onUndo(h.id)}><Undo2 {...ICON} />Undo</button> : <span />}
  </li>)}</ol></>
}

