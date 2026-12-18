// The knowledge layer of image search: filters with counts, entity pages and per-image facts.
// Every fact shown here carries where it came from (file name, folder, text in the image, metadata,
// measured pixels, look-alike images) and how sure the system is.
import { useEffect, useState } from 'react'
import { ArrowLeft, ArrowUpRight, Check, Eye, EyeOff, GitMerge, ListFilter, Pencil, Plus, RotateCcw, X } from 'lucide-react'
import { Card } from './Card.jsx'
import {
  ICON, SOURCE_LABEL, SOURCE_TIP, evidenceText, get, plural, typeHeading as headingOf, typeLabel,
} from './common.js'

const swatch = (type, label, palette) => type === 'colour' ? <i className="sw" style={{ background: palette?.[label] || label }} /> : null

// ----------------------------------------------------------------- sidebar
export function Facets({ coll, facets, palette, selected, onToggle, onOpenEntity, onClear, scope }) {
  return <aside className="rs-facets" aria-label="Filters">
    <div className="rs-facets-head">
      <h2>Filter</h2>
      {selected.length > 0 && <button className="link" onClick={onClear}>Clear all</button>}
    </div>
    <p className="rs-note">Counts are for {scope}</p>
    {facets.map(f => <FacetGroup key={`${coll}:${f.type}`} coll={coll} f={f} palette={palette} selected={selected}
      onToggle={onToggle} onOpenEntity={onOpenEntity} />)}
  </aside>
}

function FacetGroup({ coll, f, palette, selected, onToggle, onOpenEntity }) {
  const [all, setAll] = useState(null)  // the full list, counted over the whole collection
  const [q, setQ] = useState('')
  const [error, setError] = useState('')
  const values = all ? all.filter(v => v.label.toLowerCase().includes(q.trim().toLowerCase())) : f.values
  const more = f.total - f.values.length
  return <section className="rs-facet">
    <h3>{headingOf(f.type)}</h3>
    {all && <input className="rs-facet-find" value={q} onChange={e => setQ(e.target.value)} placeholder={`Find ${headingOf(f.type).toLowerCase()}`}
      aria-label={`Find in ${headingOf(f.type)}`} />}
    <ul>{values.slice(0, 300).map(v => {
      const on = selected.includes(v.id)
      return <li key={v.id} className={`${on ? 'on' : ''}${v.id < 0 ? ' plain' : ''}`}>
        <button className="pick" aria-pressed={on} onClick={() => onToggle(v.id)} title={v.label}>
          <i className="box" aria-hidden="true" />{swatch(f.type, v.label, palette)}<span className="lab">{v.label}</span>
          <span className="n">{v.count.toLocaleString()}</span>
        </button>
        {v.id > 0 ? <button className="open" aria-label={`Open the page for ${v.label}`} title="Open page" onClick={() => onOpenEntity(v.id)}>
          <ArrowUpRight {...ICON} />
        </button> : null}
      </li>
    })}</ul>
    {all && values.length > 300 && <p className="rs-note">Showing 300 of {values.length.toLocaleString()}. Type to narrow the list</p>}
    {all && <p className="rs-note">Counts in the whole collection</p>}
    {error && <p className="rs-note warn-text">{error}</p>}
    {!all && more > 0 && <button className="link" onClick={() => get(`/collections/${coll}/entities?type=${f.type}&limit=1000`)
      .then(setAll).catch(e => setError(e.message))}>Show all {f.total.toLocaleString()}</button>}
    {all && <button className="link" onClick={() => { setAll(null); setQ('') }}>Show fewer</button>}
  </section>
}

export function ActiveFilters({ facets, selected, palette, onToggle }) {
  const byId = {}
  for (const f of facets) for (const v of f.values) byId[v.id] = { ...v, type: f.type }
  const items = selected.map(id => byId[id]).filter(Boolean)
  if (!items.length) return null
  return <div className="rs-active" aria-label="Active filters">
    {items.map(v => <button key={v.id} className="chip" onClick={() => onToggle(v.id)} aria-label={`Remove filter ${v.label}`}>
      <span className="k">{typeLabel(v.type)}</span>{swatch(v.type, v.label, palette)}{v.label}<X {...ICON} />
    </button>)}
  </div>
}

// ----------------------------------------------------------------- entity page
export function EntityView({ coll, id, palette, onBack, onFilter, onOpenEntity, onOpenAsset, act, pick }) {
  const [page, setPage] = useState(null)
  const [error, setError] = useState('')
  const [editing, setEditing] = useState(null)  // 'rename' | 'merge'
  useEffect(() => { get(`/collections/${coll}/entities/${id}`).then(setPage).catch(e => setError(e.message)) }, [coll, id])

  const back = <button className="link" onClick={onBack}><ArrowLeft {...ICON} />Back</button>
  if (error) return <section className="rs-entity">{back}<div className="error" role="alert">{error}</div></section>
  if (!page) return <section className="rs-entity">{back}<p className="rs-note">Loading…</p></section>

  const sources = Object.entries(page.sources)
  const maxSource = Math.max(1, ...sources.map(([, n]) => n))
  const maxYear = Math.max(1, ...page.timeline.map(([, n]) => n))
  const related = page.related.filter(r => r.type !== page.type || page.type === 'concept').slice(0, 24)
  return <section className="rs-entity">
    {back}
    <div className="rs-entity-head">
      <div>
        <span className="kind">{typeLabel(page.type)}</span>
        <h2>{swatch(page.type, page.label, palette)}{page.label}</h2>
        <span className="rec">{plural(page.hidden || page.kind_hidden ? page.assets.length + page.more : page.count, 'image')}{page.first ? ` · ${page.first === page.last ? page.first : `${page.first} → ${page.last}`}` : ''}{page.attr ? ` · pattern ${page.attr}` : ''}</span>
      </div>
      <div className="rs-entity-actions">
        {page.type !== 'pattern' && <button className="quiet" onClick={() => setEditing(editing === 'rename' ? null : 'rename')}><Pencil {...ICON} />Rename</button>}
        {page.type !== 'pattern' && <button className="quiet" onClick={() => setEditing(editing === 'merge' ? null : 'merge')}><GitMerge {...ICON} />Merge</button>}
        {page.hidden
          ? <button className="quiet" onClick={() => act(`/entities/${page.id}/unhide`, {}, () => `Showing “${page.label}” again`)}><Eye {...ICON} />Show again</button>
          : <button className="quiet" title="For junk: kept, but left out of filters, counts, review and learning" onClick={() => act(`/entities/${page.id}/hide`, {}, () => `Hid “${page.label}”`)}><EyeOff {...ICON} />Hide</button>}
        {!page.hidden && !page.kind_hidden && <button className="quiet" onClick={() => onFilter(page.id)}><ListFilter {...ICON} />Filter by this</button>}
      </div>
    </div>
    {(page.hidden || page.kind_hidden) && <p className="rs-hidden-note"><EyeOff {...ICON} />{page.hidden
      ? 'Hidden. It is left out of filters, counts, review and learning. Search still finds these images by their own words'
      : `Every ${typeLabel(page.type).toLowerCase()} is hidden. Show the kind again from Curate › Kinds`}</p>}
    {editing === 'rename' && <InlineForm label="New name" initial={page.label} submit="Rename" onCancel={() => setEditing(null)}
      onSubmit={label => act(`/entities/${page.id}/rename`, { label }, () => `Renamed “${page.label}” to “${label}”`).then(o => o && setEditing(null))} />}
    {editing === 'merge' && <MergeForm coll={coll} page={page} onCancel={() => setEditing(null)}
      onMerge={into => act(`/entities/${page.id}/merge`, { into: into.id }, () => `Merged “${page.label}” into “${into.label}”`)
        .then(o => o && onOpenEntity(into.id))} />}
    {page.merged_from.length > 0 && <p className="rs-note">Also covers {page.merged_from.map(m => <code key={m.key}>{m.key}</code>)}, merged by {[...new Set(page.merged_from.map(m => m.actor))].join(', ')}</p>}

    <div className="rs-entity-facts">
      <section>
        <h3>Where this comes from</h3>
        <ul className="rs-bars">{sources.map(([s, n]) => <li key={s} title={SOURCE_TIP[s]}>
          <span>{SOURCE_LABEL[s] || s}</span><i style={{ transform: `scaleX(${n / maxSource})` }} /><b>{n.toLocaleString()}</b>
        </li>)}</ul>
      </section>
      <section>
        <h3>Over time</h3>
        {page.timeline.length > 1 ? <div className="rs-timeline" role="img" aria-label={page.timeline.map(([y, n]) => `${y}: ${n}`).join(', ')}>
          {page.timeline.map(([y, n]) => <div key={y} title={`${y}: ${plural(n, 'image')}`}><i style={{ transform: `scaleY(${n / maxYear})` }} /></div>)}
        </div> : <p className="rs-note">All in {page.timeline[0]?.[0] || 'an unknown year'}</p>}
        {page.timeline.length > 1 && <div className="rs-timeline-axis"><span>{page.timeline[0][0]}</span><span>{page.timeline.at(-1)[0]}</span></div>}
      </section>
      <section>
        <h3>Appears with</h3>
        {related.length ? <div className="rs-related">{related.map(r => <button key={r.id} onClick={() => onOpenEntity(r.id)}>
          <span className="k">{typeLabel(r.type)}</span>{swatch(r.type, r.label, palette)}{r.label}<span className="n">{r.count}</span>
        </button>)}</div> : <p className="rs-note">Nothing else recurs with it</p>}
      </section>
    </div>

    {page.variants.length > 1 && <p className="rs-note">Read as {page.variants.map(v => <code key={v}>{v}</code>)}</p>}
    {page.members.length > 0 && <section className="rs-entity-members">
      <h3>Recurring numbers of this kind</h3>
      <div className="rs-related">{page.members.map(m => <button key={m.id} onClick={() => onOpenEntity(m.id)}>
        <span className="mono">{m.label}</span><span className="n">{m.count}</span></button>)}</div>
    </section>}

    {page.catalogue.length > 0 && <section className="rs-entity-members">
      <h3>Catalogue</h3>
      {page.catalogue.map((c, i) => <div key={i} className="kv rs-catrow">
        {Object.entries(c.row).filter(([, v]) => v !== '').map(([k, v]) => <div key={k}><span>{k}</span><b>{v}</b></div>)}
        <small className="rs-note">From {c.catalogue}, matched on {c.key_column}</small>
      </div>)}
    </section>}

    {page.suggested_total > 0 && <section className="rs-entity-suggest">
      <div className="rs-grid-head">
        <div><h3>Suggested · {plural(page.suggested_total, 'image')}</h3>
          <span className="rs-note">They look like the images people tagged as {page.label}. Not counted until someone confirms them</span></div>
        <button className="quiet" onClick={() => act('/facts/confirm', { asset_ids: page.suggested.map(a => a.id), entity_id: page.id },
          o => `Confirmed ${typeLabel(page.type)} “${page.label}” on ${plural(o.confirmed, 'image')}`)}><Check {...ICON} />Confirm all shown</button>
      </div>
      <div className="rs-grid">{page.suggested.map(a => <Card key={a.id} r={a} coll={coll} onOpen={() => onOpenAsset(a.id)} note={evidenceText(a.evidence)}
        actions={<>
          <button className="quiet" onClick={() => act('/facts/reject', { asset_ids: [a.id], entity_id: page.id }, () => `Removed “${page.label}” from ${a.filename}`)}><X {...ICON} />No</button>
          <button className="quiet" onClick={() => act('/facts/confirm', { asset_ids: [a.id], entity_id: page.id }, () => `Confirmed “${page.label}” on ${a.filename}`)}><Check {...ICON} />Yes</button>
        </>} />)}</div>
    </section>}

    <div className="rs-grid">
      {page.assets.map(a => <Card key={a.id} r={a} coll={coll} onOpen={() => onOpenAsset(a.id)} note={evidenceText(a.evidence)}
        onPick={pick.on ? () => pick.toggle(a.id) : undefined} picked={pick.set.has(a.id)} />)}
    </div>
    {page.more > 0 && <p className="rs-note">{plural(page.more, 'more image')} not shown. Use “Filter by this” to page through all of them</p>}
    {page.low_confidence_total > 0 && <details className="rs-low">
      <summary>{plural(page.low_confidence_total, 'more image')} with low confidence</summary>
      <p className="rs-note">These are kept and shown for checking, but not counted or used for filters</p>
      <div className="rs-grid">{page.low_confidence.map(a => <Card key={a.id} r={a} coll={coll} onOpen={() => onOpenAsset(a.id)} note={evidenceText(a.evidence)}
        actions={<button className="quiet" onClick={() => act('/facts/confirm', { asset_ids: [a.id], entity_id: page.id }, () => `Confirmed “${page.label}” on ${a.filename}`)}><Check {...ICON} />Confirm</button>} />)}</div>
    </details>}
    {page.rejected_total > 0 && <details className="rs-low">
      <summary>{plural(page.rejected_total, 'image')} where people removed it</summary>
      <div className="rs-grid">{page.rejected.map(a => <Card key={a.id} r={a} coll={coll} onOpen={() => onOpenAsset(a.id)}
        note={`Removed by ${a.rejected_by}`}
        actions={<button className="quiet" onClick={() => act('/facts/confirm', { asset_ids: [a.id], entity_id: page.id }, () => `Restored “${page.label}” on ${a.filename}`)}><RotateCcw {...ICON} />Restore</button>} />)}</div>
    </details>}
  </section>
}

function InlineForm({ label, initial = '', submit, onSubmit, onCancel }) {
  const [v, setV] = useState(initial)
  return <form className="rs-inline" onSubmit={e => { e.preventDefault(); if (v.trim()) onSubmit(v.trim()) }}>
    <label><span>{label}</span><input value={v} onChange={e => setV(e.target.value)} autoFocus /></label>
    <button type="button" className="quiet" onClick={onCancel}>Cancel</button>
    <button className="primary" disabled={!v.trim()}>{submit}</button>
  </form>
}

function MergeForm({ coll, page, onMerge, onCancel }) {
  const [list, setList] = useState([])
  const [q, setQ] = useState('')
  useEffect(() => {
    let live = true
    get(`/collections/${coll}/entities?type=${page.type}&q=${encodeURIComponent(q)}&limit=12`)
      .then(l => { if (live) setList(l.filter(x => x.id !== page.id)) }).catch(() => {})
    return () => { live = false }
  }, [coll, page.type, page.id, q])
  return <div className="rs-inline rs-merge">
    <label><span>Merge “{page.label}” into</span>
      <input value={q} onChange={e => setQ(e.target.value)} placeholder={`Find another ${typeLabel(page.type).toLowerCase()}`} autoFocus /></label>
    <div className="rs-related">{list.map(x => <button key={x.id} onClick={() => onMerge(x)}>{x.label}<span className="n">{x.count}</span></button>)}
      {!list.length && <span className="rs-note">No match</span>}</div>
    <p className="rs-note">All its images move to the one you pick, and future analyses keep sending “{page.key}” there. You can undo it from the history</p>
    <button className="quiet" onClick={onCancel}>Cancel</button>
  </div>
}

// ----------------------------------------------------------------- facts on one image
export function Facts({ entities, palette, onOpenEntity, act, assetId }) {
  const [adding, setAdding] = useState(false)
  const [kind, setKind] = useState('')
  const [value, setValue] = useState('')
  const byType = {}
  const removed = []
  const hidden = []
  for (const e of entities || []) {
    if (e.rejected) { if (!removed.some(r => r.id === e.id)) removed.push(e); continue }
    if (e.hidden) { if (!hidden.some(r => r.id === e.id)) hidden.push(e); continue }
    const t = (byType[e.type] ||= {})
    const one = (t[e.id] ||= { id: e.id, label: e.label, evidence: [] })
    one.evidence.push(e)
  }
  const confirm = it => act('/facts/confirm', { asset_ids: [assetId], entity_id: it.id }, () => `Confirmed “${it.label}”`)
  const remove = it => act('/facts/reject', { asset_ids: [assetId], entity_id: it.id }, () => `Removed “${it.label}” from this image`)
  const fact = (type, it) => {
    const manual = it.evidence.some(e => e.source === 'manual')
    return <span key={it.id} className="fact">
      <button className="link" onClick={() => onOpenEntity(it.id)}>{swatch(type, it.label, palette)}{it.label}</button>
      <small title={it.evidence.map(e => `${SOURCE_TIP[e.source] || e.source}: ${e.evidence}`).join('\n')}>{evidenceText(it.evidence)}</small>
      {type !== 'pattern' && <span className="fact-actions">
        {!manual && <button onClick={() => confirm(it)} aria-label={`Confirm ${it.label}`} title="Confirm"><Check {...ICON} /></button>}
        <button onClick={() => remove(it)} aria-label={`Remove ${it.label}`} title="Remove from this image"><X {...ICON} /></button>
      </span>}
    </span>
  }
  return <div className="kv rs-facts">
    {Object.keys(byType).length === 0 && <p className="rs-note">No facts were extracted from this image yet</p>}
    {Object.entries(byType).map(([type, items]) => {
      // most certain first; weak readings (mostly OCR noise) are kept but folded away
      const all = Object.values(items).map(it => ({ ...it, conf: Math.max(...it.evidence.map(e => e.source === 'manual' ? 1 : e.source === 'suggested' ? 0 : e.conf)) }))
        .sort((a, b) => b.conf - a.conf || a.label.localeCompare(b.label))
      const sure = all.filter(it => it.conf >= 0.5), weak = all.filter(it => it.conf < 0.5)
      return <div key={type}>
        <span>{typeLabel(type)}</span>
        <b>{sure.map(it => fact(type, it))}
          {weak.length > 0 && <details className="rs-weak"><summary>{plural(weak.length, 'low-confidence reading')}</summary>
            {weak.map(it => fact(type, it))}</details>}
        </b>
      </div>
    })}
    {hidden.length > 0 && <div><span>Hidden</span><b>{hidden.map(h => <span key={h.id} className="fact removed">
      <button className="link" onClick={() => onOpenEntity(h.id)}>{typeLabel(h.type)} · {h.label}</button>
    </span>)}</b></div>}
    {removed.length > 0 && <div><span>Removed by people</span><b>{removed.map(r => <span key={r.id} className="fact removed">
      <span className="lab">{typeLabel(r.type)} · {r.label}</span>
      <button className="link" onClick={() => act('/facts/confirm', { asset_ids: [assetId], entity_id: r.id }, () => `Restored “${r.label}”`)}><RotateCcw {...ICON} />Restore</button>
    </span>)}</b></div>}
    <div><span>Add</span><b>
      {adding ? <form className="rs-inline" onSubmit={e => {
        e.preventDefault()
        act('/facts/add', { asset_ids: [assetId], type: kind, label: value }, o => `Added ${typeLabel(o.entity.type)} “${o.entity.label}”`)
          .then(o => { if (o) { setAdding(false); setValue('') } })
      }}>
        <input value={kind} onChange={e => setKind(e.target.value)} placeholder="Kind, e.g. Campaign" aria-label="Kind" required />
        <input value={value} onChange={e => setValue(e.target.value)} placeholder="Value, e.g. Diwali 2025" aria-label="Value" required />
        <button type="button" className="quiet" onClick={() => setAdding(false)}>Cancel</button>
        <button className="primary">Add</button>
      </form> : <button className="link" onClick={() => setAdding(true)}><Plus {...ICON} />Add a fact</button>}
    </b></div>
  </div>
}
