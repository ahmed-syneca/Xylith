import { useEffect, useState } from 'react'
import { ArrowUp, CheckCircle2, Folder, XCircle } from 'lucide-react'
import { ACTIVE } from './jobs.js'

const ICON = { size: 16, strokeWidth: 1.5, 'aria-hidden': true }

const STAGE = {
  queued: 'Waiting for the current analysis to finish',
  scanning: 'Listing files and checking what is new',
  analysing: 'Analysing images',
  labelling: 'Naming the object and colour in each image',
  reading: 'Reading each document',
  learning: 'Learning words, groups and search weights for this collection',
  completed: 'Finished',
  cancelled: 'Stopped',
  failed: 'Failed',
}
const TEXT_MODES = [
  ['always', 'Read text in every image', 'Recommended. Finds every printed number and word, from labels and packaging to drawing numbers'],
  ['auto', 'Only where text is likely', 'Faster, but small print can be missed'],
  ['never', "Don't read text", 'Fastest. Words and numbers inside the images will not be searchable'],
]
// Measured on this pipeline: about 0.17 s per photo, about 0.75 s per text-heavy scan or drawing.
const SECONDS_PER_IMAGE = [0.17, 0.75]

const fmt = n => Number(n || 0).toLocaleString()
const slug = s => (s || '').toLowerCase().replace(/[^a-z0-9_-]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 64)
const baseName = p => (p || '').split(/[\\/]/).filter(Boolean).pop() || ''
function duration(s) {
  if (s == null || !isFinite(s)) return ''
  if (s < 60) return `${Math.max(1, Math.round(s))} s`
  if (s < 3600) return `${Math.round(s / 60)} min`
  return `${(s / 3600).toFixed(1)} h`
}
function bytes(b) {
  const u = ['B', 'KB', 'MB', 'GB', 'TB']
  let i = 0
  while (b >= 1024 && i < u.length - 1) { b /= 1024; i++ }
  return `${b.toFixed(i ? 1 : 0)} ${u[i]}`
}

export function AnalysePanel({ api, collections, onStarted, onClose }) {
  const [listing, setListing] = useState(null)
  const [pathInput, setPathInput] = useState('')
  const [scan, setScan] = useState(null)
  const [counting, setCounting] = useState(false)
  const [name, setName] = useState('')
  const [mode, setMode] = useState('always')
  const [starting, setStarting] = useState(false)
  const [error, setError] = useState('')
  const existing = collections.find(c => c.name === name)

  useEffect(() => {
    api('/folders').then(l => { setListing(l); setPathInput('') }).catch(e => setError(e.message))
  }, [api])

  async function go(path) {
    setError(''); setScan(null)
    try {
      const l = await api(`/folders${path ? `?path=${encodeURIComponent(path)}` : ''}`)
      setListing(l); setPathInput(l.path || '')
    } catch (e) { setError(e.message) }
  }

  async function count(folder, collection) {
    setCounting(true); setError('')
    try {
      const q = new URLSearchParams({ path: folder })
      if (collection) q.set('collection', collection)
      setScan(await api(`/folders/scan?${q}`))
    } catch (e) { setError(e.message) } finally { setCounting(false) }
  }

  function choose() {
    const n = name || slug(baseName(listing.path)) || 'images'
    setName(n)
    count(listing.path, n)
  }

  async function start() {
    if (!/^[A-Za-z0-9_-]{1,64}$/.test(name)) { setError("Collection names use letters, digits, '-' and '_' only."); return }
    setStarting(true); setError('')
    try {
      await api(`/collections/${name}/index`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ folder: scan.path, ocr_mode: mode }),
      })
      onStarted(name)
    } catch (e) { setError(e.message) } finally { setStarting(false) }
  }

  const todo = scan ? Math.max(0, scan.images - scan.already_indexed) : 0
  const modeFactor = mode === 'never' ? 0.6 : 1

  return <section className="rs-analyse">
    <div className="rs-analyse-head">
      <div>
        <h2>Analyse a folder of images</h2>
        <p>Pick a folder on the computer running the backend. Every image in it and in its sub-folders is analysed
          once: metadata, dates, text inside the image, colours, near-duplicates and an image fingerprint. Originals are never copied or changed.</p>
      </div>
      <button className="quiet" onClick={onClose}>Close</button>
    </div>

    <ol className="rs-steps">
      <li>
        <h3><span className="rec">1</span>Choose the folder</h3>
        <form className="rs-path" onSubmit={e => { e.preventDefault(); go(pathInput.trim()) }}>
          <button type="button" className="quiet" disabled={!listing?.path} onClick={() => go(listing.parent || '')} title="Up one folder"><ArrowUp {...ICON} />Up</button>
          <input value={pathInput} onChange={e => setPathInput(e.target.value)} placeholder="/home/me/Pictures/campaign-2025" aria-label="Folder path" />
          <button className="quiet">Go</button>
        </form>
        {listing && <>
          {!listing.path && <p className="rs-roots">Folders the server may read: {listing.roots.join(' · ')}. To allow another drive or network share,
            add it to <code>RETRIEVAL_ALLOWED_ROOTS</code> in <code>backend/.env</code> and restart the backend.</p>}
          <div className="rs-dirs">
            {listing.dirs.map(d => <button key={d.path} type="button" onClick={() => go(d.path)} title={d.path}><Folder {...ICON} />{d.name}</button>)}
            {!listing.dirs.length && <span className="rs-note">No sub-folders here</span>}
            {listing.more_dirs > 0 && <span className="rs-note">{fmt(listing.more_dirs)} more. Type a path to go there directly</span>}
          </div>
          {listing.path && <div className="rs-here">
            <span><b>{listing.path}</b> · {fmt(listing.images_here)} image{listing.images_here === 1 ? '' : 's'} here, sub-folders included in the analysis</span>
            <button className="primary" disabled={counting} onClick={choose}>{counting ? 'Counting images…' : 'Use this folder'}</button>
          </div>}
        </>}
      </li>

      {scan && <li>
        <h3><span className="rec">2</span>Check and start</h3>
        <div className="rs-scan">
          <div><strong>{scan.truncated ? 'At least ' : ''}{fmt(scan.images)}</strong><span>images</span></div>
          <div><strong>{fmt(scan.folders_with_images)}</strong><span>folders with images</span></div>
          <div><strong>{bytes(scan.bytes)}</strong><span>total size</span></div>
          <div><strong>{fmt(todo)}</strong><span>new to analyse</span></div>
          <div><strong>{todo ? `${duration(todo * SECONDS_PER_IMAGE[0] * modeFactor)}–${duration(todo * SECONDS_PER_IMAGE[1] * modeFactor)}` : '—'}</strong><span>estimated time</span></div>
        </div>
        <p className="rs-note">
          {Object.entries(scan.by_type).map(([k, v]) => `${k} ${fmt(v)}`).join(' · ')}
          {scan.truncated && ' · counting stopped early on this very large folder, the analysis itself includes everything'}
          {scan.already_indexed > 0 && ` · ${fmt(scan.already_indexed)} already analysed in “${name}”, unchanged files are skipped`}
        </p>
        <p className="rs-note">Photos are analysed faster than text-heavy scans and drawings, so the real time is usually near one end of the estimate</p>
        {scan.images === 0 && <p className="warn-text">No images found here. Supported: .jpg .jpeg .png .webp .tif .tiff .bmp .gif</p>}

        <label className="rs-field">
          <span>Collection</span>
          <input list="rs-collection-names" value={name} onChange={e => setName(e.target.value.trim())}
            onBlur={() => name && count(scan.path, name)} aria-label="Collection name" />
          <datalist id="rs-collection-names">{collections.map(c => <option key={c.name} value={c.name} />)}</datalist>
          <em>{existing ? `Adds to the existing collection “${existing.name}”, ${fmt(existing.assets)} images` : 'A new collection is created with this name'}</em>
        </label>

        <fieldset className="rs-field">
          <span>Text inside images</span>
          {TEXT_MODES.map(([value, label, help]) => <label key={value} className="rs-radio">
            <input type="radio" name="text-mode" value={value} checked={mode === value} onChange={() => setMode(value)} />
            <b>{label}</b><em>{help}</em>
          </label>)}
        </fieldset>

        <div className="rs-start">
          <button className="primary" disabled={starting || !scan.images || !name} onClick={start}>
            {starting ? 'Starting…' : todo ? `Analyse ${fmt(todo)} image${todo === 1 ? '' : 's'}` : 'Check for changes'}
          </button>
          <span className="muted">Runs on the server, so you can close this page and come back. New images become searchable when the analysis ends</span>
        </div>
      </li>}
    </ol>
    {error && <div className="error" role="alert">{error}<button onClick={() => setError('')}>Dismiss</button></div>}
  </section>
}

export function JobCard({ job, onCancel, onOpen, onDismiss }) {
  const p = job.progress
  const active = ACTIVE.has(job.status)
  // the pace since the first image was done, when the job reports it: loading the models makes the
  // first image slow, and averaging it in made "about 1.1 h left" of a five-minute job
  // reading documents: no estimate until that pace is known (the first images include model loading)
  const warming = job.status === 'reading' && !(p?.steady?.elapsed > 0)
  const rate = warming ? 0 : p?.steady?.elapsed > 0 ? p.steady.done / p.steady.elapsed : p && p.elapsed > 0 ? p.done / p.elapsed : 0
  const left = rate > 0 ? (p.todo - p.done) / rate : null
  const pct = ['analysing', 'labelling', 'reading'].includes(job.status) && p?.todo ? Math.round((100 * p.done) / p.todo) : null
  const s = job.stats
  return <div className={`rs-job ${job.status}`}>
    <div className="rs-job-top">
      <div>
        <strong>{job.collection.charAt(0).toUpperCase() + job.collection.slice(1).replace(/[-_]+/g, ' ')}</strong>
        <span className="rec" title={job.folders?.join('\n')}>
          {job.folder}{job.folders?.length > 1 ? ` (folder ${(job.folder_index || 0) + 1} of ${job.folders.length})` : ''}
        </span>
      </div>
      <div className="rs-job-actions">
        {active && job.status !== 'learning' && <button className="quiet" onClick={onCancel}>Stop</button>}
        {job.status === 'completed' && <button className="primary" onClick={onOpen}>Open collection</button>}
        {!active && <button className="quiet" onClick={onDismiss}>Dismiss</button>}
      </div>
    </div>
    <div className={`rs-job-stage ${job.status === 'completed' ? 'done' : job.status === 'failed' ? 'bad' : ''}`}>
      {job.status === 'completed' && <CheckCircle2 {...ICON} />}{job.status === 'failed' && <XCircle {...ICON} />}
      {STAGE[job.status] || job.status}{pct != null ? ` · ${pct}%` : ''}
    </div>
    {active && <div className={`rs-bar ${pct == null ? 'busy' : ''}`} role="progressbar" aria-valuenow={pct ?? undefined} aria-valuemin={0} aria-valuemax={100}>
      <span style={pct == null ? undefined : { transform: `scaleX(${pct / 100})` }} />
    </div>}
    {active && p && <div className="rec small">
      {fmt(p.done)} / {fmt(p.todo)} {job.status === 'labelling' ? 'images labelled' : job.status === 'reading' ? 'documents read' : 'new images'}
      {warming && ' · loading the reading models, then working out the time left…'}
      {rate > 0 && ` · ${rate >= 1 ? `${rate.toFixed(1)} images/s` : `${(1 / rate).toFixed(1)} s an image`} · about ${duration(left)} left`}
      {p.skipped_unchanged > 0 && ` · ${fmt(p.skipped_unchanged)} unchanged skipped`}
      {p.failed_count > 0 && <b className="warn-text"> · {fmt(p.failed_count)} could not be read</b>}
    </div>}
    {!active && s && <div className="rec small">
      {fmt(s.indexed)} image{s.indexed === 1 ? '' : 's'} analysed in {duration(s.elapsed) || '0 s'}
      {s.skipped_unchanged > 0 && ` · ${fmt(s.skipped_unchanged)} unchanged skipped`}
      {` · ${fmt(s.total)} images in the folder`}
      {job.vlm && ` · ${fmt(job.vlm.labelled)} labelled by the vision model`}
      {job.learn && ` · learned ${fmt(job.learn.vocab)} terms and ${fmt(job.learn.clusters)} groups`}
    </div>}
    {job.status === 'cancelled' && <p className="rs-note">Everything analysed so far is kept and searchable. Run it again to continue from where it stopped.</p>}
    {job.status === 'failed' && <p className="rs-note warn-text">{job.error}</p>}
    {job.failed?.length > 0 && <details className="rs-failed">
      <summary>{fmt(s?.failed_count ?? job.failed.length)} file{job.failed.length === 1 ? '' : 's'} could not be read and will be retried next run</summary>
      <ul>{job.failed.map(f => <li key={f.path}><code>{f.path}</code> {f.error}</li>)}</ul>
    </details>}
  </div>
}
