import { useCallback, useEffect, useRef, useState } from 'react'
import { FilePlus2, MessageSquareText, Search, ShieldCheck } from 'lucide-react'
import { ICON, R, get, post } from './common.js'

const MAX_UPLOAD = 200  // files per request to the server
const RUNNING = new Set(['queued', 'scanning', 'analysing', 'labelling', 'reading', 'learning'])
const STAGE = { queued: 'Waiting to start', scanning: 'Listing the files', analysing: 'Reading file details',
  labelling: 'Naming objects and colours', reading: 'Reading each document (Mirage + PaddleOCR)',
  learning: 'Finishing up' }
const QUICK = ['What are the names?', 'Address', 'Date of birth', 'Dates', 'Amounts', 'Card number']

const slug = s => (s || '').toLowerCase().replace(/[^a-z0-9_-]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 64)
const Lines = ({ text }) => text.split('\n').map((l, i) => <p key={i}>{l}</p>)

// Documents: load a batch of document images, see what was read from each (name, address, people,
// dates ...), search them, and ask any one of them a question. Answers come from the document's own text.
export function AskPanel({ coll, collections = [], onOpen, onStarted, onClose }) {
  const [name, setName] = useState(coll || 'documents')
  const [docs, setDocs] = useState(null)
  const [query, setQuery] = useState('')
  const [error, setError] = useState('')
  const [job, setJob] = useState(null)
  const existing = collections.find(c => c.name === name)

  const load = useCallback(async (q = query) => {
    if (!collections.some(c => c.name === name)) { setDocs(null); return }
    try {
      setError('')
      setDocs(await get(`/collections/${name}/documents?q=${encodeURIComponent(q)}&limit=200`))
    } catch (e) { setError(e.message) }
  }, [name, collections]) // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => { load() }, [load])

  // while this collection is being analysed: show progress, then list the documents when it ends
  useEffect(() => {
    if (!job || !RUNNING.has(job.status)) return undefined
    const t = setTimeout(async () => {
      try {
        const j = await get(`/collections/${name}/index`)
        setJob(j)
        if (!RUNNING.has(j.status)) load()
      } catch (e) { setError(e.message) }
    }, 2000)
    return () => clearTimeout(t)
  }, [job, name, load])

  return <section className="rs-analyse rs-ask">
    <div className="rs-analyse-head">
      <div>
        <h2>Documents</h2>
        <p>Load ID cards and legal documents (Aadhaar, PAN, agreements, affidavits …). Mirage reads each one and the
          details are listed below: name, address, people named, dates, amounts. Search them, then ask any document a question.</p>
      </div>
      <button className="quiet" onClick={onClose}>Close</button>
    </div>

    <label className="rs-ask-coll">
      <span>Collection</span>
      <input list="rs-ask-colls" value={name} onChange={e => { setName(slug(e.target.value)); setJob(null) }} aria-label="Collection" />
      <datalist id="rs-ask-colls">{collections.map(c => <option key={c.name} value={c.name} />)}</datalist>
      <small className="muted">{existing ? `${existing.assets} images` : 'new: created when you load documents'}</small>
    </label>

    <Loader name={name} existing={!!existing} busy={!!job && RUNNING.has(job.status)}
      onStarted={j => { setJob(j); onStarted?.(name) }} onError={setError} />

    {existing && !(job && RUNNING.has(job.status)) && <button type="button" className="quiet rs-ask-readall"
      onClick={async () => { setError(''); try { setJob(await post(`/collections/${name}/index`, { mode: 'documents' })) }
        catch (e) { setError(e.message) } }}>
      Read the documents in “{name}”</button>}
    {job && RUNNING.has(job.status) && <p className="rs-ask-progress" aria-live="polite"><i />
      {STAGE[job.status] || job.status}{job.progress?.todo ? ` · ${job.progress.done} of ${job.progress.todo}` : ''}</p>}
    {job?.status === 'failed' && <p className="warn-text">Analysis failed: {job.error}</p>}
    {error && <p className="warn-text">{error}</p>}

    {docs && <>
      <form className="rs-ask-q" role="search" onSubmit={e => { e.preventDefault(); load(query) }}>
        <label>
          <Search {...ICON} />
          <input value={query} onChange={e => setQuery(e.target.value)} aria-label="Search documents"
            placeholder="Search documents: a person’s name, a type (aadhaar, rental) or any word in them" />
        </label>
        <button className="primary">Search</button>
        {docs.query && <button type="button" className="quiet" onClick={() => { setQuery(''); load('') }}>Show all</button>}
      </form>
      <div className="rs-ask-bar">
        <span className="rs-ask-meta">{docs.total} document{docs.total === 1 ? '' : 's'}{docs.query ? ` matching “${docs.query}”` : ''}</span>
      </div>
      {docs.total === 0 && <p className="rs-note">{docs.query ? 'No document matches. Try part of the name or another word.'
        : 'No documents found in this collection yet. Load some above.'}</p>}
      <div className="rs-ask-docs">
        {docs.documents.map(d => <DocumentCard key={d.id} coll={name} doc={d}
          onOpen={() => onOpen?.(name, d.id)} />)}
      </div>
    </>}
    <p className="rs-note rs-ask-private"><ShieldCheck {...ICON} />Answers come only from text printed on the documents</p>
  </section>
}

function Loader({ name, existing, busy, onStarted, onError }) {
  const [files, setFiles] = useState([])
  const [sending, setSending] = useState('')
  const [done, setDone] = useState(null)
  const [drag, setDrag] = useState(false)
  const input = useRef(null)

  function add(list) {
    const all = [...list]
    const imgs = all.filter(f => /\.(jpe?g|png|webp|tiff?|bmp|gif)$/i.test(f.name))
    const seen = new Set(files.map(f => f.name + f.size))
    setFiles([...files, ...imgs.filter(f => !seen.has(f.name + f.size))]); setDone(null)
    onError(imgs.length < all.length ? `${all.length - imgs.length} file(s) skipped: only JPEG, PNG, WebP, TIFF, BMP or GIF images` : '')
  }

  async function start() {
    onError(''); setDone(null)
    const saved = [], skipped = [], rejected = []
    let folder = null
    try {
      for (let i = 0; i < files.length; i += MAX_UPLOAD) {
        setSending(`Uploading ${Math.min(i + MAX_UPLOAD, files.length)} of ${files.length}…`)
        const form = new FormData()
        files.slice(i, i + MAX_UPLOAD).forEach(f => form.append('files', f))
        const res = await fetch(`${R}/collections/${name}/upload`, { method: 'POST', body: form })
        const body = await res.json().catch(() => ({}))
        if (!res.ok) throw new Error(typeof body.detail === 'string' ? body.detail : res.statusText)
        folder = body.folder; saved.push(...body.saved); skipped.push(...body.skipped); rejected.push(...body.rejected)
      }
      if (saved.length || !existing) {
        setSending('Starting…')
        // documents only: their text and fields, no object or colour naming
        onStarted(await post(`/collections/${name}/index`, { folder, mode: 'documents' }))
      }
      setDone({ saved, skipped, rejected }); setFiles([])
    } catch (e) { onError(e.message) } finally { setSending('') }
  }

  return <div className="rs-ask-load">
    <div className={`rs-ask-drop rs-ask-many ${drag ? 'over' : ''}`}
      onDragOver={e => { e.preventDefault(); setDrag(true) }} onDragLeave={() => setDrag(false)}
      onDrop={e => { e.preventDefault(); setDrag(false); add(e.dataTransfer.files) }}>
      <button className="rs-ask-add" onClick={() => input.current?.click()} disabled={!!sending}>
        <FilePlus2 {...ICON} />{files.length ? 'Add more documents' : 'Choose or drop document images (JPEG, PNG …)'}
      </button>
      {files.length > 0 && <div className="rs-ask-list">
        <p><b>{files.length} document{files.length === 1 ? '' : 's'}</b> ready
          <button className="link" onClick={() => setFiles([])} disabled={!!sending}>Clear</button></p>
        <ul>{files.slice(0, 12).map(f => <li key={f.name + f.size}>{f.name}</li>)}
          {files.length > 12 && <li className="muted">and {files.length - 12} more</li>}</ul>
      </div>}
      <input ref={input} type="file" accept="image/*" multiple hidden onChange={e => { add(e.target.files); e.target.value = '' }} />
    </div>
    <div className="rs-ask-loadbar">
      <button className="primary" disabled={!!sending || busy || !files.length || !name} onClick={start}>
        {sending || `Load ${files.length || ''} document${files.length === 1 ? '' : 's'}`}</button>
      <span className="rs-note">Saved on the server in data/uploads/{name || '…'} · Mirage reads each document in about 5 s</span>
    </div>
    {done && <p className="rs-note" aria-live="polite">{done.saved.length} loaded{done.skipped.length ? `, ${done.skipped.length} already there` : ''}
      {done.rejected.length ? `, ${done.rejected.length} not accepted (${done.rejected.slice(0, 3).map(r => `${r.file}: ${r.reason}`).join('; ')})` : ''}</p>}
  </div>
}

// JSON with one line per object in a list (Mirage's objects and text lines), so it stays readable
function pretty(v, ind = '') {
  if (Array.isArray(v) && v.length && v.every(x => x && typeof x === 'object'))
    return '[\n' + v.map(x => ind + '  ' + JSON.stringify(x)).join(',\n') + '\n' + ind + ']'
  if (v && typeof v === 'object' && !Array.isArray(v)) {
    const ks = Object.keys(v)
    if (!ks.length) return '{}'
    return '{\n' + ks.map(k => `${ind}  ${JSON.stringify(k)}: ${pretty(v[k], ind + '  ')}`).join(',\n') + '\n' + ind + '}'
  }
  return JSON.stringify(v)
}

function RawMetadata({ raw, filename }) {
  const [copied, setCopied] = useState(false)
  if (!raw) return null
  const text = pretty(raw)
  return <details className="rs-ask-lines rs-ask-raw">
    <summary>Raw metadata (file, EXIF, everything Mirage saw and read, every field)</summary>
    <button type="button" className="quiet" onClick={async () => {
      try { await navigator.clipboard.writeText(text); setCopied(true); setTimeout(() => setCopied(false), 1500) } catch { /* no clipboard */ }
    }}>{copied ? 'Copied' : 'Copy JSON'}</button>
    <pre aria-label={`Raw metadata of ${filename}`}>{text}</pre>
  </details>
}

function DocumentCard({ coll, doc, onOpen }) {
  const [question, setQuestion] = useState('')
  const [answer, setAnswer] = useState(null)
  const [busy, setBusy] = useState(false)

  async function ask(q = question) {
    if (!q.trim()) return
    setQuestion(q); setBusy(true)
    try { setAnswer(await post(`/collections/${coll}/assets/${doc.id}/ask`, { question: q })) }
    catch (e) { setAnswer({ answer: e.message, found: [] }) } finally { setBusy(false) }
  }

  return <article className="rs-ask-doc">
    <button className="rs-ask-thumb" onClick={onOpen} title="Open this image">
      <img src={`${R}/collections/${coll}/assets/${doc.id}/thumb`} alt={doc.filename} loading="lazy" />
    </button>
    <div className="rs-ask-body">
      <p className="rs-ask-meta"><b>{doc.document}</b> · {doc.filename}</p>
      {doc.details.length ? <dl className="rs-ask-fields">
        {doc.details.map((x, i) => <div key={i}><dt>{x.label}</dt><dd>{String(x.value)}</dd></div>)}
      </dl> : <p className="rs-note">Nothing recognisable was read: see the text below</p>}
      <details className="rs-ask-lines">
        <summary>All text read ({doc.text.split('\n').length} lines)</summary>
        <ol>{doc.text.split('\n').map((l, i) => <li key={i}>{l}</li>)}</ol>
      </details>
      <RawMetadata raw={doc.raw} filename={doc.filename} />
      <form className="rs-ask-q small" onSubmit={e => { e.preventDefault(); ask() }}>
        <label>
          <MessageSquareText {...ICON} />
          <input value={question} onChange={e => setQuestion(e.target.value)} placeholder="Ask this document: what are the names?"
            aria-label={`Ask ${doc.filename}`} />
        </label>
        <button className="quiet" disabled={busy || !question.trim()}>{busy ? 'Answering…' : 'Ask'}</button>
      </form>
      <div className="rs-ask-quick">
        {QUICK.map(q => <button key={q} className="chip" disabled={busy} onClick={() => ask(q)}>{q}</button>)}
      </div>
      {answer && <div className={`rs-ask-answer ${answer.found?.length ? '' : 'none'}`} aria-live="polite"><Lines text={answer.answer} /></div>}
    </div>
  </article>
}
