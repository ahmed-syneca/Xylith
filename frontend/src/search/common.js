// Shared by the image search components: API access, icon sizing, number and name formatting, labels.

// Same origin by default: the Vite dev proxy (vite.config.js) forwards /api to the backend.
const API = import.meta.env.VITE_API_URL || ''
export const R = `${API}/api/retrieval`

export async function get(path, options) {
  const res = await fetch(`${R}${path}`, options)
  if (!res.ok) {
    const body = await res.json().catch(() => ({}))
    throw new Error(typeof body.detail === 'string' ? body.detail : res.statusText)
  }
  return res.json()
}
export const post = (path, body) => get(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })

export const ICON = { size: 16, strokeWidth: 1.5, 'aria-hidden': true }

export const plural = (n, word) => `${Number(n || 0).toLocaleString()} ${word}${n === 1 ? '' : 's'}`
// "movie-posters_2010" -> "Movie posters 2010": collection names are slugs, people read sentences
export const displayName = s => { const t = (s || '').replace(/[-_]+/g, ' ').trim(); return t.charAt(0).toUpperCase() + t.slice(1) }
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
export function shortDate(iso) {
  if (!iso) return ''
  const [y, m, d] = iso.slice(0, 10).split('-').map(Number)
  return `${d} ${MONTHS[m - 1]}${y === new Date().getFullYear() ? '' : ` ${y}`}`
}

export const CHANNEL = {
  keyword: { label: 'all words', tip: 'Every query word appears in the file name, folder, metadata or text inside the image' },
  keyword_any: { label: 'some words', tip: 'Some of the query words appear' },
  ident: { label: 'number', tip: 'An identifier (part / drawing / product number) matched' },
  ident_weak: { label: 'year', tip: 'A year typed in the query also matched as a number' },
  vector: { label: 'picture', tip: 'The image model judged the picture similar to the query' },
  tags: { label: 'learned tag', tip: 'Tag learned from visually similar images in this collection' },
  colour: { label: 'colour', tip: "Measured dominant colour matches the query's colour" },
  date: { label: 'date', tip: 'Dated within the date you searched for' },
  vlm: { label: 'seen by AI', tip: 'The vision model (Mirage) named this object or colour in the picture' },
}

// Entity types (backend/retrieval/entities.py): singular for one fact, a heading for the sidebar group.
export const TYPE_LABEL = {
  year: 'Year', folder: 'Folder', concept: 'Shows', colour: 'Colour', identifier: 'Number', pattern: 'Number pattern',
  camera: 'Camera', creator: 'Creator', copyright: 'Copyright', keyword: 'Keyword', place: 'Place', software: 'Software', status: 'Review status',
}
export const TYPE_HEADING = {
  year: 'Year', folder: 'Folder', concept: 'Shows', colour: 'Colour', identifier: 'Recurring numbers',
  pattern: 'Number patterns', camera: 'Camera', creator: 'Creator', copyright: 'Copyright', keyword: 'Keywords',
  place: 'Place', software: 'Software', status: 'Review status',
}
export const SOURCE_LABEL = {
  filename: 'File name', folder: 'Folder', image_text: 'Text in image', metadata: 'Metadata', file_time: 'File time',
  pixels: 'Measured colour', propagated: 'Look-alike images', manual: 'Added by a person', catalogue: 'Catalogue',
  suggested: 'Suggested',
}
export const SOURCE_TIP = {
  filename: 'Found in the file name', folder: 'Found in the folder path', image_text: 'Read from text printed in the image',
  metadata: 'Read from EXIF, IPTC or XMP metadata', file_time: "Taken from the file's modified time",
  pixels: 'Measured from the pixels', propagated: 'Learned: visually similar images in this collection carry this word',
  manual: 'Added or confirmed by a person', catalogue: 'From an imported catalogue row whose number appears on the image',
  suggested: 'Looks like images a person tagged. Not counted until someone confirms it',
}
const pct = c => (c < 1 ? ` ${Math.round(c * 100)}%` : '')
export const evidenceText = ev => ev.map(e => e.source === 'manual' ? (e.evidence || SOURCE_LABEL.manual).replace(/ on \d{4}-\d\d-\d\d$/, '')
  : `${SOURCE_LABEL[e.source] || e.source}${pct(e.conf)}`).join(', ')

// The name people type in Curate; every correction is recorded in the history under it.
const ACTOR_KEY = 'xylith.actor'
export const getActor = () => { try { return localStorage.getItem(ACTOR_KEY) || '' } catch { return '' } }
export const setActor = name => { try { localStorage.setItem(ACTOR_KEY, name) } catch { /* private mode */ } }

const custom = t => t.endsWith('_catalogue') ? `${displayName(t.slice(0, -10))} (catalogue)` : displayName(t)
// Names people gave kinds in Curate › Kinds ('article_type' -> 'Product type'); loaded per collection.
let KIND_NAMES = {}
export const setKindNames = list => { KIND_NAMES = Object.fromEntries((list || []).filter(k => k.label).map(k => [k.type, k.label])) }
export const defaultTypeLabel = t => TYPE_LABEL[t] || custom(t)
export const typeLabel = t => KIND_NAMES[t] || defaultTypeLabel(t)
export const typeHeading = t => KIND_NAMES[t] || TYPE_HEADING[t] || custom(t)
export const groupName = terms => (terms?.length ? terms.join(' · ') : 'Unnamed group')

export function when(iso) {
  if (!iso) return ''
  const d = new Date(iso)
  return `${shortDate(iso)}, ${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`
}

// One sentence per history entry.
export function describeChange(h) {
  const d = h.detail, e = d.entity, n = d.assets?.length
  const fact = e ? `${typeLabel(e.type)} “${e.label}”` : ''
  switch (h.action) {
    case 'add': return `Added ${fact} to ${plural(n, 'image')}${d.created ? ' (new)' : ''}`
    case 'confirm': return `Confirmed ${fact} on ${plural(n, 'image')}`
    case 'reject': return `Removed ${fact} from ${plural(n, 'image')}`
    case 'rename': return `Renamed ${typeLabel(e.type).toLowerCase()} “${d.before}” to “${d.after}”`
    case 'merge': return `Merged ${fact} into “${d.into.label}”`
    case 'import_catalogue': return `Imported ${d.filename}: ${d.matched_rows.toLocaleString()} of ${plural(d.rows, 'row')} matched, ${plural(d.linked_images, 'image')} linked`
    case 'remove_catalogue': return `Removed catalogue ${d.filename}`
    case 'hide': return `Hid ${fact}`
    case 'unhide': return `Showed ${fact} again`
    case 'kind': {
      const name = x => x.label || defaultTypeLabel(d.type)
      if (d.before.hidden !== d.after.hidden) return `${d.after.hidden ? 'Hid' : 'Showed'} the kind “${name(d.before)}”${d.after.hidden ? '' : ' again'}`
      return d.after.label ? `Renamed the kind “${name(d.before)}” to “${d.after.label}”` : `Reset the kind name “${d.before.label}”`
    }
    case 'catalogue_columns': return `Changed the filters from ${d.filename}: ${d.after.join(', ') || 'none'}`
    case 'undo': return `Undid change ${d.undid}`
    default: return h.action
  }
}
export const UNDOABLE = new Set(['add', 'confirm', 'reject', 'rename', 'merge', 'import_catalogue', 'remove_catalogue',
  'hide', 'unhide', 'kind', 'catalogue_columns'])
