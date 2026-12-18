import { Check } from 'lucide-react'
import { CHANNEL, ICON, R } from './common.js'

// One image in a results grid: the picture on its mount, the file name, and a mono record line.
// `note` replaces the "matched on" line (entity pages show where the fact came from instead).
// With `onPick` the card selects instead of opening; `actions` adds buttons under the card.
export function Card({ r, rank, coll, onOpen, note, onPick, picked, actions }) {
  return <div className={`rs-card ${onPick ? 'picking' : ''} ${picked ? 'picked' : ''}`} data-asset={onPick ? r.id : undefined}>
    <button className="rs-card-hit" onClick={onPick || onOpen} aria-pressed={onPick ? !!picked : undefined}
      aria-label={onPick ? `${picked ? 'Deselect' : 'Select'} ${r.filename}` : undefined}>
      {onPick && <span className="tick" aria-hidden="true">{picked && <Check {...ICON} size={14} />}</span>}
      <img loading="lazy" src={`${R}/collections/${coll}/assets/${r.id}/thumb`} alt={r.filename} />
      <div className="meta">
        <strong title={r.path}>{r.filename}</strong>
        <span className="rec">{[rank && String(rank).padStart(2, '0'), r.date, r.duplicates?.length && `+${r.duplicates.length} similar`].filter(Boolean).join(' · ')}</span>
        {note ? <span className="why">{note}</span> : r.matched_by && <span className="why" title={Object.keys(r.matched_by).map(k => CHANNEL[k]?.tip || k).join('\n')}>
          Matched on {Object.keys(r.matched_by).map(k => CHANNEL[k]?.label || k).join(', ')}
        </span>}
      </div>
    </button>
    {actions && <div className="rs-card-actions">{actions}</div>}
  </div>
}
