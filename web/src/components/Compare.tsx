import { useEffect, useRef } from 'react'
import type { CompareFeature, Comparison } from '../api'
import { dash, league, num } from '../format'
import { Bar } from './PlayerPanel'

type Props = {
  data: Comparison | null
  error: string | null
  onClose: () => void
  onScout: (id: number) => void
}

export function Compare({ data, error, onClose, onScout }: Props) {
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', onKey)
    ref.current?.focus()
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  return (
    <div className="drawer-backdrop" onClick={onClose}>
      <aside
        className="drawer"
        role="dialog"
        aria-modal="true"
        aria-label="Player comparison"
        tabIndex={-1}
        ref={ref}
        onClick={(e) => e.stopPropagation()}
      >
        <button className="close" onClick={onClose} aria-label="Close comparison">×</button>
        {error && <p className="error">{error}</p>}
        {!data && !error && <p className="muted">Loading…</p>}
        {data && <Body data={data} onScout={onScout} />}
      </aside>
    </div>
  )
}

function Body({ data, onScout }: { data: Comparison; onScout: (id: number) => void }) {
  const { a, b } = data
  const byGap = [...data.features].sort((x, y) => x.gap - y.gap)
  const buckets = groupBy(data.features, (f) => f.bucket_label)
  return (
    <>
      <header className="compare-head">
        <div className="who a">
          <span className="swatch a" />
          <strong>{a.player}</strong>
          <span className="muted small">{a.team} · {league(a.league)} · {a.role}</span>
        </div>
        <div className="who b">
          <span className="swatch b" />
          <strong>{b.player}</strong>
          <span className="muted small">{b.team} · {league(b.league)} · {b.role}</span>
          <button className="ghost" onClick={() => onScout(b.player_id)}>Scout {b.player.split(' ').at(-1)}</button>
        </div>
      </header>

      <div className="compare-summary">
        <Stat label="Similarity" value={data.similarity !== null ? data.similarity.toFixed(2) : dash}
              detail={data.similarity === null ? 'no role in common' : `style, compared as ${data.similarity_role}`} />
        <Stat label="npxG / 90" value={`${num(a.npxg90)} · ${num(b.npxg90)}`} />
        <Stat label="xA / 90" value={`${num(a.xa90)} · ${num(b.xa90)}`} />
        <Stat label="Set pieces" value={`${num(a.sp_ch100, 1)} · ${num(b.sp_ch100, 1)}`}
              detail="chances per 100 deliveries" />
      </div>
      {a.role !== b.role && (
        <p className="note">Different roles: each is ranked against his own ({a.role} vs {b.role}).</p>
      )}

      <div className="compare-lists">
        <FeatureList title="Most alike" items={byGap.slice(0, 6)} />
        <FeatureList title="Biggest differences" items={byGap.slice(-6).reverse()} />
      </div>

      <h3 className="section-title">Every trait <span className="muted small">percentile within role</span></h3>
      {Object.entries(buckets).map(([bucket, feats]) => (
        <div key={bucket} className="compare-bucket">
          <h4>{bucket}</h4>
          {feats.map((f) => <Pair key={f.feature} f={f} />)}
        </div>
      ))}
    </>
  )
}

function Stat({ label, value, detail }: { label: string; value: string; detail?: string }) {
  return (
    <div className="tile">
      <span className="tile-label">{label}</span>
      <span className="tile-value">{value}</span>
      {detail && <span className="tile-detail">{detail}</span>}
    </div>
  )
}

function FeatureList({ title, items }: { title: string; items: CompareFeature[] }) {
  return (
    <div>
      <h3 className="section-title">{title}</h3>
      {items.map((f) => <Pair key={f.feature} f={f} />)}
    </div>
  )
}

function Pair({ f }: { f: CompareFeature }) {
  return (
    <div className="pair" title={`${f.label}: ${Math.round(f.pct_a * 100)} vs ${Math.round(f.pct_b * 100)}`}>
      <span className="pair-label">{f.label}</span>
      <span className="pair-bars">
        <Bar value={f.pct_a} tone="a" />
        <Bar value={f.pct_b} tone="b" />
      </span>
      <span className="pair-nums" aria-hidden="true">{Math.round(f.pct_a * 100)}<br />{Math.round(f.pct_b * 100)}</span>
      <span className="sr-only">{Math.round(f.pct_a * 100)} vs {Math.round(f.pct_b * 100)}</span>
    </div>
  )
}

function groupBy<T>(xs: T[], key: (x: T) => string): Record<string, T[]> {
  const out: Record<string, T[]> = {}
  for (const x of xs) (out[key(x)] ??= []).push(x)
  return out
}
