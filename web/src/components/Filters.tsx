import type { SearchFilters } from '../api'

type Props = { value: SearchFilters; onChange: (f: SearchFilters) => void }

export function Filters({ value, onChange }: Props) {
  const set = (patch: Partial<SearchFilters>) => onChange({ ...value, ...patch })
  return (
    <div className="filters" role="group" aria-label="Filters">
      <label className="filter">
        <span>Show</span>
        <select value={value.n} onChange={(e) => set({ n: Number(e.target.value) })}>
          {[10, 15, 20, 30].map((n) => <option key={n} value={n}>{n}</option>)}
        </select>
      </label>

      <label className="filter">
        <span>Max age</span>
        <select
          value={value.maxAge ?? ''}
          onChange={(e) => set({ maxAge: e.target.value ? Number(e.target.value) : null })}
        >
          <option value="">Any</option>
          {[21, 23, 25, 28, 30].map((a) => <option key={a} value={a}>{a}</option>)}
        </select>
      </label>

      <Toggle
        label="Set-piece takers"
        hint="Of his 30 closest, those whose chances per delivery rank at or above this percentile among takers."
        on={value.setPieces !== null}
        onToggle={(on) => set({ setPieces: on ? 70 : null })}
      >
        <select
          aria-label="Set-piece percentile"
          value={value.setPieces ?? 70}
          disabled={value.setPieces === null}
          onChange={(e) => set({ setPieces: Number(e.target.value) })}
        >
          {[50, 70, 80, 90].map((p) => <option key={p} value={p}>{p}th pct+</option>)}
        </select>
      </Toggle>

      <Toggle
        label="At his level"
        hint="Of his 30 closest, those producing at least this share of his npxG + open-play xA per 90."
        on={value.level !== null}
        onToggle={(on) => set({ level: on ? 80 : null })}
      >
        <select
          aria-label="Share of his output"
          value={value.level ?? 80}
          disabled={value.level === null}
          onChange={(e) => set({ level: Number(e.target.value) })}
        >
          {[60, 80, 100, 120].map((p) => <option key={p} value={p}>{p}%+</option>)}
        </select>
      </Toggle>
    </div>
  )
}

function Toggle(props: {
  label: string; hint: string; on: boolean; onToggle: (on: boolean) => void; children: React.ReactNode
}) {
  return (
    <div className={`filter toggle ${props.on ? 'on' : ''}`} title={props.hint}>
      <label>
        <input type="checkbox" checked={props.on} onChange={(e) => props.onToggle(e.target.checked)} />
        <span>{props.label}</span>
      </label>
      {props.children}
    </div>
  )
}
