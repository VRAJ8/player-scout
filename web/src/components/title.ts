import { useEffect } from 'react'

/** Sets the tab title (and what link previews show) for a page. */
export function useTitle(title: string | null) {
  useEffect(() => {
    document.title = title ? `${title} · player-scout` : 'player-scout — who plays like him?'
  }, [title])
}
