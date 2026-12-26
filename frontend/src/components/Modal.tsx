import React, { useEffect, useRef } from 'react'
import { X } from 'lucide-react'

interface Props {
  title: string
  description?: string
  width?: string
  busy?: boolean
  footer: React.ReactNode
  onClose: () => void
  children: React.ReactNode
}

/** Shared dialog shell: fixed header and footer, scrolling body, Escape to close, focus kept inside. */
export const Modal: React.FC<Props> = ({
  title,
  description,
  width = 'max-w-5xl',
  busy = false,
  footer,
  onClose,
  children,
}) => {
  const panelRef = useRef<HTMLDivElement>(null)
  const closeRef = useRef(onClose)
  closeRef.current = busy ? () => {} : onClose

  useEffect(() => {
    const previous = document.activeElement as HTMLElement | null
    const { overflow } = document.body.style
    document.body.style.overflow = 'hidden'
    panelRef.current?.focus()
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') closeRef.current()
      if (e.key !== 'Tab' || !panelRef.current) return
      const items = [
        ...panelRef.current.querySelectorAll<HTMLElement>('button, a[href], input, select, textarea'),
      ].filter((el) => !el.hasAttribute('disabled') && el.offsetParent !== null)
      const first = items[0]
      const last = items[items.length - 1]
      const at = document.activeElement
      if (e.shiftKey && (at === first || at === panelRef.current)) {
        e.preventDefault()
        last?.focus()
      } else if (!e.shiftKey && at === last) {
        e.preventDefault()
        first?.focus()
      }
    }
    window.addEventListener('keydown', onKey)
    return () => {
      window.removeEventListener('keydown', onKey)
      document.body.style.overflow = overflow
      previous?.focus?.()
    }
  }, [])

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/65 p-4">
      <div
        ref={panelRef}
        role="dialog"
        aria-modal="true"
        aria-label={title}
        tabIndex={-1}
        className={`flex max-h-[92vh] w-full flex-col overflow-hidden rounded-ctl border border-line-2 bg-panel shadow-2xl shadow-black/60 outline-none ${width}`}
      >
        <header className="flex shrink-0 items-start justify-between gap-6 border-b border-line px-5 py-3.5">
          <div className="min-w-0">
            <h2 className="truncate text-[15px] font-bold text-ink">{title}</h2>
            {description && <p className="mt-1 max-w-[100ch] text-xs leading-relaxed text-dim">{description}</p>}
          </div>
          <button type="button" onClick={onClose} disabled={busy} className="btn btn-quiet btn-icon" aria-label="关闭">
            <X className="h-4 w-4" />
          </button>
        </header>
        <div className="min-h-0 flex-1 overflow-y-auto">{children}</div>
        <footer className="flex shrink-0 flex-wrap items-center justify-end gap-2 border-t border-line bg-ground px-5 py-3">
          {footer}
        </footer>
      </div>
    </div>
  )
}
