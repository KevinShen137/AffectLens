import React, { useRef } from 'react'
import { Maximize2, Minimize2 } from 'lucide-react'

export interface WindowRect {
  x: number
  y: number
  w: number
  h: number
  z: number
  maximized?: boolean
}

/** Titlebar (34) + playback bar (46) + borders (2). Both bars have fixed heights so video rects stay exact. */
export const VIDEO_CHROME_H = 82

/** Outer window height that leaves a frame of exactly `aspect` inside, so no black bars appear. */
export const videoWindowHeight = (outerW: number, aspect: number) =>
  Math.round((outerW - 2) / aspect + VIDEO_CHROME_H)

interface Props {
  title: string
  subtitle?: string
  rect: WindowRect
  aspectRatio?: number | null // If set, bottom-right resize scales proportionally (zero black bars!)
  minW?: number
  minH?: number
  onFocus: () => void
  onChange: (next: WindowRect) => void
  children: React.ReactNode
}

/**
 * Desktop-style freely draggable & resizable studio window.
 * Supports dragging the titlebar to move, dragging right/bottom/corner edges
 * to resize (with optional proportional aspect-ratio lock for video windows),
 * click-to-front z-ordering, and maximize/restore toggle.
 */
export const StudioWindow: React.FC<Props> = ({
  title,
  subtitle,
  rect,
  aspectRatio = null,
  minW = 260,
  minH = 220,
  onFocus,
  onChange,
  children,
}) => {
  const prevRectRef = useRef<WindowRect | null>(null)
  const windowRef = useRef<HTMLDivElement>(null)

  const startDrag = (e: React.PointerEvent) => {
    if (rect.maximized) return
    if ((e.target as HTMLElement).closest('button')) return
    e.preventDefault()
    onFocus()
    const startX = e.clientX
    const startY = e.clientY
    const origX = rect.x
    const origY = rect.y
    // Use the outer window's offsetParent (the free-canvas container), NOT the titlebar's offsetParent!
    const canvas = windowRef.current?.offsetParent as HTMLElement | null
    const maxX = Math.max(origX, (canvas?.clientWidth || window.innerWidth) - Math.min(180, rect.w))
    // Never clamp Y to the shrinking canvas height: allow dragging freely downward so the canvas expands smoothly!
    const maxY = Math.max(4000, origY + 1600)

    const onMove = (ev: PointerEvent) => {
      onChange({
        ...rect,
        x: Math.round(Math.min(maxX, Math.max(0, origX + (ev.clientX - startX)))),
        y: Math.round(Math.min(maxY, Math.max(0, origY + (ev.clientY - startY)))),
      })
    }
    const onUp = () => {
      window.removeEventListener('pointermove', onMove)
      window.removeEventListener('pointerup', onUp)
      window.removeEventListener('pointercancel', onUp)
    }
    window.addEventListener('pointermove', onMove)
    window.addEventListener('pointerup', onUp)
    window.addEventListener('pointercancel', onUp)
  }

  const startResize = (dir: 'e' | 's' | 'se', e: React.PointerEvent) => {
    if (rect.maximized) return
    e.preventDefault()
    e.stopPropagation()
    onFocus()
    const startX = e.clientX
    const startY = e.clientY
    const origW = rect.w
    const origH = rect.h
    // The width floor also has to satisfy minH, otherwise clamping height would break the ratio.
    const floorW = aspectRatio
      ? Math.max(minW, Math.ceil((minH - VIDEO_CHROME_H) * aspectRatio + 2))
      : minW

    const onMove = (ev: PointerEvent) => {
      const dx = ev.clientX - startX
      const dy = ev.clientY - startY
      let nextW = origW
      let nextH = origH

      if (aspectRatio) {
        // Strictly proportional scaling so video NEVER gets black bars!
        nextW =
          dir === 's'
            ? Math.max(floorW, Math.round((origH + dy - VIDEO_CHROME_H) * aspectRatio + 2))
            : Math.max(floorW, origW + dx)
        nextH = videoWindowHeight(nextW, aspectRatio)
      } else {
        if (dir === 'e' || dir === 'se') nextW = Math.max(minW, origW + dx)
        if (dir === 's' || dir === 'se') nextH = Math.max(minH, origH + dy)
      }
      onChange({ ...rect, w: Math.round(nextW), h: Math.round(nextH) })
    }
    const onUp = () => {
      window.removeEventListener('pointermove', onMove)
      window.removeEventListener('pointerup', onUp)
      window.removeEventListener('pointercancel', onUp)
    }
    window.addEventListener('pointermove', onMove)
    window.addEventListener('pointerup', onUp)
    window.addEventListener('pointercancel', onUp)
  }

  const toggleMaximize = () => {
    onFocus()
    if (rect.maximized && prevRectRef.current) {
      onChange({ ...prevRectRef.current, z: rect.z + 1, maximized: false })
    } else {
      prevRectRef.current = rect
      const maxW = Math.max(640, window.innerWidth - 56)
      const canvasTop = (windowRef.current?.offsetParent?.getBoundingClientRect().top ?? 123) + window.scrollY
      const maxH = Math.max(420, window.innerHeight - canvasTop - 24)
      const w = aspectRatio
        ? Math.min(maxW, Math.floor((maxH - VIDEO_CHROME_H) * aspectRatio + 2))
        : maxW
      onChange({
        x: 12,
        y: 12,
        w,
        h: aspectRatio ? videoWindowHeight(w, aspectRatio) : maxH,
        z: rect.z + 1,
        maximized: true,
      })
    }
  }

  return (
    <div
      ref={windowRef}
      onMouseDown={onFocus}
      style={{
        left: rect.x,
        top: rect.y,
        width: rect.w,
        height: rect.h,
        zIndex: rect.z,
      }}
      className="absolute flex flex-col overflow-hidden rounded-ctl border border-line-2 bg-panel shadow-xl shadow-black/50"
    >
      <div
        onPointerDown={startDrag}
        onDoubleClick={(e) => {
          if (!(e.target as HTMLElement).closest('button')) toggleMaximize()
        }}
        className={`flex h-[34px] shrink-0 touch-none items-center justify-between gap-2 border-b border-line bg-raised pr-1 pl-3 select-none ${
          rect.maximized ? '' : 'cursor-move'
        }`}
      >
        <div className="flex min-w-0 items-baseline gap-3">
          <span className="truncate text-xs font-bold text-ink">{title}</span>
          {subtitle && <span className="num shrink-0 text-2xs text-dim">{subtitle}</span>}
        </div>
        <button
          type="button"
          onClick={toggleMaximize}
          className="btn btn-quiet btn-icon"
          title={rect.maximized ? '还原窗口大小' : '放大窗口'}
          aria-label={rect.maximized ? '还原窗口大小' : '放大窗口'}
        >
          {rect.maximized ? <Minimize2 className="h-3.5 w-3.5" /> : <Maximize2 className="h-3.5 w-3.5" />}
        </button>
      </div>

      <div className="in-window min-h-0 flex-1 overflow-auto">{children}</div>

      {!rect.maximized && (
        <>
          <div
            onPointerDown={(e) => startResize('e', e)}
            className="absolute top-9 right-0 bottom-4 w-1.5 cursor-ew-resize touch-none hover:bg-act/50"
          />
          <div
            onPointerDown={(e) => startResize('s', e)}
            className="absolute right-4 bottom-0 left-3 h-1.5 cursor-ns-resize touch-none hover:bg-act/50"
          />
          <div
            onPointerDown={(e) => startResize('se', e)}
            title={aspectRatio ? '拖拽角落，等比缩放视频' : '拖拽角落，调整窗口大小'}
            className="absolute right-0 bottom-0 z-30 h-4 w-4 cursor-nwse-resize touch-none text-dim hover:text-act"
          >
            <svg viewBox="0 0 16 16" className="h-4 w-4">
              <path d="M14 5v9H5" stroke="currentColor" strokeWidth="2" fill="none" />
            </svg>
          </div>
        </>
      )}
    </div>
  )
}
