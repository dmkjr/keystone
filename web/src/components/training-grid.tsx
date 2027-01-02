import { useCallback, useEffect, useRef, useState, type ReactNode } from "react"
import { Check, Expand, ImageOff, X, ZoomIn, ZoomOut } from "lucide-react"
import { Dialog } from "radix-ui"
import { cn } from "cn"

import { Button } from "@/components/ui/button"
import { fmtShortDateTime } from "@/lib/format"
import { rangeOf, trainingRequest, type Photo, type PhotoPage } from "@/lib/training"

/** One review queue: loads pages, tracks the selection and drops photos once they are dealt with. */
export function usePhotos(token: string, query: string, onError: (message: string) => void, refreshKey = "") {
  const [state, setState] = useState<{ query: string; photos: Photo[]; total: number } | null>(null)
  const [selected, setSelected] = useState<Set<string>>(new Set())
  const [like, setLike] = useState<string[]>([])
  const [loading, setLoading] = useState(false)
  const request = useRef(0)
  const anchor = useRef<string | null>(null)

  const load = useCallback(
    async (offset: number, similar: string[]) => {
      const id = ++request.current
      setLoading(true)
      try {
        const page = await trainingRequest<PhotoPage>(
          token, `/photos?${query}&offset=${offset}${similar.length ? `&like=${similar.join(",")}` : ""}`,
        )
        if (id !== request.current) return
        setState((old) => {
          const kept = offset && old?.query === query ? old.photos : []
          const seen = new Set(kept.map((p) => p.id))
          return { query, total: page.total, photos: [...kept, ...page.photos.filter((p) => !seen.has(p.id))] }
        })
      } catch (error) {
        if (id === request.current) onError(error instanceof Error ? error.message : "Photos unavailable")
      } finally {
        if (id === request.current) setLoading(false)
      }
    },
    [token, query, onError],
  )

  useEffect(() => {
    const first = setTimeout(() => {
      setSelected(new Set())
      setLike([])
      anchor.current = null
      void load(0, [])
    }, 0)
    return () => clearTimeout(first)
  }, [load, refreshKey])

  // Hide the previous queue while another one loads.
  const photos = state?.query === query ? state.photos : null
  const toggle = (id: string, range: boolean) => {
    const ids = range ? rangeOf((photos ?? []).map((p) => p.id), anchor.current, id) : [id]
    setSelected((old) => {
      const next = new Set(old)
      const add = range || !old.has(id)
      for (const i of ids) if (add) next.add(i)
      else next.delete(i)
      return next
    })
    anchor.current = id
  }
  const scene = useCallback((id: string) => trainingRequest<{ scene: string | null }>(
    token, `/scene?${query}&id=${encodeURIComponent(id)}`,
  ), [token, query])
  return {
    scene,
    photos,
    total: photos ? state!.total : 0,
    loading,
    selected,
    similar: like.length > 0,
    toggle,
    clear: () => setSelected(new Set()),
    selectAll: () => setSelected(new Set((photos ?? []).map((p) => p.id))),
    more: () => load(photos?.length ?? 0, like),
    reload: () => load(0, like),
    findSimilar: () => {
      const ids = [...selected].slice(0, 20)
      setLike(ids)
      void load(0, ids)
    },
    resetOrder: () => {
      setLike([])
      void load(0, [])
    },
    remove: (ids: string[]) => {
      const gone = new Set(ids)
      const left = (photos ?? []).filter((p) => !gone.has(p.id))
      setState((old) => old && { ...old, photos: left, total: Math.max(0, old.total - ids.length) })
      setSelected(new Set())
      if (left.length < 12) void load(0, like.filter((i) => !gone.has(i)))
    },
  }
}
export type PhotoQueue = ReturnType<typeof usePhotos>

function PhotoPreview({ photo, scene, where, when }: {
  photo: Photo; scene: PhotoQueue["scene"]; where: string; when: string
}) {
  const [frame, setFrame] = useState<string | null>()
  const [crop, setCrop] = useState(false)
  const [zoom, setZoom] = useState(false)
  const viewport = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const view = viewport.current
    if (view && zoom) view.scrollTo((view.scrollWidth - view.clientWidth) / 2, (view.scrollHeight - view.clientHeight) / 2)
  }, [zoom])
  useEffect(() => {
    if (!photo.camera) return
    let active = true
    scene(photo.id).then(
      (result) => { if (active) setFrame(result.scene) },
      () => { if (active) setFrame(null) },
    )
    return () => { active = false }
  }, [photo.camera, photo.id, scene])
  const wide = frame && !crop
  return (
    <Dialog.Portal>
      <Dialog.Overlay className="fixed inset-0 z-50 bg-black/75" />
      <Dialog.Content onKeyDown={(event) => event.stopPropagation()} className="fixed top-1/2 left-1/2 z-50 flex h-[90dvh] w-[96vw] max-w-6xl -translate-1/2 flex-col overflow-hidden rounded-xl border bg-card shadow-xl">
        <div className="flex items-center gap-2 px-4 py-3">
          <div className="min-w-0 flex-1">
            <Dialog.Title className="truncate font-medium">{where}</Dialog.Title>
            <Dialog.Description className="text-xs text-muted-foreground">{when}</Dialog.Description>
          </div>
          <Button variant="outline" size="icon" aria-label={zoom ? "Fit photo" : "Zoom in"} onClick={() => { if (!frame) setCrop(true); setZoom(!zoom) }}>
            {zoom ? <ZoomOut /> : <ZoomIn />}
          </Button>
          <Dialog.Close asChild>
            <Button variant="outline" size="icon" aria-label="Close preview"><X /></Button>
          </Dialog.Close>
        </div>
        <div ref={viewport} key={wide ? "scene" : "crop"} className="min-h-0 flex-1 overflow-auto bg-black">
          <img src={wide ? frame : photo.photo} alt={wide ? "Full camera scene" : "Training photo"}
            className={zoom ? "h-[200%] w-[200%] max-w-none object-contain" : "size-full object-contain"} />
        </div>
        <div className="flex min-h-14 items-center justify-center gap-2 px-3 py-2 text-center text-sm">
          {frame ? (
            <>
              <Button size="sm" variant={crop ? "outline" : "default"} aria-pressed={!crop}
                onClick={() => { setCrop(false); setZoom(false) }}>Full scene</Button>
              <Button size="sm" variant={crop ? "default" : "outline"} aria-pressed={crop}
                onClick={() => { setCrop(true); setZoom(false) }}>Training photo</Button>
            </>
          ) : (
            <span role="status" className="text-muted-foreground">
              {!photo.camera ? "Uploaded photo" : frame === undefined ? "Loading full scene…" : "Full scene unavailable. Showing the saved photo."}
            </span>
          )}
        </div>
      </Dialog.Content>
    </Dialog.Portal>
  )
}

export function PhotoGrid({ queue, caption, cameraName, empty, narrow }: {
  queue: PhotoQueue
  caption: (photo: Photo) => ReactNode
  cameraName: (id: string) => string
  empty: ReactNode
  /** Beside another column. */
  narrow?: boolean
}) {
  const { photos } = queue
  const [preview, setPreview] = useState<string | null>(null)
  const columns = cn("grid grid-cols-2 gap-3 sm:grid-cols-3", narrow ? "xl:grid-cols-4" : "lg:grid-cols-5")
  if (!photos) {
    return (
      <div className={columns} aria-busy="true" aria-label="Loading photos">
        {Array.from({ length: 10 }, (_, i) => <div key={i} className="aspect-square animate-pulse rounded-lg bg-muted motion-reduce:animate-none" />)}
      </div>
    )
  }
  if (!photos.length) return <>{empty}</>
  return (
    <>
      <ul className={columns}>
        {photos.map((photo) => {
          const on = queue.selected.has(photo.id)
          const when = fmtShortDateTime(photo.captured)
          const where = photo.camera ? cameraName(photo.camera) : "Uploaded"
          return (
            <li key={photo.id} className="relative">
              <button
                type="button"
                aria-pressed={on}
                aria-label={`Photo from ${where}, ${when}`}
                onClick={(event) => queue.toggle(photo.id, event.shiftKey)}
                className={cn(
                  "group block w-full overflow-hidden rounded-lg border bg-card text-left outline-none select-none focus-visible:ring-3 focus-visible:ring-ring/50",
                  on ? "border-info ring-2 ring-info" : "hover:border-border-strong",
                )}
              >
                <span className="relative block aspect-square bg-muted">
                  {photo.photo
                    ? <img src={photo.photo} alt="" draggable={false} className="size-full object-contain" />
                    : <ImageOff className="absolute inset-0 m-auto size-5 text-muted-foreground" />}
                  <span
                    aria-hidden="true"
                    className={cn(
                      "absolute top-2 right-2 grid size-5 place-items-center rounded-full border",
                      on ? "border-info bg-info text-background" : "bg-background/80 opacity-0 group-hover:opacity-100 group-focus-visible:opacity-100",
                    )}
                  >
                    {on && <Check className="size-3.5" strokeWidth={3} />}
                  </span>
                </span>
                <span className="block space-y-1 px-2.5 py-2">
                  {caption(photo)}
                  <span className="block text-xs text-muted-foreground">
                    <span className="block truncate">{where}</span>
                    <span className="block truncate tabular">{when}</span>
                  </span>
                </span>
              </button>
              <Dialog.Root open={preview === photo.id} onOpenChange={(open) => setPreview(open ? photo.id : null)}>
                <Dialog.Trigger asChild>
                  <button type="button" title="Enlarge photo" aria-label={`Enlarge photo from ${where}, ${when}`}
                    className="absolute top-2 left-2 grid size-8 place-items-center rounded-full bg-black/65 text-white hover:bg-black/90 focus-visible:ring-2 focus-visible:ring-ring">
                    <Expand className="size-4" />
                  </button>
                </Dialog.Trigger>
                {preview === photo.id && <PhotoPreview photo={photo} scene={queue.scene} where={where} when={when} />}
              </Dialog.Root>
            </li>
          )
        })}
      </ul>
      {photos.length < queue.total && (
        <div className="mt-4 flex justify-center">
          <Button variant="outline" disabled={queue.loading} onClick={() => void queue.more()}>
            {queue.loading ? "Loading…" : `Show more (${queue.total - photos.length} left)`}
          </Button>
        </div>
      )}
    </>
  )
}

/** Stays at the bottom of the screen while photos are selected. */
export function SelectionBar({ queue, children, similar = true }: { queue: PhotoQueue; children: ReactNode; similar?: boolean }) {
  const count = queue.selected.size
  if (!count) return null
  return (
    <div role="region" aria-label="Selected photos" className="sticky bottom-3 z-30 mt-4 flex max-h-[65svh] flex-wrap overflow-y-auto items-center gap-2 rounded-xl border border-border-strong bg-popover p-2.5 shadow-lg">
      <span className="px-1 text-sm font-medium tabular" aria-live="polite">{count} selected</span>
      {children}
      <span className="ml-auto flex gap-1">
        {similar && <Button size="sm" variant="ghost" onClick={queue.findSimilar}>Find similar</Button>}
        <Button size="sm" variant="ghost" onClick={queue.clear}>Clear</Button>
      </span>
    </div>
  )
}

/** Tabs are links, so each one has an address and Back returns to the previous one. */
export function Tabs({ label, value, href, tabs }: {
  label: string
  value: string
  href: (id: string) => string
  tabs: { id: string; label: string; count?: number }[]
}) {
  return (
    <nav aria-label={label} className="flex flex-wrap gap-1 border-b">
      {tabs.map((tab) => (
        <a
          key={tab.id}
          href={href(tab.id)}
          aria-current={value === tab.id ? "page" : undefined}
          className={cn(
            "-mb-px flex shrink-0 items-center gap-1.5 border-b-2 px-3 py-2 text-sm font-medium outline-none focus-visible:ring-3 focus-visible:ring-ring/50",
            value === tab.id ? "border-foreground" : "border-transparent text-muted-foreground hover:text-foreground",
          )}
        >
          {tab.label}
          {tab.count != null && <span className="font-mono text-[11px] font-normal text-muted-foreground tabular">{tab.count}</span>}
        </a>
      ))}
    </nav>
  )
}

export function UploadButton({ label, onFiles, disabled }: { label: string; onFiles: (files: File[]) => void; disabled?: boolean }) {
  const input = useRef<HTMLInputElement>(null)
  return (
    <>
      <input
        ref={input} type="file" multiple hidden accept="image/jpeg,image/png,image/webp"
        onChange={(event) => {
          onFiles([...(event.target.files ?? [])])
          event.target.value = ""
        }}
      />
      <Button size="sm" variant="outline" disabled={disabled} onClick={() => input.current?.click()}>{label}</Button>
    </>
  )
}
