import { useCallback, useEffect, useMemo, useState, type FormEvent } from "react"
import { cn } from "cn"

import { PhotoGrid, SelectionBar, Tabs, UploadButton, usePhotos } from "@/components/training-grid"
import type { TrainingContext } from "@/components/training"
import { SoftBadge } from "@/components/status"
import { Button } from "@/components/ui/button"
import { Empty, EmptyDescription, EmptyHeader, EmptyTitle } from "@/components/ui/empty"
import { Switch } from "@/components/ui/switch"
import { Input } from "@/components/ui/input"
import { fmtShortDateTime } from "@/lib/format"
import {
  activeVersion,
  blockers,
  byGuess,
  changedSinceTraining,
  classGuess,
  kinds,
  openRoute,
  percent,
  pointAt,
  routeHref,
  shortfall,
  trainingRequest,
  type Mode,
  type Model,
  type Photo,
  type Version,
} from "@/lib/training"

const modes: { id: Mode; label: string; help: string }[] = [
  { id: "off", label: "Off", help: "New events are not checked." },
  { id: "trial", label: "Trial", help: "Guesses appear here for review. Protect sees nothing." },
  { id: "live", label: "Live", help: "Recognized names are added to event descriptions in Protect and to notifications." },
]
const sorts = { recent: "Newest first", unsure: "Most useful to label first", sure: "Surest guesses first" }

function ModeSwitch({ model, ctx }: { model: Model; ctx: TrainingContext }) {
  const active = modes.find((m) => m.id === model.mode)!
  return (
    <div className="sm:text-right">
      <div role="group" aria-label="Model mode" className="inline-flex rounded-lg border bg-muted p-0.5">
        {modes.map((mode) => (
          <button
            key={mode.id} type="button" aria-pressed={model.mode === mode.id}
            disabled={ctx.busy || (mode.id === "live" && !model.version)}
            onClick={() => void ctx.act({ action: "mode", model: model.id, mode: mode.id })}
            className={cn(
              "h-7 rounded-md px-3 text-sm font-medium outline-none focus-visible:ring-3 focus-visible:ring-ring/50 disabled:opacity-50",
              model.mode === mode.id ? "bg-card shadow-sm" : "text-muted-foreground hover:text-foreground",
            )}
          >
            {mode.label}
          </button>
        ))}
      </div>
      <p className="mt-1.5 max-w-80 text-xs text-muted-foreground sm:ml-auto">
        {model.version ? active.help : "Train this model to turn it on."}
      </p>
    </div>
  )
}

function Results({ model, version, ctx, onReviewMistakes }: {
  model: Model
  version: Version
  ctx: TrainingContext
  onReviewMistakes: () => void
}) {
  const [draft, setDraft] = useState<number | null>(null)
  const saved = model.threshold ?? version.report.threshold
  const threshold = draft ?? saved
  const point = pointAt(version, threshold)
  const subjects = point.classes.filter((c) => !model.classes.find((k) => k.id === c.id)?.other).reduce((n, c) => n + c.total, 0)
  const others = version.report.images - subjects
  const strangers = others - point.quiet
  const commit = async () => {
    if (draft !== null && draft !== saved) await ctx.act({ action: "threshold", model: model.id, threshold: draft })
    setDraft(null)
  }
  return (
    <div className="space-y-4">
      <div>
        <p className="text-lg font-semibold tracking-tight tabular">
          Named {point.right} of {subjects} correctly
        </p>
        <p className="mt-0.5 text-sm text-muted-foreground tabular">
          {point.wrong === 0 ? "No wrong names" : `${point.wrong} wrong ${point.wrong === 1 ? "name" : "names"}`}
          {strangers > 0 && (strangers === point.wrong ? " on something else" : `, ${strangers} of them on something else`)}. Tested on photos held back from training.
        </p>
      </div>
      <div>
        <label htmlFor="threshold" className="text-sm font-medium">How sure before it names something</label>
        <input
          id="threshold" type="range" min={0.5} max={0.95} step={0.05} value={threshold} disabled={ctx.busy}
          aria-valuetext={`${Math.round(threshold * 100)} percent sure`}
          onChange={(event) => setDraft(Number(event.target.value))}
          onPointerUp={() => void commit()} onKeyUp={() => void commit()} onBlur={() => void commit()}
          className="mt-2 block w-full accent-info"
        />
        <div className="flex justify-between text-xs text-muted-foreground">
          <span>Names more</span><span className="font-mono tabular">{Math.round(threshold * 100)}%</span><span>Fewer mistakes</span>
        </div>
      </div>
      <table className="w-full text-sm">
        <thead className="text-left text-xs text-muted-foreground">
          <tr><th className="pb-1 font-medium">Name</th><th className="pb-1 text-right font-medium">Right</th><th className="pb-1 text-right font-medium">Wrong</th></tr>
        </thead>
        <tbody>
          {point.classes.map((c) => (
            <tr key={c.id} className="border-t">
              <td className="max-w-40 truncate py-1.5">{model.classes.find((k) => k.id === c.id)?.name ?? "Removed"}</td>
              <td className="py-1.5 text-right tabular">{c.right} of {c.total}</td>
              <td className={cn("py-1.5 text-right tabular", c.wrong > 0 && "font-medium text-warning")}>{c.wrong}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {version.report.mistakes.length > 0 && (
        <Button size="sm" variant="outline" onClick={onReviewMistakes}>Check the photos it got wrong</Button>
      )}
      {model.versions.length > 1 && (
        <details className="text-sm">
          <summary className="cursor-pointer font-medium">Earlier versions</summary>
          <ul className="mt-2 divide-y">
            {model.versions.map((v) => {
              const p = pointAt(v, null)
              return (
                <li key={v.id} className="flex items-center gap-2 py-1.5">
                  <span className="min-w-0 flex-1 tabular">
                    {fmtShortDateTime(v.created * 1000)}
                    <span className="block text-xs text-muted-foreground">{v.report.images} photos, {p.right} right, {p.wrong} wrong</span>
                  </span>
                  {v.id === model.version
                    ? <SoftBadge tone="info">In use</SoftBadge>
                    : <Button size="xs" variant="outline" disabled={ctx.busy || v.encoder !== ctx.overview.encoder}
                        onClick={() => void ctx.act({ action: "version", model: model.id, version: v.id })}>Use</Button>}
                </li>
              )
            })}
          </ul>
        </details>
      )}
    </div>
  )
}

type ModelProps = { model: Model; ctx: TrainingContext }

function AddLabel({ model, ctx }: ModelProps) {
  const [adding, setAdding] = useState(false)
  const [name, setName] = useState("")
  async function add(event: FormEvent) {
    event.preventDefault()
    if (await ctx.act({ action: "addClass", model: model.id, name })) {
      setName("")
      setAdding(false)
    }
  }

  if (model.classes.length > ctx.overview.maxClasses) return null
  if (!adding) return <Button size="sm" variant="outline" onClick={() => setAdding(true)}>+ Add label</Button>
  return (
    <form onSubmit={(event) => void add(event)} className="flex max-w-full items-center gap-1.5">
      <Input aria-label="New label" placeholder="New label" className="min-w-0 w-36" autoFocus maxLength={60}
        value={name} onChange={(event) => setName(event.target.value)} />
      <Button type="submit" size="sm" disabled={ctx.busy || !name.trim()}>Add</Button>
      <Button type="button" size="sm" variant="ghost" onClick={() => setAdding(false)}>Cancel</Button>
    </form>
  )
}

function LinkPhotos({ model, ctx, ids }: ModelProps & { ids: string[] }) {
  const [open, setOpen] = useState(false)
  const [target, setTarget] = useState("")
  const [label, setLabel] = useState("")
  const [saved, setSaved] = useState("")
  if (!open) return (
    <>
      <Button size="sm" variant="outline" onClick={() => setOpen(true)}>Link to model</Button>
      {saved && <span role="status" className="text-xs">{saved}</span>}
    </>
  )
  const models = ctx.overview.models.filter((m) => m.id !== model.id && m.site === model.site && m.kind === model.kind)
  const destination = models.find((m) => m.id === target)
  const choice = destination?.classes.find((c) => c.id === label)

  async function link() {
    if (!destination || !choice) return
    if (await ctx.act({ action: "link", source: model.id, model: destination.id, class: choice.id, ids })) {
      setSaved(`Linked ${ids.length} to ${destination.name} as ${choice.name}.`)
      setOpen(false)
    }
  }

  return (
    <div className="flex basis-full flex-wrap items-center gap-2 border-t pt-2 text-sm">
      {models.length === 0 ? (
        <span>Create another {kinds[model.kind].one} model at this site to share these photos.</span>
      ) : (
        <>
          <span className="basis-full text-xs text-muted-foreground">Keep these photos here and label them in another model of the same type at this site.</span>
          <select className="h-8 max-w-full rounded-lg border bg-background px-2" aria-label="Destination model"
            value={target} onChange={(event) => { setTarget(event.target.value); setLabel("") }}>
            <option value="">Choose model</option>
            {models.map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
          </select>
          <select className="h-8 max-w-full rounded-lg border bg-background px-2" aria-label="Destination label"
            disabled={!destination} value={label} onChange={(event) => setLabel(event.target.value)}>
            <option value="">Choose label</option>
            {destination?.classes.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
          </select>
          <Button size="sm" disabled={!choice || ctx.busy} onClick={() => void link()}>Link photos</Button>
        </>
      )}
      <Button size="sm" variant="ghost" onClick={() => setOpen(false)}>Cancel</Button>
    </div>
  )
}

function TrainPanel({ model, ctx, onReviewMistakes }: { model: Model; ctx: TrainingContext; onReviewMistakes: () => void }) {
  const [editing, setEditing] = useState<{ id: string; name: string } | null>(null)
  const [removing, setRemoving] = useState<string | null>(null)
  const { overview } = ctx
  const version = activeVersion(model)
  const blocked = blockers(model, overview)
  const training = overview.training === model.id || ctx.pending === "train"
  const stale = version && version.encoder !== overview.encoder
  const changed = changedSinceTraining(model) || model.pendingTraining

  function trainingStatus() {
    if (model.trainFailed) return "Automatic training failed. Try training manually."
    if (blocked.length) return `Waiting for ${blocked.map((c) => c.name).join(", ")}.`
    if (training) return "Checking your photos."
    if (model.autoTrain && model.pendingTraining && model.mode !== "off") return "Training will start shortly."
    if (stale) return "The image model changed, so this model is paused. Train again to resume it."
    if (version && changed) return "You have changed photos since the last training."
    return version ? "Up to date with your photos." : "Takes a few seconds and runs on this Keystone."
  }

  async function rename(event: FormEvent) {
    event.preventDefault()
    if (editing && await ctx.act({ action: "renameClass", model: model.id, class: editing.id, name: editing.name })) setEditing(null)
  }

  return (
    <aside className="space-y-5 rounded-xl border bg-card p-4 lg:sticky lg:top-20 lg:max-h-[calc(100svh-6rem)] lg:overflow-y-auto">
      <section aria-label="Names">
        <h3 className="font-semibold">Names it learns</h3>
        <ul className="mt-2 space-y-3">
          {model.classes.map((c) => {
            const missing = shortfall(c, overview)
            const optional = c.other && !blocked.includes(c)
            return (
              <li key={c.id} className="text-sm">
                {editing?.id === c.id ? (
                  <form onSubmit={(event) => void rename(event)} className="flex gap-1.5">
                    <Input aria-label="Name" autoFocus maxLength={60} value={editing.name}
                      onChange={(event) => setEditing({ id: c.id, name: event.target.value })} />
                    <Button type="submit" size="sm" disabled={ctx.busy || !editing.name.trim()}>Save</Button>
                    <Button type="button" size="sm" variant="ghost" onClick={() => setEditing(null)}>Cancel</Button>
                  </form>
                ) : (
                  <div className="flex items-baseline justify-between gap-2">
                    <span className="min-w-0 truncate font-medium" title={c.name}>{c.name}</span>
                    <span className="shrink-0 text-xs text-muted-foreground tabular">{c.photos} {c.photos === 1 ? "photo" : "photos"}</span>
                  </div>
                )}
                <div className="mt-1.5 h-1 overflow-hidden rounded-full bg-muted" aria-hidden="true">
                  <div className={cn("h-full rounded-full", missing ? "bg-warning" : "bg-success")}
                    style={{ width: `${Math.min(100, 100 * Math.min(c.photos / overview.minPhotos, c.moments / overview.minMoments))}%` }} />
                </div>
                <div className="mt-1 flex min-h-5 items-center justify-between gap-2 text-xs text-muted-foreground">
                  <span>{!missing ? "Ready" : optional ? "Optional, but reduces wrong names" : `Needs ${missing}`}</span>
                  {!c.other && editing?.id !== c.id && (removing === c.id ? (
                    <span className="flex gap-1">
                      <Button size="xs" variant="destructive" disabled={ctx.busy}
                        onClick={async () => {
                          if (await ctx.act({ action: "deleteClass", model: model.id, class: c.id, confirm: true })) setRemoving(null)
                        }}>Remove label</Button>
                      <Button size="xs" variant="ghost" onClick={() => setRemoving(null)}>Keep</Button>
                    </span>
                  ) : (
                    <span className="flex">
                      <Button size="xs" variant="ghost" aria-label={`Rename ${c.name}`} onClick={() => setEditing({ id: c.id, name: c.name })}>Rename</Button>
                      {model.classes.length > 2 && (
                        <Button size="xs" variant="ghost" aria-label={`Remove ${c.name}`} onClick={() => setRemoving(c.id)}>Remove</Button>
                      )}
                    </span>
                  ))}
                </div>
              </li>
            )
          })}
        </ul>
      </section>
      <section aria-label="Training" className="border-t pt-4">
        <label className="mb-1 flex items-center justify-between gap-2 text-sm font-medium">
          Train automatically
          <Switch checked={model.autoTrain} disabled={ctx.busy}
            onCheckedChange={(enabled) => void ctx.act({ action: "autoTrain", model: model.id, enabled })} />
        </label>
        <p className="mb-3 text-xs text-muted-foreground">Uses your confirmed labels after you pause. Training pauses in Off mode.</p>
        <Button className="w-full" variant={version && !changed && !stale ? "outline" : "default"}
          disabled={ctx.busy || training || blocked.length > 0}
          onClick={() => void ctx.act({ action: "train", model: model.id }, "train")}>
          {training ? "Training…" : version ? "Train again" : "Train"}
        </Button>
        <p className="mt-2 text-xs text-muted-foreground">
          {trainingStatus()}
        </p>
      </section>
      {version && (
        <section aria-label="Results" className="border-t pt-4">
          <Results model={model} version={version} ctx={ctx} onReviewMistakes={onReviewMistakes} />
        </section>
      )}
    </aside>
  )
}

export function TrainingModel({ model, ctx, view: asked = "new" }: { model: Model; ctx: TrainingContext; view?: string }) {
  // A link can outlive the name it points to.
  const view = ["mistakes", "skipped"].includes(asked) || model.classes.some((c) => c.id === asked) ? asked : "new"
  const viewRoute = (id: string) => ({ page: "model", id: model.id, view: id === "new" ? undefined : id }) as const
  const [sort, setSort] = useState<keyof typeof sorts>(model.version ? "unsure" : "recent")
  const [undo, setUndo] = useState<{ ids: string[]; name: string } | null>(null)
  const [title, setTitle] = useState<string | null>(null)
  const [deleting, setDeleting] = useState(false)
  const [uploading, setUploading] = useState<string | null>(null)
  const [panel, setPanel] = useState(false)
  const [shown, setShown] = useState(view)
  if (shown !== view) {
    setShown(view)
    setUndo(null)
  }
  const { act, setError, token } = ctx
  const order = model.version ? sort : "recent"
  const [displayedVersion, setDisplayedVersion] = useState(model.version)
  const queue = usePhotos(token, `model=${model.id}&view=${view}&sort=${order}`, setError, displayedVersion ?? "")
  if (!queue.selected.size && displayedVersion !== model.version) setDisplayedVersion(model.version)
  const { selected, remove, reload } = queue
  const names = new Map(model.classes.map((c) => [c.id, c.name]))
  const viewed = model.classes.find((c) => c.id === view)

  const label = useCallback(async (ids: string[], cls: string | null, name: string) => {
    if (!ids.length) return
    if (await act({ action: "label", model: model.id, ids, class: cls })) {
      setUndo(cls === null ? null : { ids, name })
      remove(ids)
    }
  }, [act, model.id, remove])

  // Label buttons in order, each with its digit key. 0 is always "Something else".
  const choices = useMemo(() => {
    const named = model.classes.filter((c) => !c.other).map((c, i) => ({ ...c, key: i < 9 ? String(i + 1) : null }))
    return [...named, ...model.classes.filter((c) => c.other).map((c) => ({ ...c, key: "0" }))]
  }, [model.classes])
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.defaultPrevented || event.metaKey || event.ctrlKey || event.altKey || !selected.size || ctx.busy) return
      if (event.target instanceof HTMLElement && event.target.closest("input:not([type=range]), textarea, select")) return
      if (event.key === "Escape") return queue.clear()
      const cls = choices.find((c) => c.key === event.key)
      if (!cls) return
      event.preventDefault()
      void label([...selected], cls.id, cls.name)
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [selected, choices, label, ctx.busy, queue])

  const guesses = byGuess(view === "new" ? queue.photos ?? [] : [], selected, (photo) => classGuess(photo)?.class)
  async function agree() {
    const done: string[] = []
    for (const [cls, ids] of guesses) {
      if (!await act({ action: "label", model: model.id, ids, class: cls })) break
      done.push(...ids)
    }
    if (done.length) {
      setUndo({ ids: done, name: "their guessed names" })
      remove(done)
    }
  }

  async function upload(files: File[]) {
    if (!viewed) return
    let failed = 0
    for (const [i, file] of files.entries()) {
      setUploading(`Adding ${i + 1} of ${files.length}…`)
      try {
        await trainingRequest(token, `/photos?model=${model.id}&class=${viewed.id}`, file)
      } catch (error) {
        failed++
        setError(`${file.name}: ${error instanceof Error ? error.message : "upload failed"}`)
      }
    }
    setUploading(null)
    if (failed < files.length) {
      await ctx.refresh()
      void reload()
    }
  }

  function caption(photo: Photo) {
    const guess = photo.guess && "class" in photo.guess ? photo.guess : null
    const name = guess && names.get(guess.class)
    if (view === "mistakes") {
      return (
        <span className="block text-xs">
          <span className="block truncate font-medium">Labelled {names.get(photo.class ?? "")}</span>
          {guess && <span className="block truncate text-warning">Guessed {name}, {percent(guess.score)}</span>}
        </span>
      )
    }
    if (view !== "new" || !guess) return null
    return (
      <span className="block truncate text-xs font-medium">
        {guess.familiar ? <>{name} <span className="font-mono font-normal text-muted-foreground tabular">{percent(guess.score)}</span></> : "Unlike your photos"}
      </span>
    )
  }

  const version = activeVersion(model)
  return (
    <div className="min-w-0">
      <div className="mb-5 flex flex-wrap items-start justify-between gap-4">
        <div className="min-w-0">
          {title === null ? (
            <h1 className="truncate text-2xl font-semibold tracking-[-0.035em]">{model.name}</h1>
          ) : (
            <form className="flex gap-1.5" onSubmit={async (event) => {
              event.preventDefault()
              if (await act({ action: "rename", model: model.id, name: title })) setTitle(null)
            }}>
              <Input aria-label="Model name" autoFocus maxLength={60} value={title} onChange={(event) => setTitle(event.target.value)} />
              <Button type="submit" disabled={ctx.busy || !title.trim()}>Save</Button>
              <Button type="button" variant="ghost" onClick={() => setTitle(null)}>Cancel</Button>
            </form>
          )}
          <div className="mt-1 flex flex-wrap items-center gap-x-1 text-sm text-muted-foreground">
            <span className="mr-1">{kinds[model.kind].many}{model.site && ` at ${model.site}`}</span>
            {deleting ? (
              <>
                <span>Delete this model and its labels?</span>
                <Button size="xs" variant="destructive" disabled={ctx.busy} onClick={async () => {
                  if (await act({ action: "delete", model: model.id, confirm: true })) openRoute({ page: "home" }, { replace: true })
                }}>Delete</Button>
                <Button size="xs" variant="ghost" onClick={() => setDeleting(false)}>Keep</Button>
              </>
            ) : title === null && (
              <>
                <Button size="xs" variant="ghost" onClick={() => setTitle(model.name)}>Rename</Button>
                <Button size="xs" variant="ghost" onClick={() => setDeleting(true)}>Delete</Button>
              </>
            )}
          </div>
        </div>
        <div className="flex max-w-full flex-wrap items-start justify-end gap-3">
          <AddLabel model={model} ctx={ctx} />
          <ModeSwitch model={model} ctx={ctx} />
        </div>
      </div>

      <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_17rem]">
        <Button variant="outline" className="lg:hidden" aria-expanded={panel} onClick={() => setPanel(!panel)}>
          {panel ? "Back to photos" : "Names and training"}
        </Button>
        <div className={cn("min-w-0", panel && "max-lg:hidden")}>
          <Tabs
            label="Photos" value={view} href={(id) => routeHref(viewRoute(id))}
            tabs={[
              { id: "new", label: "To review", count: Math.max(0, model.waiting) },
              ...model.classes.map((c) => ({ id: c.id, label: c.name, count: c.photos })),
              ...(version?.report.mistakes.length ? [{ id: "mistakes", label: "Got wrong" }] : []),
              { id: "skipped", label: "Skipped" },
            ]}
          />
          <div className="my-3 flex min-h-8 flex-wrap items-center gap-2 text-sm text-muted-foreground">
            {undo ? (
              <span role="status">
                {undo.ids.length} {undo.ids.length === 1 ? "photo" : "photos"} saved as {undo.name}.
                <Button size="xs" variant="ghost" className="ml-1 text-foreground" disabled={ctx.busy} onClick={async () => {
                  if (await act({ action: "label", model: model.id, ids: undo.ids, class: null })) {
                    setUndo(null)
                    void reload()
                  }
                }}>Undo</Button>
              </span>
            ) : view === "new" ? <span>Pick photos of the same thing, then choose its name. Shift-click selects a range.</span>
              : view === "mistakes" ? <span>Fix any wrong label, or add more photos like these, then train again. Close calls below your setting are included.</span>
                : view === "skipped" ? <span>Skipped photos are not used for training.</span> : null}
            <span className="ml-auto flex flex-wrap items-center gap-2">
              {queue.similar && <Button size="sm" variant="outline" onClick={queue.resetOrder}>Stop sorting by similarity</Button>}
              {view === "new" && model.version && !queue.similar && (
                <select aria-label="Sort photos" value={sort} onChange={(event) => setSort(event.target.value as keyof typeof sorts)}
                  className="h-7 rounded-lg border bg-background px-2 text-sm text-foreground">
                  {Object.entries(sorts).map(([id, text]) => <option key={id} value={id}>{text}</option>)}
                </select>
              )}
              {view === "new" && Boolean(queue.photos?.length) && <Button size="sm" variant="ghost" onClick={queue.selectAll}>Select all shown</Button>}
              {viewed && <UploadButton label={uploading ?? "Add photos"} disabled={uploading !== null} onFiles={(files) => void upload(files)} />}
            </span>
          </div>
          <PhotoGrid
            narrow queue={queue} caption={caption} cameraName={ctx.cameraName}
            empty={
              <Empty className="border bg-card">
                <EmptyHeader>
                  <EmptyTitle>
                    {view === "new" ? "Nothing to review" : view === "mistakes" ? "No mistakes left to check" : viewed ? `No photos of ${viewed.name} yet` : "Nothing skipped"}
                  </EmptyTitle>
                  <EmptyDescription>
                    {view === "new"
                      ? `Keystone saves a photo when Protect sends an event with a ${kinds[model.kind].one}. To start now, open a name above and add your own photos.`
                      : viewed ? "Choose photos under To review, or add your own." : "Photos you skip appear here."}
                  </EmptyDescription>
                </EmptyHeader>
              </Empty>
            }
          />
          <SelectionBar queue={queue}>
            {guesses.size > 0 && <Button size="sm" disabled={ctx.busy} onClick={() => void agree()}>Guesses are right</Button>}
            {choices.filter((c) => c.id !== view).map((c) => (
              <Button key={c.id} size="sm" variant="outline" disabled={ctx.busy} className="max-w-52"
                onClick={() => void label([...selected], c.id, c.name)}>
                <span className="truncate">{c.name}</span>
                {c.key && <kbd className="hidden font-mono text-[11px] text-muted-foreground sm:inline">{c.key}</kbd>}
              </Button>
            ))}
            {view === "new"
              ? <Button size="sm" variant="ghost" disabled={ctx.busy} onClick={() => void label([...selected], "skip", "skipped")}>Skip</Button>
              : <Button size="sm" variant="ghost" disabled={ctx.busy} onClick={() => void label([...selected], null, "")}>Back to review</Button>}
            <AddLabel model={model} ctx={ctx} />
            <LinkPhotos model={model} ctx={ctx} ids={[...selected]} />
          </SelectionBar>
        </div>
        <div className={cn(!panel && "max-lg:hidden")}>
          <TrainPanel model={model} ctx={ctx} onReviewMistakes={() => { openRoute(viewRoute("mistakes")); setPanel(false) }} />
        </div>
      </div>
    </div>
  )
}
