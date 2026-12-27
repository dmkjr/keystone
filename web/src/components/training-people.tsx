import { useCallback, useEffect, useState, type FormEvent } from "react"
import { ChevronRight, UserRound } from "lucide-react"

import { PhotoGrid, SelectionBar, Tabs, UploadButton, usePhotos } from "@/components/training-grid"
import type { TrainingContext } from "@/components/training"
import { Button } from "@/components/ui/button"
import { Empty, EmptyDescription, EmptyHeader, EmptyTitle } from "@/components/ui/empty"
import { Input } from "@/components/ui/input"
import { byGuess, faceGuess, openRoute, percent, routeHref, trainingRequest, type PersonPhoto, type Photo } from "@/lib/training"

const GOOD_PHOTOS = 5
const reasons: Record<string, string> = {
  no_face: "No face found", multiple_faces: "More than one face", blurry: "Too blurry",
  small: "Face too small", low_score: "Face unclear", pending: "Checking",
}

function Lookalikes({ ctx }: { ctx: TrainingContext }) {
  const [choice, setChoice] = useState<{ from: string; to: string } | null>(null)
  const { alike } = ctx.overview.people
  if (!alike.length) return null
  return (
    <div className="mb-5 space-y-3">
      {alike.map(({ a, b }) => {
        const picked = choice && [a, b].includes(choice.from) && [a, b].includes(choice.to) ? choice : null
        return (
          <div key={`${a}/${b}`} className="rounded-xl border bg-warning-soft p-4">
            <p className="font-medium">{a} and {b} look like the same person</p>
            <p className="mt-1 max-w-prose text-sm text-muted-foreground">
              Keystone only names a face when one person clearly fits best. Two entries for one person can stop it from naming either.
            </p>
            <div className="mt-3 flex flex-wrap items-center gap-2">
              {picked ? (
                <>
                  <span className="text-sm">Move every photo of {picked.from} to {picked.to}?</span>
                  <Button size="sm" disabled={ctx.busy} onClick={async () => {
                    if (await ctx.act({ action: "mergePeople", person: picked.from, name: picked.to, confirm: true })) setChoice(null)
                  }}>Merge</Button>
                  <Button size="sm" variant="ghost" onClick={() => setChoice(null)}>Cancel</Button>
                </>
              ) : (
                <>
                  <Button size="sm" variant="outline" onClick={() => setChoice({ from: b, to: a })}>Merge as {a}</Button>
                  <Button size="sm" variant="outline" onClick={() => setChoice({ from: a, to: b })}>Merge as {b}</Button>
                </>
              )}
            </div>
          </div>
        )
      })}
    </div>
  )
}

const knownPeople = { page: "people", known: true } as const
const personRoute = (person: string) => ({ ...knownPeople, person })

function PersonDetail({ name, ctx }: { name: string; ctx: TrainingContext }) {
  const [photos, setPhotos] = useState<PersonPhoto[] | null>(null)
  const [draft, setDraft] = useState<string | null>(null)
  const [deleting, setDeleting] = useState(false)
  const [uploading, setUploading] = useState(false)
  const { token, setError, act } = ctx
  const load = useCallback(async () => {
    try {
      setPhotos((await trainingRequest<{ photos: PersonPhoto[] }>(token, `/photos?person=${encodeURIComponent(name)}`)).photos)
    } catch (error) {
      setError(error instanceof Error ? error.message : "Photos unavailable")
    }
  }, [token, name, setError])
  const gone = () => openRoute(knownPeople, { replace: true })
  useEffect(() => {
    window.scrollTo(0, 0)
  }, [])
  useEffect(() => {
    const first = setTimeout(() => void load(), 0)
    return () => clearTimeout(first)
  }, [load])

  async function upload(files: File[]) {
    setUploading(true)
    for (const file of files) {
      try {
        await trainingRequest(token, `/photos?person=${encodeURIComponent(name)}`, file)
      } catch (error) {
        setError(`${file.name}: ${error instanceof Error ? error.message : "upload failed"}`)
      }
    }
    setUploading(false)
    await ctx.refresh()
    void load()
  }
  async function rename(event: FormEvent) {
    event.preventDefault()
    const next = draft?.trim().replace(/\s+/g, " ")
    if (!next) return
    if (ctx.overview.people.people.some((p) => p.name !== name && p.name.toLowerCase() === next.toLowerCase())) {
      setError(`${next} already exists. Use the merge option to combine two people.`)
      return
    }
    if (next === name || await act({ action: "mergePeople", person: name, name: next, confirm: true })) {
      setDraft(null)
      openRoute(personRoute(next), { replace: true })
    }
  }

  return (
    <div>
      <Button asChild size="sm" variant="ghost" className="-ml-2"><a href={routeHref(knownPeople)}>All people</a></Button>
      <div className="my-3 flex flex-wrap items-center gap-2">
        {draft === null ? <h2 className="mr-auto text-xl font-semibold tracking-tight">{name}</h2> : (
          <form className="mr-auto flex gap-1.5" onSubmit={(event) => void rename(event)}>
            <Input aria-label="Name" autoFocus maxLength={60} value={draft} onChange={(event) => setDraft(event.target.value)} />
            <Button type="submit" disabled={ctx.busy || !draft.trim()}>Save</Button>
            <Button type="button" variant="ghost" onClick={() => setDraft(null)}>Cancel</Button>
          </form>
        )}
        {deleting ? (
          <>
            <span className="text-sm">Delete {name} and every photo?</span>
            <Button size="sm" variant="destructive" disabled={ctx.busy} onClick={async () => {
              if (await act({ action: "deletePerson", person: name, confirm: true })) gone()
            }}>Delete</Button>
            <Button size="sm" variant="ghost" onClick={() => setDeleting(false)}>Keep</Button>
          </>
        ) : (
          <>
            <UploadButton label={uploading ? "Adding…" : "Add photos"} disabled={uploading} onFiles={(files) => void upload(files)} />
            {draft === null && <Button size="sm" variant="ghost" onClick={() => setDraft(name)}>Rename</Button>}
            <Button size="sm" variant="ghost" onClick={() => setDeleting(true)}>Delete</Button>
          </>
        )}
      </div>
      {photos === null ? <p className="text-sm text-muted-foreground" role="status">Loading photos…</p> : (
        <ul className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5">
          {photos.map((photo) => (
            <li key={photo.file} className="overflow-hidden rounded-lg border bg-card">
              <div className="aspect-square bg-muted">
                {photo.photo && <img src={photo.photo} alt={`Reference photo of ${name}`} className="size-full object-contain" />}
              </div>
              <div className="flex items-center justify-between gap-2 px-2.5 py-1.5 text-xs">
                <span className={photo.status === "ok" ? "text-muted-foreground" : "text-warning"}>
                  {photo.status === "ok" ? "In use" : reasons[photo.status] ?? "Unreadable"}
                </span>
                <Button size="xs" variant="ghost" disabled={ctx.busy} onClick={async () => {
                  if (!await act({ action: "deletePersonPhoto", person: name, file: photo.file })) return
                  if (photos.length === 1) gone()
                  else void load()
                }}>Remove</Button>
              </div>
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}

export function TrainingPeople({ ctx, known, person }: { ctx: TrainingContext; known: boolean; person?: string }) {
  const [name, setName] = useState("")
  const [note, setNote] = useState<string | null>(null)
  const { overview, act } = ctx
  const queue = usePhotos(ctx.token, "", ctx.setError)
  const { people, ready } = overview.people

  async function save(target: string, ids: string[]) {
    const done = await act({ action: "nameFaces", name: target, ids })
    if (!done) return false
    const { added = 0, refused = 0 } = done.result ?? {}
    setNote(
      `${added} ${added === 1 ? "photo" : "photos"} added to ${target}.` +
      (refused ? ` ${refused} ${refused === 1 ? "was" : "were"} not clear enough to learn from and ${refused === 1 ? "was" : "were"} set aside.` : ""),
    )
    queue.remove(ids)
    return true
  }
  const guesses = byGuess(queue.photos ?? [], queue.selected, (photo) => faceGuess(photo)?.name)
  async function agree() {
    for (const [target, ids] of guesses) if (!await save(target, ids)) break
  }
  function caption(photo: Photo) {
    const guess = faceGuess(photo)
    if (!guess) return <span className="block text-xs font-medium text-muted-foreground">Unknown</span>
    return (
      <span className="block truncate text-xs font-medium">
        {guess.sure ? guess.name : `Maybe ${guess.name}`}{" "}
        <span className="font-mono font-normal text-muted-foreground tabular">{percent(guess.score)}</span>
      </span>
    )
  }

  if (!ready) {
    return (
      <>
        <h1 className="mb-5 text-2xl font-semibold tracking-[-0.035em]">People</h1>
        <Empty className="border bg-card">
          <EmptyHeader>
            <EmptyTitle>Face recognition is off</EmptyTitle>
            <EmptyDescription>Turn on face recognition in <a href="#settings/faces">Settings</a> to teach Keystone people.</EmptyDescription>
          </EmptyHeader>
        </Empty>
      </>
    )
  }
  return (
    <div className="min-w-0">
      <h1 className="text-2xl font-semibold tracking-[-0.035em]">People</h1>
      <p className="mt-1 mb-5 max-w-prose text-sm text-muted-foreground">
        Name the faces your cameras saw. New photos work right away, with no training step. Names appear in event descriptions.
      </p>
      <Lookalikes ctx={ctx} />
      <Tabs label="People" value={known ? "known" : "faces"} href={(id) => routeHref({ page: "people", known: id === "known" })} tabs={[
        { id: "faces", label: "Faces to name", count: overview.faces },
        { id: "known", label: "Known people", count: people.length },
      ]} />
      {!known ? (
        <>
          <div className="my-3 flex min-h-8 flex-wrap items-center gap-2 text-sm text-muted-foreground">
            <span role="status">{note ?? "Pick faces of one person, then say who it is. Find similar brings the rest forward."}</span>
            {queue.similar && <Button size="sm" variant="outline" className="ml-auto" onClick={queue.resetOrder}>Stop sorting by similarity</Button>}
          </div>
          <PhotoGrid queue={queue} caption={caption} cameraName={ctx.cameraName} empty={
            <Empty className="border bg-card">
              <EmptyHeader>
                <EmptyTitle>No faces to name</EmptyTitle>
                <EmptyDescription>
                  Clear faces from new events appear here. To start now, open Known people and add photos.
                </EmptyDescription>
              </EmptyHeader>
            </Empty>
          } />
          <SelectionBar queue={queue}>
            <form className="flex gap-1.5" onSubmit={async (event) => {
              event.preventDefault()
              if (await save(name.trim(), [...queue.selected])) setName("")
            }}>
              <Input list="known-people" aria-label="Who is this?" placeholder="Who is this?" maxLength={60} value={name}
                onChange={(event) => setName(event.target.value)} className="h-7 w-44" />
              <datalist id="known-people">{people.map((p) => <option key={p.name} value={p.name} />)}</datalist>
              <Button type="submit" size="sm" disabled={ctx.busy || !name.trim()}>Save name</Button>
            </form>
            {guesses.size > 0 && <Button size="sm" variant="outline" disabled={ctx.busy} onClick={() => void agree()}>Guesses are right</Button>}
            <Button size="sm" variant="ghost" disabled={ctx.busy} onClick={async () => {
              const ids = [...queue.selected]
              if (await act({ action: "dismissFaces", ids })) queue.remove(ids)
            }}>Dismiss</Button>
          </SelectionBar>
        </>
      ) : person ? (
        <div className="mt-4"><PersonDetail key={person} name={person} ctx={ctx} /></div>
      ) : (
        <div className="mt-4 space-y-4">
          <form className="flex flex-wrap items-center gap-2" onSubmit={(event) => {
            event.preventDefault()
            if (name.trim()) openRoute(personRoute(name.trim()))
            setName("")
          }}>
            <Input aria-label="New person's name" placeholder="New person’s name" maxLength={60} value={name}
              onChange={(event) => setName(event.target.value)} className="w-56" />
            <Button type="submit" variant="outline" disabled={!name.trim()}>Add person</Button>
          </form>
          {people.length > 0 && (
            <ul className="divide-y overflow-hidden rounded-lg border bg-card">
              {people.map((p) => (
                <li key={p.name}>
                  <a href={routeHref(personRoute(p.name))}
                    className="flex w-full items-center gap-3 px-4 py-3 text-left outline-none hover:bg-muted focus-visible:bg-muted focus-visible:ring-3 focus-visible:ring-ring/50 focus-visible:ring-inset">
                    <UserRound className="size-4 shrink-0 text-muted-foreground" strokeWidth={1.75} />
                    <span className="min-w-0 flex-1">
                      <span className="block truncate text-sm font-medium">{p.name}</span>
                      <span className="block text-xs text-muted-foreground tabular">
                        {p.photos} {p.photos === 1 ? "photo" : "photos"} in use{p.unusable > 0 && `, ${p.unusable} unusable`}
                      </span>
                    </span>
                    {p.photos < GOOD_PHOTOS && (
                      <span className="text-xs text-warning">Add {GOOD_PHOTOS - p.photos} more for reliable matches</span>
                    )}
                    <ChevronRight className="size-4 shrink-0 text-muted-foreground" />
                  </a>
                </li>
              ))}
            </ul>
          )}
        </div>
      )}
    </div>
  )
}
