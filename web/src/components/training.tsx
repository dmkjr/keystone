import { useCallback, useEffect, useRef, useState, type FormEvent } from "react"
import { Plus, UserRound } from "lucide-react"
import { cn } from "cn"

import { TrainingModel } from "@/components/training-model"
import { TrainingPeople } from "@/components/training-people"
import { StatusDot } from "@/components/status"
import { Button } from "@/components/ui/button"
import { Empty, EmptyDescription, EmptyHeader, EmptyTitle } from "@/components/ui/empty"
import { Input } from "@/components/ui/input"
import { kinds, openRoute, TrainingError, trainingRequest, type Kind, type Mode, type Overview, type TrainingRoute } from "@/lib/training"

const REFRESH_MS = 15_000
const modeTone: Record<Mode, "ok" | "info" | "off"> = { live: "ok", trial: "info", off: "off" }
const modeLabel: Record<Mode, string> = { live: "Live", trial: "Trial", off: "Off" }

export type TrainingContext = {
  token: string
  overview: Overview
  busy: boolean
  /** The slow action in progress, if any. */
  pending: string | null
  act: (data: Record<string, unknown>, pending?: string) => Promise<Overview | null>
  refresh: () => Promise<void>
  setError: (message: string) => void
  cameraName: (id: string) => string
}

function SignIn({ rejected, onToken }: { rejected: string | null; onToken: (token: string) => void }) {
  const [value, setValue] = useState("")
  return (
    <form
      className="mx-auto mt-10 max-w-sm space-y-3 rounded-xl border bg-card p-5"
      onSubmit={(event) => {
        event.preventDefault()
        onToken(value.trim())
      }}
    >
      <h1 className="text-xl font-semibold tracking-tight">Teach Keystone</h1>
      <p className="text-sm text-muted-foreground">
        Training shows photos of people and changes what Protect reports, so it needs the admin token (web.admin_token on the server).
      </p>
      <label className="grid gap-1.5 text-sm font-medium">
        Admin token
        <Input type="password" autoComplete="off" spellCheck={false} autoFocus value={value} onChange={(event) => setValue(event.target.value)} />
      </label>
      {rejected && <p role="alert" className="text-sm text-destructive">{rejected}</p>}
      <Button type="submit" disabled={!value.trim()}>Continue</Button>
    </form>
  )
}

function NewModel({ ctx }: { ctx: TrainingContext }) {
  const [name, setName] = useState("")
  const [kind, setKind] = useState<Kind>("vehicle")
  const [names, setNames] = useState<string[]>([""])
  const [site, setSite] = useState("")
  const filled = names.map((n) => n.trim()).filter(Boolean)

  async function create(event: FormEvent) {
    event.preventDefault()
    const done = await ctx.act({ action: "create", name, kind, classes: filled, site })
    if (done?.result?.id) openRoute({ page: "model", id: done.result.id }, { replace: true })
  }
  return (
    <form onSubmit={(event) => void create(event)} className="max-w-lg space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-[-0.035em]">New model</h1>
        <p className="mt-1 text-sm text-muted-foreground">
          A model tells apart things your cameras already detect, such as your trucks from everyone else’s.
          To recognize people by face, use <a className="underline underline-offset-4" href="#training/people">People</a>.
        </p>
      </div>
      <fieldset>
        <legend className="mb-2 text-sm font-medium">What does it look at?</legend>
        <div className="grid grid-cols-2 gap-2">
          {(Object.keys(kinds) as Kind[]).map((id) => (
            <label key={id} className={cn(
              "flex cursor-pointer items-center gap-2 rounded-lg border bg-card px-3 py-2.5 text-sm font-medium has-focus-visible:ring-3 has-focus-visible:ring-ring/50",
              kind === id && "border-info ring-1 ring-info",
            )}>
              <input type="radio" name="kind" value={id} checked={kind === id} onChange={() => setKind(id)} className="accent-info" />
              {kinds[id].many}
            </label>
          ))}
        </div>
      </fieldset>
      <label className="grid gap-1.5 text-sm font-medium">
        Model name
        <Input required maxLength={60} value={name} onChange={(event) => setName(event.target.value)} placeholder="Company trucks" />
      </label>
      <fieldset className="space-y-2">
        <legend className="mb-2 text-sm font-medium">Names to learn</legend>
        {names.map((value, i) => (
          <div key={i} className="flex gap-1.5">
            <Input aria-label={`Name ${i + 1}`} maxLength={60} value={value} placeholder={i === 0 ? kinds[kind].example : ""}
              onChange={(event) => setNames(names.map((n, j) => (j === i ? event.target.value : n)))} />
            {names.length > 1 && (
              <Button type="button" variant="ghost" aria-label={`Remove name ${i + 1}`} onClick={() => setNames(names.filter((_, j) => j !== i))}>Remove</Button>
            )}
          </div>
        ))}
        {names.length < ctx.overview.maxClasses && (
          <Button type="button" size="sm" variant="ghost" className="-ml-2" onClick={() => setNames([...names, ""])}>Add another name</Button>
        )}
        <p className="text-xs text-muted-foreground">“Something else” is added for you. Everything that is none of these goes there.</p>
      </fieldset>
      {ctx.overview.sites.length > 0 && (
        <label className="grid gap-1.5 text-sm font-medium">
          Site
          <select value={site} onChange={(event) => setSite(event.target.value)} className="h-8 rounded-lg border bg-background px-2 text-sm font-normal">
            <option value="">This console</option>
            {ctx.overview.sites.map((id) => <option key={id} value={id}>{id}</option>)}
          </select>
          <span className="text-xs font-normal text-muted-foreground">Photos and models never cross between sites.</span>
        </label>
      )}
      <Button type="submit" disabled={ctx.busy || !name.trim() || !filled.length}>Create model</Button>
    </form>
  )
}

function Rail({ ctx, route }: { ctx: TrainingContext; route: TrainingRoute }) {
  const item = "flex shrink-0 items-center gap-2 rounded-lg px-2.5 py-2 text-sm font-medium outline-none hover:bg-muted focus-visible:ring-3 focus-visible:ring-ring/50"
  const current = (on: boolean) => ({ "aria-current": on ? ("page" as const) : undefined, className: cn(item, on && "bg-muted") })
  return (
    <nav aria-label="Training" className="flex gap-1 max-md:-mx-4 max-md:overflow-x-auto max-md:px-4 md:flex-col">
      <a href="#training/people" {...current(route.page === "people")}>
        <UserRound className="size-4 text-muted-foreground" strokeWidth={1.75} />
        <span className="flex-1">People</span>
        {ctx.overview.faces > 0 && <span className="font-mono text-[11px] font-normal text-muted-foreground tabular">{ctx.overview.faces}</span>}
      </a>
      {ctx.overview.models.map((model) => (
        <a key={model.id} href={`#training/${model.id}`} {...current(route.page === "model" && route.id === model.id)}>
          <span className="grid size-4 place-items-center"><StatusDot tone={modeTone[model.mode]} /></span>
          <span className="max-w-40 min-w-0 flex-1 truncate">{model.name}</span>
          <span className="text-xs font-normal text-muted-foreground">{model.version ? modeLabel[model.mode] : "New"}</span>
        </a>
      ))}
      <a href="#training/new" {...current(route.page === "new")}>
        <Plus className="size-4 text-muted-foreground" strokeWidth={1.75} /> New model
      </a>
    </nav>
  )
}

export function Training({ enabled, token, onToken, route, cameraName }: {
  enabled: boolean
  token: string
  onToken: (token: string) => void
  route: TrainingRoute
  cameraName: (id: string) => string
}) {
  const [overview, setOverview] = useState<Overview | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [denied, setDenied] = useState<string | null>(null)
  const [pending, setPending] = useState<string | null>(null)
  const working = useRef(false)

  const fail = useCallback((failure: unknown) => {
    if (failure instanceof TrainingError && [401, 403, 429].includes(failure.status)) {
      setOverview(null)
      setDenied(failure.message)
    } else {
      setError(failure instanceof Error ? failure.message : "Keystone did not answer")
    }
  }, [])
  const refresh = useCallback(async () => {
    try {
      const next = await trainingRequest<Overview>(token)
      // An action that started meanwhile returns newer state.
      if (!working.current) setOverview(next)
      setDenied(null)
    } catch (failure) {
      fail(failure)
    }
  }, [token, fail])
  useEffect(() => {
    if (!enabled || !token || denied) return
    const first = setTimeout(() => void refresh(), 0)
    const timer = window.setInterval(() => {
      if (!document.hidden && !working.current) void refresh()
    }, REFRESH_MS)
    return () => {
      clearTimeout(first)
      window.clearInterval(timer)
    }
  }, [enabled, token, denied, refresh])

  const act = useCallback(async (data: Record<string, unknown>, label = "save") => {
    if (working.current) return null
    working.current = true
    setPending(label)
    setError(null)
    try {
      const next = await trainingRequest<Overview>(token, "", data)
      setOverview(next)
      return next
    } catch (failure) {
      fail(failure)
      return null
    } finally {
      working.current = false
      setPending(null)
    }
  }, [token, fail])

  if (!enabled) {
    return (
      <Empty className="mt-10 border bg-card">
        <EmptyHeader>
          <EmptyTitle>Training is off</EmptyTitle>
          <EmptyDescription>
            Set web.admin_token and web.use_tls in config.yaml, then restart Keystone. No photos are collected until then.
          </EmptyDescription>
        </EmptyHeader>
      </Empty>
    )
  }
  if (!token || denied) {
    return <SignIn rejected={denied} onToken={(next) => { setDenied(null); onToken(next) }} />
  }
  if (!overview) {
    return error
      ? <p role="alert" className="mt-10 text-center text-sm text-destructive">{error}</p>
      : <p role="status" className="mt-10 text-center text-sm text-muted-foreground">Loading training…</p>
  }

  const ctx: TrainingContext = { token, overview, busy: pending !== null, pending, act, refresh, setError, cameraName }
  const model = route.page === "model" ? overview.models.find((m) => m.id === route.id) : undefined
  return (
    <div className="grid gap-6 md:grid-cols-[13rem_minmax(0,1fr)] md:gap-8">
      <Rail ctx={ctx} route={route} />
      <div className="min-w-0">
        {error && (
          <div role="alert" className="mb-4 flex items-start justify-between gap-3 rounded-lg bg-danger-soft px-3 py-2 text-sm text-danger">
            <span>{error}</span>
            <Button size="xs" variant="ghost" onClick={() => setError(null)}>Dismiss</Button>
          </div>
        )}
        {model ? <TrainingModel key={model.id} model={model} ctx={ctx} view={route.page === "model" ? route.view : undefined} />
          : route.page === "people" ? <TrainingPeople ctx={ctx} known={route.known} person={route.person} />
            : route.page === "new" ? <NewModel ctx={ctx} />
              : (
                <div className="max-w-prose space-y-4">
                  <h1 className="text-2xl font-semibold tracking-[-0.035em]">Teach Keystone</h1>
                  <p className="text-sm text-muted-foreground">
                    Show Keystone who and what matters to you, using photos from your own cameras. Photos stay on this server.
                    Unlabelled ones are deleted after {overview.sampleDays} days.
                  </p>
                  <div className="grid gap-3 sm:grid-cols-2">
                    <a href="#training/people" className="rounded-xl border bg-card p-4 outline-none hover:border-border-strong focus-visible:ring-3 focus-visible:ring-ring/50">
                      <span className="block font-semibold">Name people</span>
                      <span className="mt-1 block text-sm text-muted-foreground">Put names to the faces your cameras saw.</span>
                    </a>
                    <a href="#training/new" className="rounded-xl border bg-card p-4 outline-none hover:border-border-strong focus-visible:ring-3 focus-visible:ring-ring/50">
                      <span className="block font-semibold">Teach something new</span>
                      <span className="mt-1 block text-sm text-muted-foreground">Tell your trucks, pets or packages apart from others.</span>
                    </a>
                  </div>
                </div>
              )}
      </div>
    </div>
  )
}
