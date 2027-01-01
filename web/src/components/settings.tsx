import { useRef, useCallback, useEffect, useState, type ReactNode } from "react"
import { cn } from "cn"

import { SignIn } from "@/components/sign-in"
import { Button } from "@/components/ui/button"
import { Empty, EmptyDescription, EmptyHeader, EmptyTitle } from "@/components/ui/empty"
import { Input } from "@/components/ui/input"
import { Switch } from "@/components/ui/switch"
import { Textarea } from "@/components/ui/textarea"
import { adminRequest, RequestError } from "@/lib/admin-request"
import { plainId, type KeyCamera } from "@/lib/derive"
import { fmtRelative } from "@/lib/format"
import {
  CAMERAS_PAGE, changesToSave, describeValue, edit, isNumeric, shownValue,
  type CameraNote, type Draft, type Setting, type Settings as SettingsData,
} from "@/lib/settings"

const RESTART_CHECK_MS = 1500
const RESTART_LIMIT_MS = 180_000
const selectClass = "h-8 w-full rounded-lg border bg-background px-2 text-sm outline-none focus-visible:ring-3 focus-visible:ring-ring/50"

function Control({ setting, value, onChange, id }: {
  setting: Setting
  value: Draft[string]
  onChange: (value: Draft[string]) => void
  id: string
}) {
  const help = setting.help ? `${id}-help` : undefined
  if (setting.kind === "bool") {
    return <Switch id={id} aria-describedby={help} checked={value === true} onCheckedChange={onChange} />
  }
  if (setting.kind === "choice") {
    return (
      <select id={id} aria-describedby={help} className={selectClass} value={String(value ?? "")} onChange={(e) => onChange(e.target.value)}>
        {setting.options.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
      </select>
    )
  }
  if (setting.kind === "choices") {
    const chosen = Array.isArray(value) ? value : []
    return (
      <div role="group" aria-labelledby={`${id}-label`} className="flex flex-wrap gap-x-4 gap-y-2">
        {setting.options.map((o) => (
          <label key={o.value} className="flex items-center gap-2 text-sm">
            <input
              type="checkbox"
              className="size-4 accent-info"
              checked={chosen.includes(o.value)}
              onChange={(e) => onChange(setting.options.map((each) => each.value).filter((v) => (v === o.value ? e.target.checked : chosen.includes(v))))}
            />
            {o.label}
          </label>
        ))}
      </div>
    )
  }
  if (setting.kind === "longtext") {
    return <Textarea id={id} aria-describedby={help} rows={4} value={String(value ?? "")} onChange={(e) => onChange(e.target.value)} />
  }
  if (setting.kind === "secret") {
    const typed = typeof value === "string" ? value : ""
    return (
      <div className="flex gap-1.5">
        <Input
          id={id} aria-describedby={help} type="password" autoComplete="new-password" spellCheck={false} value={typed}
          placeholder={value === "" ? "Will be removed" : value ? "Saved. Type to replace it" : "Not set"}
          onChange={(e) => onChange(e.target.value || setting.value)}
        />
        {value === true && <Button type="button" size="sm" variant="ghost" onClick={() => onChange("")}>Remove</Button>}
      </div>
    )
  }
  const numeric = isNumeric(setting)
  return (
    <div className="flex items-center gap-2">
      <Input
        id={id} aria-describedby={help} spellCheck={false} value={String(value ?? "")}
        inputMode={setting.kind === "int" ? "numeric" : numeric ? "decimal" : setting.kind === "url" ? "url" : undefined}
        className={cn(numeric && "w-28 tabular")}
        onChange={(e) => onChange(e.target.value)}
      />
      {setting.unit && <span className="text-sm text-muted-foreground">{setting.unit}</span>}
    </div>
  )
}

function SettingRow({ setting, draft, setDraft }: {
  setting: Setting
  draft: Draft
  setDraft: (next: (draft: Draft) => Draft) => void
}) {
  const id = `setting-${setting.path.replace(".", "-")}`
  const edited = setting.path in draft
  const resetting = edited && draft[setting.path] === null
  const change = (value: Draft[string]) => setDraft((d) => edit(d, setting, value))
  const range = setting.min !== null && setting.max !== null ? `${setting.min} to ${setting.max}.` : ""
  return (
    <div className={cn("grid gap-x-6 gap-y-2 py-4", setting.kind === "bool" ? "grid-cols-[minmax(0,1fr)_auto]" : "sm:grid-cols-[minmax(0,1fr)_minmax(0,18rem)]")}>
      <div className="min-w-0">
        <label id={`${id}-label`} htmlFor={setting.kind === "choices" ? undefined : id} className="text-sm font-medium">{setting.label}</label>
        {edited && <span className="ml-2 text-xs font-medium text-info">Not saved</span>}
        {(setting.help || range) && (
          <p id={`${id}-help`} className="mt-0.5 text-[13px] text-muted-foreground">{[setting.help, range].filter(Boolean).join(" ")}</p>
        )}
        {setting.changed && !resetting && (
          <p className="mt-1 text-xs text-muted-foreground">
            Changed here. The server’s own value: {describeValue(setting, setting.serverValue)}.{" "}
            <button type="button" className="font-medium text-foreground underline underline-offset-4" onClick={() => change(null)}>Use that</button>
          </p>
        )}
      </div>
      <div className="min-w-0">
        <Control setting={setting} value={shownValue(setting, draft)} onChange={change} id={id} />
      </div>
    </div>
  )
}

type CameraDraft = Record<string, Partial<CameraNote>>
type ListedCamera = Pick<KeyCamera, "id" | "name"> & { lastSeen?: number }

function CameraNames({ cameras, saved, draft, setDraft, now }: {
  cameras: ListedCamera[]
  saved: Record<string, CameraNote>
  draft: CameraDraft
  setDraft: (next: (draft: CameraDraft) => CameraDraft) => void
  now: number
}) {
  const byId = new Map(Object.entries(saved).map(([id, note]) => [plainId(id), note]))
  const change = (id: string, field: keyof CameraNote, value: string) =>
    setDraft((d) => {
      const { [field]: _previous, ...rest } = d[id] ?? {}
      const entry = value === (byId.get(plainId(id))?.[field] ?? "") ? rest : { ...rest, [field]: value }
      const { [id]: _camera, ...others } = d
      return Object.keys(entry).length ? { ...others, [id]: entry } : others
    })
  if (!cameras.length) {
    return <p className="py-4 text-sm text-muted-foreground">Cameras appear here after their first event.</p>
  }
  return cameras.map((camera) => {
    const note = { name: "", hint: "", ...byId.get(plainId(camera.id)), ...draft[camera.id] }
    return (
    <div key={camera.id} className="grid gap-3 py-4 sm:grid-cols-2">
      <label className="grid content-start gap-1.5 text-sm font-medium">
        Name
        <Input
          maxLength={80} value={note.name}
          placeholder={camera.name === camera.id ? "For example Front door" : camera.name}
          onChange={(e) => change(camera.id, "name", e.target.value)}
        />
        <span className="truncate text-xs font-normal text-muted-foreground">
          {camera.lastSeen ? `Last event ${fmtRelative(camera.lastSeen, now)} · ` : ""}<span className="font-mono">{camera.id}</span>
        </span>
      </label>
      <label className="grid content-start gap-1.5 text-sm font-medium">
        What it looks at
        <Input
          maxLength={500} value={note.hint}
          placeholder="For example the porch and driveway"
          onChange={(e) => change(camera.id, "hint", e.target.value)}
        />
        <span className="text-xs font-normal text-muted-foreground">Helps Keystone describe events.</span>
      </label>
    </div>
    )
  })
}

function Panel({ title, summary, children }: { title: string; summary: string; children: ReactNode }) {
  return (
    <section>
      <h1 className="text-2xl font-semibold tracking-[-0.035em]">{title}</h1>
      <p className="mt-1 text-sm text-muted-foreground">{summary}</p>
      <div className="mt-4 divide-y rounded-xl border bg-card px-4">{children}</div>
    </section>
  )
}

type ManagedUser = { id: number; username: string; role: string; created_at: number }

function AccountUsersPanel({
  token,
  authUser,
  onLogout,
}: {
  token: string
  authUser: { username: string; role: string } | null
  onLogout: () => Promise<void>
}) {
  const [users, setUsers] = useState<ManagedUser[]>([])
  const [loadError, setLoadError] = useState<string | null>(null)
  const [newUser, setNewUser] = useState("")
  const [newPass, setNewPass] = useState("")
  const [busy, setBusy] = useState(false)
  const [msg, setMsg] = useState<string | null>(null)
  const epochRef = useRef(0)

  const loadUsers = useCallback(() => {
    const reqEpoch = ++epochRef.current
    adminRequest<{ users: ManagedUser[] }>(token, "api/auth/users")
      .then((res) => {
        if (epochRef.current === reqEpoch) {
          setLoadError(null)
          setUsers(res.users ?? [])
        }
      })
      .catch((err: unknown) => {
        if (epochRef.current === reqEpoch) {
          setLoadError(err instanceof Error ? err.message : "Could not load dashboard accounts.")
        }
      })
  }, [token])

  useEffect(() => {
    loadUsers()
  }, [loadUsers])

  async function addUser(event: React.FormEvent) {
    event.preventDefault()
    if (!newUser.trim() || !newPass) return
    const reqEpoch = ++epochRef.current
    setBusy(true)
    setMsg(null)
    try {
      const res = await adminRequest<{ users: ManagedUser[] }>(token, "api/auth/users", {
        action: "create",
        username: newUser.trim(),
        password: newPass,
      })
      if (epochRef.current === reqEpoch) setUsers(res.users ?? [])
      setLoadError(null)
      setNewUser("")
      setNewPass("")
      setMsg("Account created.")
    } catch (err) {
      setMsg(err instanceof Error ? err.message : "Could not create account.")
    } finally {
      setBusy(false)
    }
  }

  async function removeUser(username: string) {
    const reqEpoch = ++epochRef.current
    setBusy(true)
    setMsg(null)
    try {
      const res = await adminRequest<{ users: ManagedUser[] }>(
        token,
        `api/auth/users/${encodeURIComponent(username)}`,
        undefined,
        "DELETE",
      )
      if (epochRef.current === reqEpoch) setUsers(res.users ?? [])
      setLoadError(null)
      setMsg(`Removed ${username}.`)
    } catch (err) {
      setMsg(err instanceof Error ? err.message : "Could not remove account.")
    } finally {
      setBusy(false)
    }
  }

  return (
    <section className="rounded-xl border bg-card p-4 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-base font-semibold">Dashboard accounts</h2>
          <p className="text-xs text-muted-foreground">
            {authUser ? `Signed in as ${authUser.username}.` : "Signed in with server admin token."} Local accounts sign in with username and password.
          </p>
        </div>
        <Button
          size="sm"
          variant="outline"
          disabled={busy}
          onClick={() => {
            setBusy(true)
            setMsg(null)
            void onLogout().catch((err: unknown) => {
              setMsg(err instanceof Error ? err.message : "Sign-out failed. Your session may still be active—try again.")
            }).finally(() => setBusy(false))
          }}
        >
          Sign out
        </Button>
      </div>
      {loadError && (
        <div className="flex items-center justify-between gap-2 text-xs text-destructive" role="alert">
          <span>{loadError}</span>
          <Button size="xs" variant="outline" onClick={loadUsers}>Retry</Button>
        </div>
      )}
      {users.length > 0 && (
        <ul className="divide-y rounded-lg border text-sm">
          {users.map((u) => (
            <li key={u.id} className="flex items-center justify-between gap-2 px-3 py-2">
              <span className="font-medium">{u.username} <span className="text-xs text-muted-foreground">({u.role})</span></span>
              {users.length > 1 && (
                <Button size="xs" variant="ghost" disabled={busy} onClick={() => void removeUser(u.username)}>Remove</Button>
              )}
            </li>
          ))}
        </ul>
      )}
      <form className="grid gap-2 sm:grid-cols-[1fr_1fr_auto]" onSubmit={(e) => void addUser(e)}>
        <Input
          type="text"
          placeholder="New username"
          autoComplete="off"
          value={newUser}
          onChange={(e) => setNewUser(e.target.value)}
        />
        <Input
          type="password"
          placeholder="Password (min 8 chars)"
          autoComplete="new-password"
          value={newPass}
          onChange={(e) => setNewPass(e.target.value)}
        />
        <Button type="submit" size="sm" disabled={busy || !newUser.trim() || newPass.length < 8}>Add user</Button>
      </form>
      {msg && <p role="status" className="text-xs text-muted-foreground">{msg}</p>}
    </section>
  )
}

export function Settings({
  page,
  writable,
  token,
  onToken,
  authenticated,
  authUser,
  hasUsers,
  canBootstrap,
  transportAllowed,
  tokenConfigured,
  authStatus,
  onSignedIn,
  onLogout,
  cameras,
  now,
  onSaved,
}: {
  page: string
  /** Whether the server has an admin token at all. */
  writable: boolean
  token: string
  onToken: (token: string) => void
  authenticated: boolean
  authUser: { username: string; role: string } | null
  hasUsers: boolean
  canBootstrap: boolean
  transportAllowed: boolean
  tokenConfigured: boolean
  authStatus: "loading" | "ready" | "error"
  onSignedIn: () => void
  onLogout: () => Promise<void>
  cameras: ListedCamera[]
  now: number
  onSaved: () => void
}) {
  const [data, setData] = useState<SettingsData | null>(null)
  const [draft, setDraft] = useState<Draft>({})
  const [cameraDraft, setCameraDraft] = useState<CameraDraft>({})
  const [denied, setDenied] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [saving, setSaving] = useState(false)
  const [restartedAt, setRestartedAt] = useState<number | null>(null)

  const fail = useCallback((failure: unknown) => {
    if (failure instanceof RequestError && failure.denied) {
      setData(null)
      setDenied(failure.message)
    } else {
      setError(failure instanceof Error ? failure.message : "Keystone did not answer")
    }
  }, [])

  useEffect(() => {
    if (!writable || !authenticated || denied) return
    let cancelled = false
    adminRequest<SettingsData>(token, "api/settings").then(
      (next) => { if (!cancelled) setData(next) },
      (failure: unknown) => { if (!cancelled) fail(failure) },
    )
    return () => { cancelled = true }
  }, [writable, authenticated, token, denied, fail])

  useEffect(() => {
    if (restartedAt === null) return
    let cancelled = false
    let timer: number | undefined
    const check = async () => {
      try {
        const next = await adminRequest<SettingsData>(token, "api/settings")
        // The old process answers until it stops, and still wants the restart.
        if (!cancelled && !next.restartNeeded) {
          setData(next)
          setRestartedAt(null)
          return
        }
      } catch {
        // Not back yet.
      }
      if (cancelled) return
      if (Date.now() - restartedAt > RESTART_LIMIT_MS) {
        setRestartedAt(null)
        setError("Keystone has not come back yet. Check it on the server, then reload this page.")
      } else {
        timer = window.setTimeout(check, RESTART_CHECK_MS)
      }
    }
    timer = window.setTimeout(check, RESTART_CHECK_MS)
    return () => {
      cancelled = true
      window.clearTimeout(timer)
    }
  }, [restartedAt, token])

  if (!writable) {
    return (
      <Empty className="mt-10 border bg-card">
        <EmptyHeader>
          <EmptyTitle>Settings are locked</EmptyTitle>
          <EmptyDescription>
            Set web.admin_token and web.use_tls in config.yaml once, then restart Keystone. After that you can change settings here.
          </EmptyDescription>
        </EmptyHeader>
      </Empty>
    )
  }
  if (!authenticated || denied) {
    return (
      <SignIn
        title="Settings"
        why="Sign in to view and change Keystone settings."
        rejected={denied}
        hasUsers={hasUsers}
        canBootstrap={canBootstrap}
        transportAllowed={transportAllowed}
        tokenConfigured={tokenConfigured}
        authStatus={authStatus}
        onRetryAuth={onSignedIn}
        onSignedIn={() => { setDenied(null); onSignedIn() }}
        onToken={(next) => { setDenied(null); onToken(next) }}
      />
    )
  }
  if (!data) {
    return error
      ? <p role="alert" className="mt-10 text-center text-sm text-destructive">{error}</p>
      : <p role="status" className="mt-10 text-center text-sm text-muted-foreground">Loading settings…</p>
  }

  const count = Object.keys(draft).length + Object.keys(cameraDraft).length
  const restarting = restartedAt !== null
  const group = data.groups.find((g) => g.id === page) ?? (page === CAMERAS_PAGE ? undefined : data.groups[0])
  const current = group?.id ?? CAMERAS_PAGE
  const basic = group?.settings.filter((s) => !s.advanced) ?? []
  const advanced = group?.settings.filter((s) => s.advanced) ?? []

  async function save() {
    if (!data || saving) return
    setSaving(true)
    setError(null)
    try {
      const body = { changes: changesToSave(data.groups, draft), cameras: cameraDraft }
      setData(await adminRequest<SettingsData>(token, "api/settings", body, "PUT"))
      setDraft({})
      setCameraDraft({})
      onSaved()
    } catch (failure) {
      fail(failure)
    } finally {
      setSaving(false)
    }
  }
  async function restart() {
    setError(null)
    try {
      await adminRequest(token, "api/settings/restart", {})
      setRestartedAt(Date.now())
    } catch (failure) {
      fail(failure)
    }
  }

  const row = (setting: Setting) => <SettingRow key={setting.path} setting={setting} draft={draft} setDraft={setDraft} />
  return (
    <div className="grid gap-6 md:grid-cols-[13rem_minmax(0,1fr)] md:gap-8">
      <nav aria-label="Settings" className="flex gap-1 max-md:-mx-4 max-md:overflow-x-auto max-md:px-4 md:flex-col">
        {[{ id: CAMERAS_PAGE, label: "Cameras" }, ...data.groups].map(({ id, label }) => (
          <a
            key={id} href={`#settings/${id}`} aria-current={current === id ? "page" : undefined}
            className={cn(
              "shrink-0 rounded-lg px-2.5 py-2 text-sm font-medium outline-none hover:bg-muted focus-visible:ring-3 focus-visible:ring-ring/50",
              current === id && "bg-muted",
            )}
          >
            {label}
          </a>
        ))}
      </nav>
      <div className="min-w-0 space-y-4">
        {(error || data.error) && (
          <p role="alert" className="rounded-lg bg-danger-soft px-3 py-2 text-sm break-words text-danger">{error || data.error}</p>
        )}
        {(data.restartNeeded || restarting) && (
          <div role="status" className="flex flex-wrap items-center justify-between gap-3 rounded-lg bg-info-soft px-3 py-2 text-sm">
            <span>
              {restarting
                ? "Restarting Keystone. Cameras are not analyzed until it is back."
                : data.canRestart
                  ? "Saved. Restart Keystone to use your changes. It takes under a minute."
                  : "Saved. Restart Keystone on the server to use your changes."}
            </span>
            {data.canRestart && !restarting && <Button size="sm" disabled={count > 0 || saving} onClick={() => void restart()}>Restart now</Button>}
          </div>
        )}
        <fieldset disabled={saving || restarting} className="min-w-0 space-y-4">
          {group ? (
            <Panel title={group.label} summary={group.summary}>{basic.map(row)}</Panel>
          ) : (
            <Panel title="Cameras" summary="Names and notes for your cameras. These apply as soon as you save.">
              <CameraNames cameras={cameras} saved={data.cameras} draft={cameraDraft} setDraft={setCameraDraft} now={now} />
            </Panel>
          )}
          {advanced.length > 0 && (
            <details key={group?.id} className="rounded-xl border bg-card px-4">
              <summary className="cursor-pointer py-3 text-sm font-medium">More options</summary>
              <div className="divide-y border-t">{advanced.map(row)}</div>
            </details>
          )}
        </fieldset>
        <AccountUsersPanel token={token} authUser={authUser} onLogout={onLogout} />
        <p className="text-xs text-muted-foreground">
          Addresses, ports, file locations and dashboard access stay in config.yaml on the server, so a mistake here cannot lock you out.
        </p>
        {count > 0 && (
          <div className="sticky bottom-0 -mx-1 flex items-center justify-between gap-3 rounded-t-xl border border-b-0 bg-card px-4 py-3 shadow-lg">
            <span className="text-sm">{count} unsaved {count === 1 ? "change" : "changes"}</span>
            <div className="flex gap-2">
              <Button variant="ghost" disabled={saving} onClick={() => { setDraft({}); setCameraDraft({}); setError(null) }}>Discard</Button>
              <Button disabled={saving || restarting} onClick={() => void save()}>{saving ? "Saving…" : "Save"}</Button>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
