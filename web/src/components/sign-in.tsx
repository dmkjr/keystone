import { useState } from "react"

import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"

export function SignIn({
  title,
  why,
  rejected,
  onToken,
  hasUsers = true,
  canBootstrap = false,
  transportAllowed = true,
  tokenConfigured = false,
  authStatus = "ready",
  onRetryAuth,
  onSignedIn,
}: {
  title: string
  why: string
  rejected: string | null
  onToken: (token: string) => void
  hasUsers?: boolean
  canBootstrap?: boolean
  transportAllowed?: boolean
  tokenConfigured?: boolean
  authStatus?: "loading" | "ready" | "error"
  onRetryAuth?: () => void
  onSignedIn?: () => void
}) {
  const [mode, setMode] = useState<"user" | "token">("user")
  const [username, setUsername] = useState("")
  const [password, setPassword] = useState("")
  const [confirm, setConfirm] = useState("")
  const [bootstrapToken, setBootstrapToken] = useState("")
  const [tokenValue, setTokenValue] = useState("")
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const creating = authStatus === "ready" && !hasUsers && canBootstrap && mode === "user"
  const alertText = error ?? rejected

  async function submitUser(event: React.FormEvent) {
    event.preventDefault()
    setError(null)
    if (creating && password !== confirm) {
      setError("Passwords do not match.")
      return
    }
    setBusy(true)
    try {
      const endpoint = creating ? "api/auth/setup" : "api/auth/login"
      const payload: Record<string, string> = { username: username.trim(), password }
      if (creating && tokenConfigured && bootstrapToken.trim()) {
        payload.admin_token = bootstrapToken.trim()
      }
      const res = await fetch(endpoint, {
        method: "POST",
        cache: "no-store",
        credentials: "same-origin",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(payload),
      })
      if (!res.ok) {
        const text = (await res.text()).trim()
        setError(text || "Sign-in failed.")
        return
      }
      setPassword("")
      setConfirm("")
      setBootstrapToken("")
      onSignedIn?.()
    } catch {
      setError("Could not reach Keystone.")
    } finally {
      setBusy(false)
    }
  }

  if (authStatus === "ready" && !transportAllowed) {
    return (
      <div className="mx-auto mt-10 max-w-sm space-y-2 rounded-xl border bg-card p-5">
        <h1 className="text-xl font-semibold tracking-tight">{title}</h1>
        <p role="alert" className="text-sm text-destructive">
          Sign-in requires HTTPS (web.use_tls: true) or a local loopback connection so credentials are never sent in plaintext.
        </p>
      </div>
    )
  }

  if (mode === "token") {
    return (
      <form
        className="mx-auto mt-10 max-w-sm space-y-3 rounded-xl border bg-card p-5"
        onSubmit={(event) => {
          event.preventDefault()
          onToken(tokenValue.trim())
        }}
      >
        <h1 className="text-xl font-semibold tracking-tight">{title}</h1>
        <p className="text-sm text-muted-foreground">{why}</p>
        <label className="grid gap-1.5 text-sm font-medium">
          Admin token
          <Input type="password" autoComplete="off" spellCheck={false} autoFocus value={tokenValue} onChange={(event) => setTokenValue(event.target.value)} />
        </label>
        {alertText && <p role="alert" className="text-sm text-destructive">{alertText}</p>}
        <div className="flex items-center justify-between gap-2 pt-1">
          <Button type="submit" disabled={!tokenValue.trim()}>Continue</Button>
          <button
            type="button"
            className="text-xs text-muted-foreground underline-offset-4 hover:underline"
            onClick={() => { setError(null); setMode("user") }}
          >
            {hasUsers ? "Use username & password" : "Create admin account"}
          </button>
        </div>
      </form>
    )
  }

  if (authStatus === "loading") {
    return (
      <div className="mx-auto mt-10 max-w-sm rounded-xl border bg-card p-5 text-sm text-muted-foreground" role="status">
        Checking sign-in status…
      </div>
    )
  }

  if (authStatus === "error") {
    return (
      <div className="mx-auto mt-10 max-w-sm space-y-3 rounded-xl border bg-card p-5">
        <h1 className="text-xl font-semibold tracking-tight">{title}</h1>
        <p role="alert" className="text-sm text-destructive">Could not check Keystone sign-in status.</p>
        <div className="flex items-center gap-2">
          {onRetryAuth && <Button type="button" onClick={onRetryAuth}>Retry</Button>}
          <button
            type="button"
            className="text-xs text-muted-foreground underline-offset-4 hover:underline"
            onClick={() => setMode("token")}
          >
            Use admin token
          </button>
        </div>
      </div>
    )
  }

  return (
    <form
      className="mx-auto mt-10 max-w-sm space-y-3 rounded-xl border bg-card p-5"
      onSubmit={(event) => void submitUser(event)}
    >
      <h1 className="text-xl font-semibold tracking-tight">{creating ? "Create admin account" : title}</h1>
      <p className="text-sm text-muted-foreground">
        {creating
          ? "Set up a username and password so you can sign in without pasting the server token."
          : why}
      </p>
      <label className="grid gap-1.5 text-sm font-medium">
        Username
        <Input
          type="text"
          autoComplete="username"
          autoCapitalize="none"
          spellCheck={false}
          autoFocus
          value={username}
          onChange={(event) => setUsername(event.target.value)}
        />
      </label>
      <label className="grid gap-1.5 text-sm font-medium">
        Password
        <Input
          type="password"
          autoComplete={creating ? "new-password" : "current-password"}
          value={password}
          onChange={(event) => setPassword(event.target.value)}
        />
      </label>
      {creating && (
        <label className="grid gap-1.5 text-sm font-medium">
          Confirm password
          <Input
            type="password"
            autoComplete="new-password"
            value={confirm}
            onChange={(event) => setConfirm(event.target.value)}
          />
        </label>
      )}
      {creating && tokenConfigured && (
        <label className="grid gap-1.5 text-sm font-medium">
          Server admin token (one-time verification)
          <Input
            type="password"
            autoComplete="off"
            spellCheck={false}
            value={bootstrapToken}
            onChange={(event) => setBootstrapToken(event.target.value)}
          />
        </label>
      )}
      {alertText && <p role="alert" className="text-sm text-destructive">{alertText}</p>}
      <div className="flex items-center justify-between gap-2 pt-1">
        <Button
          type="submit"
          disabled={busy || !username.trim() || !password || (creating && (!confirm || (tokenConfigured && !bootstrapToken.trim())))}
        >
          {busy ? "Signing in…" : creating ? "Create account" : "Sign in"}
        </Button>
        {tokenConfigured && (
          <button
            type="button"
            className="text-xs text-muted-foreground underline-offset-4 hover:underline"
            onClick={() => { setError(null); setMode("token") }}
          >
            Use admin token
          </button>
        )}
      </div>
    </form>
  )
}
