import { useState } from "react"

import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"

export function SignIn({ title, why, rejected, onToken }: {
  title: string
  why: string
  rejected: string | null
  onToken: (token: string) => void
}) {
  const [value, setValue] = useState("")
  return (
    <form
      className="mx-auto mt-10 max-w-sm space-y-3 rounded-xl border bg-card p-5"
      onSubmit={(event) => {
        event.preventDefault()
        onToken(value.trim())
      }}
    >
      <h1 className="text-xl font-semibold tracking-tight">{title}</h1>
      <p className="text-sm text-muted-foreground">{why}</p>
      <label className="grid gap-1.5 text-sm font-medium">
        Admin token
        <Input type="password" autoComplete="off" spellCheck={false} autoFocus value={value} onChange={(event) => setValue(event.target.value)} />
      </label>
      {rejected && <p role="alert" className="text-sm text-destructive">{rejected}</p>}
      <Button type="submit" disabled={!value.trim()}>Continue</Button>
    </form>
  )
}
