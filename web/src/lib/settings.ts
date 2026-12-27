import type { ServiceId } from "@/lib/derive"

export type SettingValue = boolean | number | string | string[] | null
export type Setting = {
  path: string
  label: string
  kind: "bool" | "int" | "float" | "choice" | "choices" | "text" | "longtext" | "url" | "secret"
  help: string
  options: { value: string; label: string }[]
  min: number | null
  max: number | null
  unit: string
  advanced: boolean
  value: SettingValue
  serverValue: SettingValue
  changed: boolean
}
export type SettingGroup = { id: string; label: string; summary: string; settings: Setting[] }
export type CameraNote = { name: string; hint: string }
export type Settings = {
  groups: SettingGroup[]
  cameras: Record<string, CameraNote>
  restartNeeded: boolean
  canRestart: boolean
  error: string
}
/** Unsaved edits by path. Null returns a setting to the server's own value. */
export type Draft = Record<string, SettingValue>

export const CAMERAS_PAGE = "cameras"

/** Where each service is turned on. */
export const serviceSettings: Partial<Record<ServiceId, string>> = {
  aiport: "aiport",
  vision: "captions",
  search: "search",
  faces: "faces",
  animals: "animals",
  lpr: "plates",
  stt: "speech",
  enhance: "search",
}

export function parseSettingsRoute(hash: string): { page: string } | null {
  const [root, page] = hash.replace(/^#/, "").split("/")
  return root === "settings" ? { page: page || "" } : null
}

export const isNumeric = (setting: Setting) => setting.kind === "int" || setting.kind === "float"

const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b)

/** What the control shows: the edit, else the saved value. A typed number stays text until it is saved. */
export function shownValue(setting: Setting, draft: Draft): SettingValue {
  if (!(setting.path in draft)) return setting.value
  return draft[setting.path] ?? setting.serverValue
}

function isSaved(setting: Setting, value: SettingValue) {
  if (value === null) return !setting.changed
  // A secret is only ever known as set or not, so anything typed is a change.
  if (setting.kind === "secret") return typeof value === "boolean"
  return same(isNumeric(setting) && String(value).trim() ? Number(value) : value, setting.value)
}

/** Adds an edit, or drops it when it matches what is already saved. */
export function edit(draft: Draft, setting: Setting, value: SettingValue): Draft {
  const { [setting.path]: _previous, ...rest } = draft
  return isSaved(setting, value) ? rest : { ...rest, [setting.path]: value }
}

/** The edits as the server expects them. Throws a message to show when a number is not one. */
export function changesToSave(groups: SettingGroup[], draft: Draft): Draft {
  const changes: Draft = {}
  for (const setting of groups.flatMap((group) => group.settings)) {
    if (!(setting.path in draft)) continue
    let value = draft[setting.path]
    if (typeof value === "string" && isNumeric(setting)) {
      // JSON turns NaN into null, which would mean "reset".
      if (!value.trim() || !Number.isFinite(Number(value))) throw new Error(`${setting.label}: enter a number`)
      value = Number(value)
    }
    changes[setting.path] = value
  }
  return changes
}

export function describeValue(setting: Setting, value: SettingValue): string {
  if (setting.kind === "bool") return value ? "On" : "Off"
  if (setting.kind === "secret") return value ? "Set" : "Not set"
  const label = (v: unknown) => setting.options.find((o) => o.value === v)?.label ?? String(v ?? "")
  const text = Array.isArray(value) ? value.map(label).join(", ") : label(value)
  if (!text) return "Empty"
  return setting.unit ? `${text} ${setting.unit}` : text
}
