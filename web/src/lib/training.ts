export const kinds = {
  vehicle: { one: "vehicle", many: "Vehicles", example: "Pool service truck" },
  person: { one: "person", many: "People by appearance", example: "Delivery driver" },
  animal: { one: "animal", many: "Animals", example: "Neighbor's dog" },
  package: { one: "package", many: "Packages", example: "Grocery bag" },
} as const
export type Kind = keyof typeof kinds
export type Mode = "off" | "trial" | "live"

export type TrainingClass = { id: string; name: string; other: boolean; photos: number; moments: number }
export type CurvePoint = {
  threshold: number
  right: number
  wrong: number
  quiet: number
  classes: { id: string; total: number; right: number; wrong: number }[]
}
export type Version = {
  id: string
  created: number
  encoder: string
  report: { threshold: number; images: number; curve: CurvePoint[]; mistakes: { id: string; expected: string }[] }
}
export type Model = {
  id: string
  site: string
  name: string
  kind: Kind
  mode: Mode
  threshold: number | null
  version: string | null
  classes: TrainingClass[]
  versions: Version[]
  waiting: number
  lastLabelled: number | null
}
export type Person = { name: string; photos: number; unusable: number }
export type Overview = {
  models: Model[]
  photos: number
  faces: number
  people: { ready: boolean; people: Person[]; alike: { a: string; b: string; score: number }[] }
  encoder: string
  sites: string[]
  training: string | null
  minPhotos: number
  minMoments: number
  maxClasses: number
  sampleDays: number
  result?: { id?: string; added?: number; refused?: number } | null
}
export type Photo = {
  id: string
  camera: string
  captured: number
  photo: string
  class?: string | null
  guess: { class: string; score: number; familiar: boolean } | { name: string; score: number; sure: boolean } | null
}
export type PhotoPage = { total: number; photos: Photo[] }
export type PersonPhoto = { file: string; photo: string; status: string }

export class TrainingError extends Error {
  status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

export async function trainingRequest<T>(token: string, path = "", body?: Record<string, unknown> | File): Promise<T> {
  const response = await fetch(`api/training${path}`, {
    method: body ? "POST" : "GET",
    cache: "no-store",
    headers: { "x-token": token, ...(body && !(body instanceof File) ? { "content-type": "application/json" } : {}) },
    body: body instanceof File ? body : body && JSON.stringify(body),
  })
  if (response.ok) return (await response.json()) as T
  const text = await response.text()
  let message = text
  try {
    message = (JSON.parse(text) as { error?: string }).error ?? text
  } catch {
    // Access errors are plain text.
  }
  throw new TrainingError(response.status, message || "Keystone did not answer")
}

/** What a name still needs before it can be trained, or null when it is ready. */
export function shortfall(c: Pick<TrainingClass, "photos" | "moments">, o: Pick<Overview, "minPhotos" | "minMoments">) {
  if (c.photos < o.minPhotos) return `${o.minPhotos - c.photos} more ${o.minPhotos - c.photos === 1 ? "photo" : "photos"}`
  if (c.moments < o.minMoments) {
    const visits = o.minMoments - c.moments
    return `photos from ${visits} more ${visits === 1 ? "visit" : "visits"}`
  }
  return null
}

/** Names that stop training. "Something else" is only needed when there is a single name, or once started. */
export function blockers(model: Pick<Model, "classes">, o: Pick<Overview, "minPhotos" | "minMoments">) {
  const named = model.classes.filter((c) => !c.other)
  return model.classes.filter((c) => shortfall(c, o) && (!c.other || c.photos > 0 || named.length < 2))
}

export function activeVersion(model: Pick<Model, "version" | "versions">) {
  return model.versions.find((v) => v.id === model.version) ?? null
}

/** The tested point nearest the chosen threshold. */
export function pointAt(version: Version, threshold: number | null): CurvePoint {
  const target = threshold ?? version.report.threshold
  return version.report.curve.reduce((best, p) =>
    Math.abs(p.threshold - target) < Math.abs(best.threshold - target) ? p : best,
  )
}

export function changedSinceTraining(model: Model) {
  const version = activeVersion(model)
  return Boolean(version && model.lastLabelled && model.lastLabelled > version.created)
}

const MAYBE_FACE = 0.3

/** The class a photo is guessed to be, unless it looks like nothing the model was taught. */
export function classGuess(photo: Photo) {
  return photo.guess && "class" in photo.guess && photo.guess.familiar ? photo.guess : null
}

/** Who a face might be, unless the match is too weak to suggest. */
export function faceGuess(photo: Photo) {
  return photo.guess && "name" in photo.guess && (photo.guess.sure || photo.guess.score >= MAYBE_FACE) ? photo.guess : null
}

/** Ids grouped by what they are guessed to be. Photos without a guess are left out. */
export function byGuess(photos: Photo[], selected: Set<string>, guessed: (photo: Photo) => string | undefined) {
  const groups = new Map<string, string[]>()
  for (const photo of photos) {
    const key = selected.has(photo.id) ? guessed(photo) : undefined
    if (key) groups.set(key, [...(groups.get(key) ?? []), photo.id])
  }
  return groups
}

export function percent(score: number) {
  // Never round an uncertain guess up to a certain one.
  return `${Math.min(99, Math.floor(score * 100))}%`
}

/** The ids between two photos, for shift-click. */
export function rangeOf(ids: string[], from: string | null, to: string): string[] {
  const a = from ? ids.indexOf(from) : -1
  const b = ids.indexOf(to)
  if (a < 0 || b < 0) return [to]
  return ids.slice(Math.min(a, b), Math.max(a, b) + 1)
}

export type TrainingRoute =
  | { page: "home" }
  | { page: "new" }
  | { page: "people"; known: boolean; person?: string }
  | { page: "model"; id: string; view?: string }

function decode(part: string) {
  try {
    return decodeURIComponent(part)
  } catch {
    return part // A hand-edited link with a stray %.
  }
}

export function parseRoute(hash: string): TrainingRoute | null {
  const [root, part, ...rest] = hash.replace(/^#/, "").split("/").map(decode)
  if (root !== "training") return null
  if (!part) return { page: "home" }
  if (part === "new") return { page: "new" }
  if (part === "people") return { page: "people", known: rest[0] === "known", person: (rest[0] === "known" && rest[1]) || undefined }
  return { page: "model", id: part, view: rest[0] || undefined }
}

export function routeHref(route: TrainingRoute): string {
  const parts = route.page === "home" ? []
    : route.page === "new" ? ["new"]
      : route.page === "people" ? ["people", ...(route.known ? ["known", route.person] : [])]
        : [route.id, route.view]
  return ["#training", ...parts.filter((part) => part != null).map((part) => encodeURIComponent(part))].join("/")
}

/** Opens a training screen. ``replace`` is for a screen that no longer exists, so Back does not return to it. */
export function openRoute(route: TrainingRoute, { replace = false } = {}) {
  if (replace) window.location.replace(routeHref(route))
  else window.location.hash = routeHref(route)
}
