import { countCategories, matchesSearch } from "@/lib/derive"
import type { Category, FeedItem, SeenCamera } from "@/lib/derive"
import type { FeedEvent } from "@/lib/types"

export const RANGES = {
  "1h": { label: "Last hour", hours: 1 },
  "24h": { label: "Last 24 hours", hours: 24 },
  "7d": { label: "Last 7 days", hours: 168 },
  "30d": { label: "Last 30 days", hours: 720 },
} as const
export type HistoryRange = keyof typeof RANGES
export type HistoryCategory = Category | "all"
export const PAGE_SIZE = 50

export interface HistoryPage<T = FeedEvent> {
  items: T[]
  counts: Record<HistoryCategory, number>
  cameraCounts: Record<string, number>
  /** Cameras heard from in the last week, or the period if longer. Missing from older runtimes. */
  cameras?: SeenCamera[]
  matched: number
  nextCursor: string | null
  incomplete?: boolean
}

export function historyUrl(range: HistoryRange, category: HistoryCategory, query: string, cursor: string | null) {
  const params = new URLSearchParams({ range, limit: String(PAGE_SIZE) })
  if (category !== "all") params.set("category", category)
  if (query.trim()) params.set("q", query.trim())
  if (cursor) params.set("cursor", cursor)
  return `api/history?${params}`
}

function seenInFeed(feed: FeedItem[], start: number): SeenCamera[] {
  const seen = new Map<string, SeenCamera>()
  for (const { cameraId, timestamp, categories } of feed) {
    if (!cameraId || timestamp == null) continue
    const camera = seen.get(cameraId) ?? { id: cameraId, lastSeen: 0, events: 0, faces: 0, plates: 0 }
    camera.lastSeen = Math.max(camera.lastSeen, timestamp)
    if (timestamp >= start) {
      camera.events += 1
      camera.faces += Number(categories.includes("face"))
      camera.plates += Number(categories.includes("lpr"))
    }
    seen.set(cameraId, camera)
  }
  return [...seen.values()]
}

/** Static snapshots and the animated demo can browse only their embedded events. */
export function localHistory(
  feed: FeedItem[], now: number, range: HistoryRange, category: HistoryCategory, query: string, cursor: string | null,
): HistoryPage<FeedItem> {
  const start = now - RANGES[range].hours * 3_600_000
  const within = feed.filter(({ timestamp }) => timestamp != null && timestamp >= start && timestamp <= now)
  const matches = within.filter((item) => (category === "all" || item.categories.includes(category)) && matchesSearch(item, query))
  const offset = Number(cursor ?? 0)
  return {
    items: matches.slice(offset, offset + PAGE_SIZE),
    counts: countCategories(within),
    cameraCounts: {},
    cameras: seenInFeed(feed, start),
    matched: matches.length,
    nextCursor: offset + PAGE_SIZE < matches.length ? String(offset + PAGE_SIZE) : null,
  }
}
