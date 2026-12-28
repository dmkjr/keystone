import { describe, expect, it } from "vitest"

import { blockers, byGuess, changedSinceTraining, classGuess, faceGuess, parseRoute, percent, pointAt, rangeOf, routeHref, shortfall, type Model, type Photo, type TrainingRoute, type Version } from "./training"

const needs = { minPhotos: 5, minMoments: 3 }
const cls = (id: string, photos: number, moments = photos, other = false) => ({ id, name: id, other, photos, moments })
const point = (threshold: number) => ({ threshold, right: 0, wrong: 0, quiet: 0, classes: [] })
const version = { id: "v", created: 100, encoder: "e", report: { threshold: 0.8, images: 0, mistakes: [], curve: [0.5, 0.65, 0.8].map(point) } } satisfies Version

describe("training readiness", () => {
  it("asks for photos first, then for separate visits", () => {
    expect(shortfall(cls("a", 4), needs)).toBe("1 more photo")
    expect(shortfall(cls("a", 9, 1), needs)).toBe("photos from 2 more visits")
    expect(shortfall(cls("a", 5, 3), needs)).toBeNull()
  })
  it("needs a contrast when there is one name", () => {
    expect(blockers({ classes: [cls("a", 9), cls("o", 0, 0, true)] }, needs).map((c) => c.id)).toEqual(["o"])
    expect(blockers({ classes: [cls("a", 9), cls("b", 9), cls("o", 0, 0, true)] }, needs)).toEqual([])
    expect(blockers({ classes: [cls("a", 9), cls("b", 9), cls("o", 2, 2, true)] }, needs).map((c) => c.id)).toEqual(["o"])
  })
})

describe("training results", () => {
  it("reads the tested point for a threshold", () => {
    expect(pointAt(version, 0.66).threshold).toBe(0.65)
    expect(pointAt(version, null).threshold).toBe(0.8)
  })
  it("notices labels changed after training", () => {
    const model = { version: "v", versions: [version], lastLabelled: 101 } as unknown as Model
    expect(changedSinceTraining(model)).toBe(true)
    expect(changedSinceTraining({ ...model, lastLabelled: 99 })).toBe(false)
    expect(changedSinceTraining({ ...model, version: null })).toBe(false)
  })
  it("never shows an uncertain guess as certain", () => {
    expect(percent(0.999)).toBe("99%")
    expect(percent(0.429)).toBe("42%")
  })
})

it("selects a range in either direction", () => {
  const ids = ["a", "b", "c", "d"]
  expect(rangeOf(ids, "d", "b")).toEqual(["b", "c", "d"])
  expect(rangeOf(ids, "gone", "b")).toEqual(["b"])
})

it("routes only training links", () => {
  expect(parseRoute("#services")).toBeNull()
  expect(parseRoute("")).toBeNull()
  expect(parseRoute("#training")).toEqual({ page: "home" })
  expect(parseRoute("#training/abc")).toEqual({ page: "model", id: "abc" })
  expect(parseRoute("#training/people/known/50%")).toEqual({ page: "people", known: true, person: "50%" })
})

it.each<TrainingRoute>([
  { page: "home" },
  { page: "new" },
  { page: "people", known: false },
  { page: "people", known: true },
  { page: "people", known: false, learned: true },
  { page: "people", known: true, person: "Zoë O'Neil / 50%" },
  { page: "model", id: "abc" },
  { page: "model", id: "abc", view: "mistakes" },
])("links to every screen and back: %j", (route) => {
  expect(parseRoute(routeHref(route))).toEqual(route)
})

describe("agreeing with guesses", () => {
  const photo = (id: string, guess: Photo["guess"]): Photo => ({ id, camera: "", captured: 0, photo: "", guess })
  const photos = [
    photo("a", { class: "truck", score: 0.9, familiar: true }),
    photo("b", { class: "truck", score: 0.9, familiar: false }),
    photo("c", null),
    photo("d", { class: "truck", score: 0.9, familiar: true }),
  ]
  it("never accepts a guess that was not shown as a name, or an unselected photo", () => {
    expect([...byGuess(photos, new Set(["a", "b", "c"]), (p) => classGuess(p)?.class)]).toEqual([["truck", ["a"]]])
  })
  it("does not suggest a person for a weak match", () => {
    expect(faceGuess(photo("e", { name: "Alex", score: 0.1, sure: false }))).toBeNull()
    expect(faceGuess(photo("f", { name: "Alex", score: 0.4, sure: false }))?.name).toBe("Alex")
  })
})
