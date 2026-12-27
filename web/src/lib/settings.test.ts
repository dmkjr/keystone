import { describe, expect, it } from "vitest"

import { changesToSave, describeValue, edit, parseSettingsRoute, shownValue, type Setting } from "./settings"

const setting = (over: Partial<Setting>): Setting => ({
  path: "a.b", label: "Limit", kind: "float", help: "", options: [], min: 0, max: 1, unit: "", advanced: false,
  value: 0.5, serverValue: 0.4, changed: true, ...over,
})
const save = (s: Setting, draft: ReturnType<typeof edit>) => changesToSave([{ id: "g", label: "", summary: "", settings: [s] }], draft)

describe("settings", () => {
  it("reads the page from the address", () => {
    expect(parseSettingsRoute("#settings/faces")).toEqual({ page: "faces" })
    expect(parseSettingsRoute("#settings")).toEqual({ page: "" })
    expect(parseSettingsRoute("#training")).toBeNull()
  })

  it("forgets an edit that returns to the saved value", () => {
    const s = setting({})
    expect(edit(edit({}, s, "0.7"), s, "0.50")).toEqual({})
    expect(edit({}, setting({ kind: "choices", value: ["us"] }), ["us"])).toEqual({})
  })

  it("resets only what was changed here, and shows the server's value", () => {
    const s = setting({})
    const draft = edit({}, s, null)
    expect(shownValue(s, draft)).toBe(0.4)
    expect(save(s, draft)).toEqual({ "a.b": null })
    expect(edit({}, setting({ changed: false }), null)).toEqual({})
  })

  it("sends numbers as numbers and never turns a typo into a reset", () => {
    const s = setting({})
    expect(save(s, edit({}, s, "0.7"))).toEqual({ "a.b": 0.7 })
    for (const typo of ["", " ", "abc", "1e999"]) expect(() => save(s, edit({}, s, typo))).toThrow("Limit: enter a number")
  })

  it("keeps a saved key unless a new one is typed or it is removed", () => {
    const key = setting({ kind: "secret", value: true })
    expect(edit(edit({}, key, "new"), key, true)).toEqual({})
    expect(edit({}, key, "")).toEqual({ "a.b": "" })
    expect(describeValue(key, true)).toBe("Set")
  })
})
