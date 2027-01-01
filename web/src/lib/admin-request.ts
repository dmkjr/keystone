export class RequestError extends Error {
  status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }

  /** The session or token is missing, wrong or not allowed from here. */
  get denied() {
    return [401, 403, 429].includes(this.status)
  }
}

/** Calls an endpoint that requires an admin session cookie or x-token. */
export async function adminRequest<T>(token: string, path: string, body?: object | File, method = body ? "POST" : "GET"): Promise<T> {
  const headers: Record<string, string> = {}
  if (token) headers["x-token"] = token
  if (body && !(body instanceof File)) headers["content-type"] = "application/json"
  const response = await fetch(path, {
    method,
    cache: "no-store",
    credentials: "same-origin",
    headers,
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
  throw new RequestError(response.status, message || "Keystone did not answer")
}
