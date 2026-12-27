export class RequestError extends Error {
  status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }

  /** The token is missing, wrong or not allowed from here. */
  get denied() {
    return [401, 403, 429].includes(this.status)
  }
}

/** Calls an endpoint that needs the admin token. */
export async function adminRequest<T>(token: string, path: string, body?: object | File, method = body ? "POST" : "GET"): Promise<T> {
  const response = await fetch(path, {
    method,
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
  throw new RequestError(response.status, message || "Keystone did not answer")
}
