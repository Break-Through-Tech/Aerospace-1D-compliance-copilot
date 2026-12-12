async function request(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    try {
      const body = await response.json();
      if (typeof body.detail === "string") detail = body.detail;
    } catch {
      /* keep default message */
    }
    throw new Error(detail);
  }
  return response.json();
}

export const getHealth = (signal) => request("/api/health", { signal });
export const getEvaluation = (signal) => request("/api/evaluation", { signal });
export const analyze = (payload, signal) =>
  request("/api/analyze", { method: "POST", body: JSON.stringify(payload), signal });
