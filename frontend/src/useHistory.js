import { useCallback, useEffect, useState } from "react";

const KEY = "compliance-copilot-history-v1";
const MAX_ITEMS = 200;

function load() {
  try {
    const raw = localStorage.getItem(KEY);
    return raw ? JSON.parse(raw) : [];
  } catch {
    return [];
  }
}

export function useHistory() {
  const [history, setHistory] = useState(load);

  useEffect(() => {
    try {
      localStorage.setItem(KEY, JSON.stringify(history));
    } catch {
      /* storage full or unavailable: keep in-memory only */
    }
  }, [history]);

  const add = useCallback((results) => {
    const stamped = results.map((r) => ({ ...r, savedAt: new Date().toISOString() }));
    setHistory((prev) => [...stamped, ...prev].slice(0, MAX_ITEMS));
  }, []);

  const clear = useCallback(() => setHistory([]), []);
  return { history, add, clear };
}
