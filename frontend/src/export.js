function download(name, content, type) {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  link.click();
  URL.revokeObjectURL(url);
}

const csvCell = (value) => `"${String(value ?? "").replaceAll('"', '""')}"`;

export function exportJson(results) {
  download("compliance-audit.json", JSON.stringify(results, null, 2), "application/json");
}

export function exportCsv(results) {
  const header = ["requirement", "verdict", "cited_clause", "missing_elements", "rationale", "error", "mode"];
  const rows = results.map((r) => [
    r.requirement_text,
    r.verdict?.verdict ?? "ERROR",
    r.verdict?.clause_id ?? "",
    (r.verdict?.missing_elements ?? []).join("; "),
    r.verdict?.rationale ?? "",
    r.error ?? "",
    r.mode,
  ]);
  const body = [header, ...rows].map((row) => row.map(csvCell).join(",")).join("\n");
  download("compliance-audit.csv", body, "text/csv");
}
