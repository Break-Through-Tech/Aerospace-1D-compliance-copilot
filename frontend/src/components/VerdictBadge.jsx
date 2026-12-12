const LABELS = { Meets: "Meets", Partial: "Partial", Gap: "Gap", ERROR: "Failed" };

export default function VerdictBadge({ verdict }) {
  const key = verdict ?? "ERROR";
  // Text label + color, so meaning never depends on color alone.
  return <span className={`badge badge-${key.toLowerCase()}`}>{LABELS[key] ?? key}</span>;
}
