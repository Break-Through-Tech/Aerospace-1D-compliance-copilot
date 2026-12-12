export default function StatusPill({ health }) {
  let tone = "pending";
  let text = "Connecting…";
  if (health?.static) {
    tone = "pending";
    text = "Static demo · no backend";
  } else if (health?.unreachable) {
    tone = "bad";
    text = "API offline";
  } else if (health && !health.ready) {
    tone = "bad";
    text = "Pipeline not ready";
  } else if (health?.ready) {
    tone = "ok";
    text = `Ready · ${health.clauses_indexed} clauses`;
  }
  return (
    <div className={`status status-${tone}`} title={health?.error ?? ""}>
      <span className="dot" /> {text}
    </div>
  );
}
