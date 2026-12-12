const ROWS = ["Meets", "Partial", "Gap"];
const COLS = ["Meets", "Partial", "Gap", "INVALID"];

export default function ConfusionMatrix({ matrix }) {
  const max = Math.max(1, ...ROWS.flatMap((r) => COLS.map((c) => matrix[r]?.[c] ?? 0)));
  return (
    <div className="table-scroll">
      <table className="matrix">
        <caption className="sr-only">Confusion matrix: rows are human labels, columns are model predictions</caption>
        <thead>
          <tr>
            <th scope="col">Human ↓ / Model →</th>
            {COLS.map((c) => (
              <th key={c} scope="col">{c}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {ROWS.map((r) => (
            <tr key={r}>
              <th scope="row">{r}</th>
              {COLS.map((c) => {
                const n = matrix[r]?.[c] ?? 0;
                const correct = r === c;
                return (
                  <td
                    key={c}
                    className={correct ? "diag" : "off"}
                    style={{ "--intensity": n / max }}
                  >
                    {n}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
