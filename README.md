# ftsvec

Keyword search (SQLite FTS5) and vector search over one application's documents,
fused into one ranked list with one hit per document. Each search also reports
what its list could not cover.

- The index is disposable and lives in your SQLite database. You own the transactions.
- Vectors live in a durable, content-addressed `VectorStore`. You supply the `Embedder`.
- Two fusions: `"narrow"` (keyword recall, then MMR) and `"rrf"` (reciprocal-rank fusion).
- Every search returns `(hits, remainder)`, and the `Remainder` says what ran and why.

## Install

Requires Python 3.12+ and NumPy 2.0+. ftsvec ships no embedders or network clients.

```bash
pip install ftsvec
```

## Example

```python runnable
import sqlite3
from collections.abc import Sequence
from pathlib import Path
import numpy as np
import ftsvec


class DemoEmbedder:  # replace with your HTTP or local embedding client
    identity = "demo/bow:v1:dim=8"

    def embed(self, texts: Sequence[str], role: ftsvec.Role) -> np.ndarray:
        vecs = np.zeros((len(texts), 8), dtype=np.float32)
        for i, text in enumerate(texts):
            for word in text.lower().split():
                vecs[i, sum(word.encode()) % 8] += 1.0
        return vecs


conn = sqlite3.connect("app.db")
ix = ftsvec.Index.ensure_schema(conn)          # creates searchidx_* tables once
units = [
    ftsvec.Unit("title", "Lanterns over the harbour"),
    ftsvec.Unit("body/0", "Fog rolled past the breakwater at dusk."),
]
ix.put("post/1", units, ftsvec.window(units))  # whole-doc replace, inside your transaction
conn.commit()                                  # ftsvec never commits

store = ftsvec.VectorStore(Path("vectors"), DemoEmbedder())
ix.embed_missing(store)                        # embeds only texts the store lacks
conn.commit()

hits, rem = ftsvec.search(ftsvec.Index(conn), "harbour lanterns", n=10, store=store, fusion="rrf")
```

For keyword-only search, omit `store`.

## Documentation

- [Guide](https://github.com/kgruel/ftsvec/blob/v0.2.0/docs/guide.md): use ftsvec in an application.
- [API reference](https://github.com/kgruel/ftsvec/blob/v0.2.0/docs/api.md): every public name.
- [Design](https://github.com/kgruel/ftsvec/blob/v0.2.0/DESIGN.md): grammar, fusion, formats, concurrency, caveats.
- [Roadmap](https://github.com/kgruel/ftsvec/blob/v0.2.0/ROADMAP.md): open defects, next work, non-goals.

## License

MIT. Copyright (c) 2026 Kyle Gruel.
