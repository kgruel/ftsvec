# The parity lane

The library's search judged against siftd's own, on a frozen copy of a real
siftd corpus. This lane is opt-in. The default run skips it, needs no siftd and no
snapshot, and still passes.

```bash
SIFTD_SRC=~/code/siftd FROZEN=/path/to/frozen ./dev parity
```

- `SIFTD_SRC` is a siftd checkout. It is only read: `./dev parity` builds a wheel
  from it, offline, into `.parity-venv`. Delete that directory to rebuild after the
  checkout changes. Setting `SIFTD_PYTHON` to a Python that already has siftd
  installed skips the build.
- `FROZEN` is a directory holding `data/siftd.db`, `data/embeddings.db` and
  `data/embeddings.vectors.{f32,rows}`. These files are only read. The lane copies
  the embeddings files to a scratch directory first, under `PARITY_SCRATCH` or the
  system temp directory; `PARITY_KEEP=1` keeps that directory afterwards. It links
  `siftd.db` there too (a copy when a link cannot reach), so the `-wal` and `-shm`
  files siftd's read-only opens create land in scratch, never beside `FROZEN`.
- The siftd process runs with `HOME` and every `XDG_*_HOME` pointing at empty
  scratch directories. It is called with explicit paths and never embeds anything.
- `OPENBLAS_NUM_THREADS` (and `OMP_`/`MKL_`) pass to the siftd side too, so both
  sides are timed alike. On a loaded machine, set `OPENBLAS_NUM_THREADS=1` for steady
  latencies.
- The report is a JSON file at `PARITY_REPORT`, or `ftsvec-parity-report.json` in
  the temp directory. It holds verdict counts, examples, latencies and the
  adoption numbers.

## What it checks

| Test | Claim |
|---|---|
| `test_adoption_embeds_nothing` | Adopting siftd's index (`adopt.py`) maps every conversation with zero embed calls. The store's rows equal siftd's sidecar rows bit for bit. |
| `test_search_matches_siftd` | 340 queries × both fusions. Every difference from siftd's `hybrid_search` falls in an approved class, and a check shows it does. |
| `test_search_latency` | Best-of-three search latency on the frozen index, next to siftd's own. |
| `test_deleting_a_doc_does_not_scan_and_snippets_survive` | Note 05 §7. No statement in a per-doc delete scans an index table. Snippets still work after 100 deletes. The latency is compared with siftd's shape, an FTS5 table with an UNINDEXED conversation column. |
| `test_chunker_change_keeps_vectors` | Note 05 §7. Re-chunking 100 docs embeds only the new texts. Unchanged texts keep their vectors. |

The `lane` fixture's teardown also checks that `FROZEN/data` holds the same
files, with the same sizes and mtimes, as before the lane.

There is no model and no network, so the queries come from the corpus itself:

- the query vector is a stored chunk's vector;
- the keywords are one to three words drawn from that chunk's text.

siftd is called below its embedder, through a backend that returns that vector.
The queries break down as:

- 200 at n=10;
- 40 at n=25;
- 10 at n=100;
- 10 whose keyword matches nothing;
- 40 scoped to a workspace through siftd's own workspace filter;
- 40 whose keywords come from another conversation than the query vector, so the
  keyword and vector sides disagree (every other query's own chunk matches both).

## The approved classes

Every class is backed by checks, which are listed in `test_parity.py`. The main
ones are three:

1. siftd's own input lists, passed through the library's fusion code, reproduce
   siftd's result.
2. The library's lists equal siftd's, apart from the stated cause.
3. Where the library departs from siftd by design, siftd's side computes what the
   library's rule gives from siftd's own tables and functions, and the library
   must match it. No list, pool or score is taken from the library. The one rule
   siftd has no counterpart for, narrow taking new docs only past siftd's horizon
   of n selections, is checked by running the library's `mmr` on siftd's deep pool;
   the default suite pins that rule.
   - Narrow: the recall under the library's rule (within the scope, `max(40, n)`
     wide, ties at the cut named), siftd's own narrow engine over that recall, and
     `search_similar` over it deepened fourfold as the library deepens. The
     library's recall, its first selections and its pool must equal these, and
     the library's MMR continued over siftd's deep pool must give its whole list.
   - RRF: both of siftd's lists at 1,200 and 4,800 deep. Where the library
     deepens, its lists must equal siftd's at that depth, and fusing siftd's must
     give the library's list.

| Class | Cause | Source |
|---|---|---|
| `ties` | Equal cosines and equal fused scores are ordered by `(doc, chunk ord)`, not by chunk ULID or row. | review fix 9 |
| `rounding` | Cosines within 1e-6 of each other: siftd scores its sidecar and the library its deduplicated store, so multithreaded BLAS rounds a row differently. Rarer with `OPENBLAS_NUM_THREADS=1`, where a few remain in the deeper narrow pools. | arithmetic |
| `content-addressed` | Seven chunks repeat an earlier text but have a stored vector up to 4e-4 away. The store keeps one vector per text. | the design |
| `extended` | siftd stops short of n conversations. The library goes on to n: narrow continues MMR, and RRF deepens its lists. The tail is checked against siftd's deeper pool or lists (check 3). | review fix 8 |
| `recall-scales` | For n > 40, narrow recalls n docs where siftd recalls 40. | review fix 8 |
| `scoped-recall` | Narrow recalls within the scope. siftd recalls globally, then intersects the result with the scope. | design §10, **needs the owner** |

A verdict can combine classes, for example `ties+extended`. Any other difference
counts as `unexplained` and fails the lane.
