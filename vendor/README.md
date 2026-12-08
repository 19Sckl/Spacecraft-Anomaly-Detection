# vendor/

Reference implementation kept for verification, **not** used by the pipeline.

## `telemanom_errors.py`

`telemanom/errors.py` from the NASA JPL Telemanom project

* upstream: <https://github.com/khundman/telemanom>
* licence: Caltech/JPL (see `LICENSE.txt` in this directory)
* purpose: the "reference oracle" in `scripts/discrepancy_report.py`, which runs
  the *original* algorithm on the same bundled predictions as this repo's stack
  and diffs the per-channel TP/FP/FN. That is how the README can claim the two
  agree on all 82 channels.

The file is a **verbatim** copy of the upstream source. It is not imported at
runtime and it is not on any hot path — `scripts/discrepancy_report.py` loads it
with `exec` after applying two textual compatibility shims, so the vendored file
stays byte-identical to upstream and the patch is visible in review.

### The exact shims (NumPy >= 2 compatibility)

1. In-place sort of an array of float indices is invalid on modern NumPy:

   ```python
   # upstream
   i_to_remove[::-1].sort()
   # shim
   i_to_remove = np.sort(i_to_remove.astype(int))[::-1]
   ```

2. `np.argwhere` returns a 2-D array which no longer broadcasts into `np.delete`:

   ```python
   # upstream
   i_to_remove = np.append(i_to_remove, np.argwhere(
       E_seq_max == E_seq_max_sorted[i]))
   # shim
   i_to_remove = np.append(i_to_remove, np.flatnonzero(E_seq_max == E_seq_max_sorted[i]))
   ```

3. `more_itertools.consecutive_groups` is replaced by a 4-line stub so the repo
   does not need the dependency (`scripts/discrepancy_report.py`).

4. `os.path.join` is temporarily redirected so the original code's
   `np.save('data/<run_id>/...')` writes into a temp directory instead of the
   repo (the same module-level monkeypatch is applied and undone around each
   channel).

With those four changes the upstream algorithm reproduces the behaviour reported
in `results/analysis/discrepancy_report.md`.
