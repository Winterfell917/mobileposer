# Repository instructions

- Project placement scope: Apple Watch on left/right wrist; iPhone in left/right
  hand or left/right thigh pocket (8 combinations, including same-side pairs).
  Phone hand placement is not wrist placement. Follow docs/interfaces.md and
  registry/datasets/real_uwb.yaml for versioned label/naming contracts.
- Legacy pocket-only checkpoints, splits and reports
  remain the legacy 4-combination protocol. Do not silently reinterpret their
  labels, slots, metrics or datasets as supporting the 8-combination target.
- Real-data build/train/evaluate_real support explicit versioned 8-combination
  metadata. Synthetic, cascade and historical analyses remain pocket-only.
- The active research code is `mobileposer_research/position`; keep historical
  `experiments/week*` entry points compatible and thin.
- Resolve repository-relative paths through `mobileposer_research.common.paths`.
  Do not add personal absolute paths or new `sys.path`/`parents[N]` hacks.
- Never rebuild an old split by scanning all of `data/raw/real_uwb`. Use the
  frozen subject root and `registry/splits` manifest.
- Do not overwrite runs, checkpoints, caches, metrics, or report assets. New
  experiments need a unique run ID and an experiment-registry entry.
- Preserve feature order, labels, coordinate conventions, units, and checkpoint
  parameter names unless the task explicitly changes the protocol. Record such
  changes in docs and an ADR.
- Large data, checkpoints, processed caches, and generated run outputs stay out
  of Git. Preserve already tracked historical artifacts unless removal is an
  explicit, separately reviewed task.
- Before handing off changes, run `python tools/validate_project_layout.py`,
  `python tools/validate_docs.py`, and relevant dry-run/inference checks.
- The working tree may contain user changes. Do not reset, delete, or reformat
  unrelated files.
