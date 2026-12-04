# Product friction log (feedback for our company)

| date | stage | product | friction | workaround |
|---|---|---|---|---|
| 2026-12-04 | 4 | noulxp 0.5.0 × laya 0.5.12 | `noulxp[laya]` pins laya==0.3.5; with laya 0.5.12 the default request set fails `noulxp check` on r51 (laya refuses empty `instructions`, the ONNX runtime answers) | install noulxp without the `laya` extra; resolve r51 in Stage 7 |
| 2026-12-04 | 4 | laya 0.5.12 | `laya.train.resolve_checkpoint_dir` / `load_checkpoint` take no Hub `revision`, so a base checkpoint cannot be pinned | our `resolve_base` calls `snapshot_download(revision=...)` with laya's file list |
| 2026-12-04 | 4 | laya 0.5.12 | `train_model` hard-codes fp16 autocast + GradScaler (bf16 not selectable) and has no per-step hook | own loop reusing laya's pieces |
