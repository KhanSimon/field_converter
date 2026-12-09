"""Controlled neighbor-observation experiment (Simon, Priority 2, 2026-11-03).

Condition A ("neighbors"): the TCN sees the true observations of the frames
around the supervised centre frame.
Condition B ("center_repeat"): the TCN sees the centre-frame observation
repeated over the whole window; no other frame is ever read.

Both conditions share the architecture, the per-frame features, the train-derived
normalization, the centre-frame-only position loss and the centre-frame-only
evaluation (one window per evaluated frame, no overlap averaging).

This package is a separate code path: it does not change the behaviour of
``field_converter.training.train_root_tcn`` or any existing dataset/trainer.
See docs/control_neighbors_2026-11-03/PROTOCOL.md.
"""

CONDITIONS = ("neighbors", "center_repeat")
