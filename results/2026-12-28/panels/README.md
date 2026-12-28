# DRIFT qualitative panels

Every image here is a separate panel with no text, at a fixed size, so panels from different
models can be tiled or stacked in an editor without rescaling. Panels of the same kind share
exact pixel geometry: the ego car (dark box, light bar at the nose) is at the same pixel in
every BEV panel, forward is up, right is right; BEV panels cover the full 102.4 m square.

- `selection.json` -- which scenes and why (diverse / best / median / worst by the reference
  model's movable-object IoU over the scored pool, `selection_pool.csv`).
- `legends/` -- legends and colour bars (PNG + PDF). Colour ranges are FIXED across models:
  entropy 0..ln(C) nats, uncertainty-head log-variance -2.0..3.0 (clipped outside).
- `common/scene_N/` -- inputs and ground truth (same for every model).
- `<config>/scene_N/` -- that model's forecast.

Frames: t0 = now (present keyframe), t1 = +0.5 s, ..., t5 = +2.5 s.

Panels: `*_bev_t*` top-down occupancy (highest class in each column wins, so a movable object is
never hidden by static structure); `error_bev_t*` missed / spurious / wrong class;
`*_3d_t*` perspective voxel renders (2x max-pooled, 0.4 m cubes); `entropy_t*` softmax
entropy and `logvar_t*` the uncertainty head, both max over height on the latent grid;
`tracks*` per-object trajectories chained from the flow head exactly as in the ADE/FDE metric
(object masks from ground truth, so they show motion quality, not detection) -- only objects
moving faster than 0.5 m/s are drawn; `*_zoom` is +/-25.6 m around the ego car.
`metrics.json` gives this one scene's IoU and ADE/FDE for captions.
