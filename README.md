# Smart UV Canvas v0.11.6

**Creator / Maintainer:** NCU  
**Development assistance:** ChatGPT (OpenAI)  
**License:** GPL-3.0-or-later

This build uses the validated 0.4.7 Auto Align and Rotate code, preserves the v0.3.4 Smart Unwrap, and focuses on packing. Quad and Stitch are **removed from the interface and registration** (their experimental functions remain in source for a future release).

## How to use
1. Enter Mesh Edit Mode, open UV Editor, and turn **UV Sync Selection OFF**.
2. Select one or more UV islands, or a UV vertex/edge/face within each desired island.
3. Set **Tight** for concave-aware shape packing or **Fast** for AABB packing.
4. Optionally enable Rotate, Scale to Fill, Keep Overlap Groups and set Margin.
5. Press **Smart Pack UV**. The selected entire islands are packed and the previous UV selection flags are restored.

**Tight** uses Blender's native `bpy.ops.uv.pack_islands(shape_method='CONCAVE')`; it does not implement a new high-end rectangle-bin-packing engine. **Scale to Fill** uses Blender's pack scaling and may alter texel density. **Keep Overlap Groups** uses Blender's merge-overlap option; it is not a general overlap validator. Pack may be limited by complex topology and may not optimally fill a rectangular texture, particularly 1024 x 4096. Non-square results need direct testing in Blender 5.0/5.2.

**Safety:** Mesh seam flags and the previous UV selection are restored. A snapshot of UV coordinates is restored on exceptions or obviously invalid output. This is still a Beta, so use a copy of your .blend. The pack operation may be slow for numerous islands, and it affects only the active edit mesh. When packing only some islands, Blender does not necessarily avoid other unselected islands already in the same tile.

## Credits
- Creator and maintainer: NCU
- Development assistance: ChatGPT (OpenAI)
- Blender native UV API and community inspiration (including UniV and Mio3 UV); no third-party source code included.

## v0.4.9 Pack Sync Beta
- Smart Pack supports UV Sync ON and OFF. With Sync ON, Mesh Face/Edge/Vertex selection determines which whole UV islands are packed. The Sync state is restored afterwards.
- Padding (px) replaces UV fraction margin. Conversion is conservative based on the shorter canvas side. **On non-square textures this does not mean an exact 2-pixel gap on both axes**; Blender's native pack controls UV-unit margin.
- Enabling Scale to Fill changes texel density uniformly within each native island; avoid manually growing individual islands into narrow gaps.
- Native packing is heuristic, not a guarantee that all remaining spaces can be filled.
- Please test on a copy of your .blend file. The extension has not been runtime-tested in Blender here.


## v0.5.0 Small Island Selection Beta
Two new buttons **Similar** and **Different**. With **UV Sync OFF**, select exactly one reference UV island (one vertex, edge, face or whole island) and set **Max Size (px)**. The filter includes islands whose *longest UV bounding-box dimension* in actual texture pixels is at most that limit. For example a 12x28 px island qualifies at max 32, but a 20x40 px island does not.

**Similar** selects qualifying islands with matching UV face count and approximate pixel area plus *sorted* width/height within the chosen Similarity (%) tolerance. Rotated 90-degree counterparts compare using sorted dimensions; no polygon changes occur. **Different** selects all other qualifying islands. The reference may be larger than the threshold; only candidates are filtered by size. This is a lightweight classification based on pixel size and UV face count, **not a mathematically exact silhouette matching**. Islands with zero/invalid UV area are skipped. All previously selected visible UV elements are deselected and the qualifying islands are selected. No UV coordinate, mesh selection or Seam data are modified. If no matching islands are found, current selection is kept. If UV Sync is ON, the tool refuses to run rather than silently toggling Sync or selecting mesh components.

**Limitation:** The selection workflow has not yet been tested in Blender runtime. On overlapping UV islands, a single click may select more than one reference island. Try on a duplicate .blend. Maximum 250,000 mesh faces processed per operation in this beta.


## 0.5.1 UV Sync Resolver Beta

- **Sync OFF**: original native Align Rotation method retained, unchanged.
- **Sync ON**: Mesh Edge Select mode, select exactly one mesh edge, click Auto Align.
- At a UV seam, each adjacent UV island is rotated independently toward its own horizontal UV-edge alignment (this intentionally affects both islands).
- Selected UV edge already horizontal: no change; warns rather than transforming unrelated UV islands.
- Full UV snapshot is restored on validation failures. Vertex/edge/face selection, seams and mesh topology are not modified.
- Separate original `uv_selection.py` is authored for this project; UniV source code is not included.
- **Beta limitation**: Sync ON uses a custom pixel-space horizontal align implementation; Sync OFF retains Blender native operator, so some edge orientation choices can differ.
- Currently supports one active edit Mesh object; test on a saved copy in Blender 5.0.


## v0.5.3: Single-island UV Sync Align (beta)
UV Sync ON now uses a valid Blender per-loop UV-edge selection to target a single UV island. Seam edges with ambiguous selection are rejected without changing UVs. UV Sync OFF and the confirmed Set Canvas workflow remain unchanged. See `SYNC_ALIGN_TESTS.md`.


### v0.5.4 Sync Align axis correction
Sync ON now aligns the selected UV edge to the **nearest pixel-space U/V axis**, rather than always forcing horizontal. This preserves predominantly vertical strips. Sync OFF behavior remains unchanged. See `ALIGN_ORTHOGONAL_TESTS.md`.


## Selection Memory (Beta)
In UV Sync ON + Mesh Edge Select, click one UV edge, then click Auto Align Edge. The listener remembers only ordinary unambiguous edge clicks, never changes Blender selection, and verifies the selected Mesh Edge when Align is pressed. The native resolver is used as fallback. See SELECTION_MEMORY_TESTS.md.


## Smart Straight (v0.5.8 Beta)
Select 2 or more connected UV edges in one open chain, then click **Smart Straight (Pin + Relax)**. The selected chain is straightened in active canvas pixel space and temporarily pinned while Blender performs angle-based UV unwrap on only that island. Existing pins and selection are restored. On ambiguous seams with UV Sync ON, use Sync OFF UV Edge Select until validated. See STRAIGHT_TESTS.md.


## 0.6.0 Smart Straight Pixel-Aware Beta

Smart Straight defaults to pixel-aware relax, sharing Smart Unwrap's pixel-space measurement and distortion guard. Legacy native relaxation can be selected in F9 > Relax Solver for testing. No automatic texel density scaling is applied, so manually straightened pins remain fixed. See PIXEL_AWARE_STRAIGHT_TESTS.md.


## v0.7.4 Orientation & Base Color Preview Beta
- Preserve selected multi-face UV island orientation after native Smart Unwrap using pixel-space rigid alignment; UV density and the existing solver are unchanged.
- Checker Preview now traces the connected Principled Base Color Image Texture and uses its resolution for temporary per-material-slot checker preview. If absent/ambiguous, fall back to current UV Canvas.
- Set Canvas, material assignment, Get/Set Pixel, Straight, Align remain unchanged. No automatic material replacement during Smart Unwrap.

## Version 0.7.9 beta
Unfold U/V: fix edge-anchor solve direction; see UNFOLD_079_TESTS.md.


## Version 0.8.0 beta
Adaptive safety for Unfold U/V. Refer to UNFOLD_080_TESTS.md.


## v0.8.1 Beta
New mesh-edge based Unfold U/V. See UNFOLD_081_TESTS.md.
