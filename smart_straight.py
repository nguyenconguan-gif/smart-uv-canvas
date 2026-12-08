"""Smart Straight, independent module for Smart UV Canvas.
Original implementation: NCU with ChatGPT (OpenAI) assistance.
No UniV source code used. All temporary selections and UV pins are restored.
"""
import bpy
import bmesh
from bpy.props import BoolProperty, EnumProperty, FloatProperty
from math import hypot, isfinite
from mathutils import Vector


def _point_key(loop, layer):
    u = loop[layer].uv
    return (loop.vert.index, round(u.x, 7), round(u.y, 7))


def _selected_uv_edges(context, bm, layer, island, reference, *, vertex_mode=False):
    """Resolve edges of a selected UV-vertex chain within ONE UV island.

    Vertex Select is fundamentally a selection of *points*, not BMEdges.
    In Sync ON, Blender's per-UV-loop flags may represent only part of the
    Mesh vertex selection.  Never accept such a partial chain without testing
    its topology; fall back to the actual selected Mesh vertices when needed.
    """
    from . import _uv_selection
    sync = bool(context.scene.tool_settings.use_uv_select_sync)
    valid = bool(getattr(bm, 'uv_select_sync_valid', False))

    # Collect every logical UV point and edge of this island, regardless of
    # how many BMLoops represent the same welded UV point.
    logical_edges = {}
    edge_representations = {}
    uv_selected = set()
    mesh_selected = set()
    for face in island:
        if face.hide:
            continue
        for lp in face.loops:
            if lp.edge.hide:
                continue
            a = _point_key(lp, layer)
            b = _point_key(lp.link_loop_next, layer)
            if a == b:
                continue
            key = tuple(sorted((a,b)))
            logical_edges.setdefault(key, lp)
            edge_representations.setdefault(key, []).append(lp)
            if vertex_mode:
                for corner, point in ((lp, a), (lp.link_loop_next, b)):
                    if corner.vert.select and not corner.vert.hide:
                        mesh_selected.add(point)
                    # With sync ON, do not trust a leftover UV flag on a
                    # vertex that Blender does not currently mark selected.
                    if _uv_selection(corner, layer)[0] and (not sync or corner.vert.select):
                        uv_selected.add(point)

    if vertex_mode:
        def selected_edges(points):
            return {key:lp for key,lp in logical_edges.items()
                    if key[0] in points and key[1] in points}

        if not sync:
            return selected_edges(uv_selected)
        by_mesh = selected_edges(mesh_selected)
        if not valid:
            return by_mesh
        by_uv = selected_edges(uv_selected)
        # Only trust per-loop flags when they describe a complete chain.
        # A few stale/incomplete flags previously prevented valid vertex
        # chains from working, even with a correctly selected Mesh chain.
        if by_uv:
            try:
                _find_chain(by_uv, allow_one_edge=True)
                if len(by_uv) >= len(by_mesh):
                    return by_uv
                # Prefer the complete selection when both form chains.
                try:
                    _find_chain(by_mesh, allow_one_edge=True)
                    return by_mesh
                except ValueError:
                    return by_uv
            except ValueError:
                pass
        return by_mesh

    selected = {}
    for key, lp in logical_edges.items():
        # A UV edge can occur twice (on both sides of a face boundary).
        # Check all representations, not only the first dictionary entry.
        representatives = edge_representations[key]
        if sync:
            if any(loop.edge.select and
                   (not valid or _uv_selection(loop, layer)[1]) for loop in representatives):
                selected[key] = lp
        elif any(_uv_selection(loop, layer)[1] for loop in representatives):
            selected[key] = lp
    if not selected and reference is not None:
        for key, lp in logical_edges.items():
            if lp.edge == reference.edge and lp.edge.select:
                selected[key] = lp
    return selected


def _find_chain(selected, *, allow_one_edge=False):
    """Require one open, non-branching UV edge chain with 2+ edges."""
    adjacency = {}
    for (a,b), lp in selected.items():
        adjacency.setdefault(a, []).append(b)
        adjacency.setdefault(b, []).append(a)
    if len(selected) < (1 if allow_one_edge else 2):
        raise ValueError('Select at least two adjacent UV vertices, or two connected UV edges.')
    if any(len(v)>2 for v in adjacency.values()):
        raise ValueError('Straight needs a non-branching chain; remove forks.')
    ends = [k for k,n in adjacency.items() if len(n)==1]
    if len(ends)!=2:
        raise ValueError('Straight needs an open chain, not a closed loop or disconnected edges.')
    chain = [ends[0]]
    visited = set()
    prior = None
    current = ends[0]
    while True:
        nexts = [n for n in adjacency[current] if n != prior]
        if not nexts: break
        if len(nexts)!=1: raise ValueError('Branching UV edge chain.')
        target = nexts[0]
        edge = tuple(sorted((current,target)))
        if edge in visited: raise ValueError('Cyclic chain cannot be straightened.')
        visited.add(edge)
        chain.append(target)
        prior, current = current, target
    if len(visited) != len(selected):
        raise ValueError('Selected UV edges must form one continuous chain.')
    return chain


def _straight_positions(chain, width, height):
    """Axis-snap selected UV chain to U or V, with no global rescaling.

    Axis is chosen from the total pixel-space displacement, but the output
    is EXACTLY horizontal or vertical in the UV Editor. Distances along the
    original chain define *relative* spacing; its original axis extent is
    retained to avoid inflating a narrow strip.
    """
    pts = [Vector((x[1] * width, x[2] * height)) for x in chain]
    segments = [(b-a).length for a,b in zip(pts,pts[1:])]
    total = sum(segments)
    if total <= 1e-8:
        raise ValueError('Selected chain has no pixel-space length.')
    dx = pts[-1].x - pts[0].x
    dy = pts[-1].y - pts[0].y
    if abs(dx) < 1e-5 and abs(dy) < 1e-5:
        raise ValueError('Chain endpoints overlap. Please select an open path with different endpoints.')
    horizontal = abs(dx) >= abs(dy)
    # The average position of the original chain is the new line position.
    # This prevents one endpoint from dragging the full island away.
    orthogonal = sum(p.y if horizontal else p.x for p in pts) / len(pts)
    along0 = pts[0].x if horizontal else pts[0].y
    extent = dx if horizontal else dy
    output = {}
    walked = 0.0
    for i,key in enumerate(chain):
        if i: walked += segments[i-1]
        along = along0 + extent * walked / total
        q = (along, orthogonal) if horizontal else (orthogonal, along)
        output[key] = (q[0]/width, q[1]/height)
    return output


def _straight_pixel_space(context, settings):
    """Current UV editor image wins. No image means UV unit square (1:1).

    A committed Canvas carries logical dimensions even if its preview image
    was downsampled to fit Blender memory. Pending Width/Height never apply.
    """
    from . import _is_canvas, _valid_external_image
    img = context.area.spaces.active.image if context.area and context.area.type == 'IMAGE_EDITOR' else None
    if _valid_external_image(img):
        return float(img.size[0]), float(img.size[1]), 'Texture'
    if _is_canvas(img):
        return (float(img.get('smart_uv_target_width', img.size[0])),
                float(img.get('smart_uv_target_height', img.size[1])), 'Canvas')
    return 1.0, 1.0, 'UV 1:1'


def _guided_relax_prepared(graph, key_loops, originals, fixed, width, height,
                           iterations=180, spring=0.035, strength=1.0):
    """Pixel-space anchored edge-vector relaxation (independent UV island).

    Minimize sum over edges of |(p_i-p_j) - (p0_i-p0_j)|^2 plus a
    small positional spring toward p0, while fixed UV points remain pinned.
    Compared with displacement diffusion, edge-vector fitting reflows the
    whole island and preserves relative quad widths without a global scale.
    All coordinates are in image pixels to respect non-square textures.
    """
    w, h = float(width), float(height)
    if w <= 0 or h <= 0:
        raise ValueError('Invalid pixel dimensions for Smart Straight.')
    original = {}
    current = {}
    for key, loops in key_loops.items():
        old = originals[loops[0]]
        now = loops[0][graph['layer']].uv
        original[key] = Vector((old.x * w, old.y * h))
        current[key] = Vector((now.x * w, now.y * h))

    neighbors = graph['neighbors']
    movable = [key for key in key_loops if key not in fixed]
    # A small positional spring keeps remote UVs near their starting place,
    # but allows the neighboring quad strips to adapt to pinned anchors.
    for _ in range(iterations):
        max_step = 0.0
        for key in movable:
            adjacent = neighbors.get(key, ())
            if not adjacent:
                continue
            target = Vector((0.0, 0.0))
            for other in adjacent:
                # Preserve the original edge vector in pixel coordinates.
                target += current[other] + (original[key] - original[other])
            target += original[key] * spring
            target /= (len(adjacent) + spring)
            step = (target - current[key]) * 0.85
            current[key] += step
            max_step = max(max_step, step.length)
        if max_step < 1e-5:
            break
    for key in movable:
        p0 = original[key]
        adjusted = p0 + (current[key] - p0) * strength
        if not all(isfinite(v) for v in adjusted):
            raise ValueError('Smart Straight Relax produced non-finite UV values.')
        new_uv = (adjusted.x / w, adjusted.y / h)
        for lp in key_loops[key]:
            lp[graph['layer']].uv = new_uv


def _prepare_guided_graph(island, layer, snapshot):
    """Build topology from original UV seams, before moving any anchors."""
    def original_key(lp):
        uv=snapshot[lp]
        return (lp.vert.index, round(uv.x, 7), round(uv.y, 7))
    key_loops={}
    neighbors={}
    for face in island:
        for lp in face.loops:
            key=original_key(lp)
            key_loops.setdefault(key, []).append(lp)
            neighbors.setdefault(key, set())
            next_key=original_key(lp.link_loop_next)
            neighbors.setdefault(next_key, set())
            if key != next_key:
                neighbors[key].add(next_key)
                neighbors[next_key].add(key)
    return {'layer':layer,'neighbors':neighbors}, key_loops


def _constrained_island_unwrap(context, obj, bm, layer, island, snapshot, anchors,
                               all_loops, width, height, correct_aspect):
    """Experimental pin-constrained Blender unwrap on exactly one UV island.

    Uses an explicit pixel-aspect transform before and after unwrap.  This
    implements only the anchored relax stage, NOT the public Smart Unwrap
    operator (whose selected-face/texel-density workflow must stay intact).
    Other islands are restored from snapshot unconditionally by the caller.
    """
    from . import _set_uv_selection
    ts = context.scene.tool_settings
    target_faces = set(island)
    ts.use_uv_select_sync = False
    # Convert normalized UV into a pixel-proportional coordinate system.
    # Preserve image-space distances when W != H without applying a global
    # post-unwrap scale to the target island.
    aspect = float(width) / float(height) if correct_aspect and height else 1.0
    if aspect <= 0.0:
        raise ValueError('Invalid texture aspect ratio.')
    for lp in all_loops:
        if lp.face not in target_faces:
            lp[layer].pin_uv = True
        elif lp in anchors:
            lp[layer].pin_uv = True
        if lp.face in target_faces and aspect != 1.0:
            lp[layer].uv.x *= aspect
    for face in bm.faces:
        chosen = face in target_faces
        face.select_set(chosen)
        for lp in face.loops:
            _set_uv_selection(lp, layer, chosen, chosen)
    bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
    result = bpy.ops.uv.unwrap(method='ANGLE_BASED', fill_holes=True,
                               correct_aspect=False, margin=0.0)
    if 'FINISHED' not in result:
        raise ValueError('Constrained Unwrap did not complete.')
    if aspect != 1.0:
        for face in island:
            for lp in face.loops:
                lp[layer].uv.x /= aspect
    for lp, value in anchors.items():
        lp[layer].uv = value
    for lp, old in snapshot.items():
        if lp.face not in target_faces:
            lp[layer].uv = old


def _area_of_uv_face(face, layer, snapshot=None):
    pts = [snapshot[lp] if snapshot is not None else lp[layer].uv
           for lp in face.loops]
    return 0.5 * sum(a.x * b.y - b.x * a.y for a, b in
                     zip(pts, pts[1:] + pts[:1]))


class SMARTUV_OT_smart_straight(bpy.types.Operator):
    bl_idname = 'smart_uv.smart_straight'
    bl_label = 'Smart Straight (Reflow Beta)'
    bl_description = 'Straighten a selected UV edge or vertex chain to U/V and reflow unpinned UVs in pixel space'
    bl_options = {'REGISTER','UNDO'}

    relax: BoolProperty(name='Relax Surrounding UV', default=True,
                        description='Spread the selected chain displacement into unpinned UV points without scaling the island')

    relax_strength: FloatProperty(
        name='Relax Strength', default=1.0, min=0.0, max=1.0,
        description='How strongly unpinned UVs reflow around the straightened chain',
    )

    relax_solver: EnumProperty(
        name='Relax Solver',
        description='Compare anchored reflow, constrained unwrap, or legacy relax',
        items=[
            ('SMART', 'Smart Reflow (Pixel-Aware)', 'Relax unpinned UVs using anchored edge-vector fitting in physical pixel space'),
            ('CONSTRAINED', 'Constrained Unwrap (Experimental)', 'Pin the straight chain, unwrap only its island using canvas-aware geometry; restore all other islands'),
            ('NATIVE', 'Native Relax (Legacy)', 'Original angle-based unwrap, available for comparison'),
        ],
        default='CONSTRAINED',
    )

    correct_aspect: BoolProperty(
        name='Correct Aspect', default=True,
        description='Use the displayed texture or committed Canvas dimensions for straightening and reflow; OFF uses UV 1:1',
    )

    @classmethod
    def poll(cls, context):
        return (context.area is not None and context.area.type == 'IMAGE_EDITOR'
                and context.edit_object is not None and context.edit_object.type == 'MESH'
                and context.edit_object.mode == 'EDIT')

    def execute(self, context):
        from . import _tool_context, _islands, _all_uv_snapshot, _uv_selection, _set_uv_selection
        from .uv_selection_v057 import (resolve_picked_target, resolve_picked_vertex,
                                        resolve_vertex_region)
        obj = None
        snapshot = None
        original_pin = original_uvsel = original_sync = None
        verts = edges = faces = None
        try:
            obj,bm,layer,st,_,_ = _tool_context(context)
            # Unlike the legacy tool_context, use active Texture Canvas sizing.
            w,h,pixel_source = _straight_pixel_space(context,st)
            if not self.correct_aspect:
                w,h,pixel_source = 1.0,1.0,'UV 1:1 (aspect OFF)' 
            groups = _islands(bm,layer)
            ts = context.scene.tool_settings
            sync = bool(ts.use_uv_select_sync)
            if sync:
                if ts.mesh_select_mode[1]:
                    vertex_mode = False
                elif ts.mesh_select_mode[0]:
                    vertex_mode = True
                else:
                    raise ValueError('With UV Sync ON, use Mesh Vertex or Edge Select.')
            else:
                if ts.uv_select_mode == 'EDGE':
                    vertex_mode = False
                elif ts.uv_select_mode == 'VERTEX':
                    vertex_mode = True
                else:
                    raise ValueError('With UV Sync OFF, use UV Vertex or Edge Select.')
            # Selection Memory is edge-specific.  In Vertex Select, using the
            # edge-pick validator would falsely invalidate a legitimate pick.
            # Prefer per-corner UV flags and only consult memory if available.
            picked_vertex = resolve_picked_vertex(obj,bm,layer,groups) if (sync and vertex_mode) else None
            boxed_vertex = resolve_vertex_region(obj,bm,layer,groups) if (sync and vertex_mode and not picked_vertex) else None
            picked = resolve_picked_target(
                obj, bm, layer, groups, validate_selection=not vertex_mode
            ) if (sync and not vertex_mode) else None
            # A remembered edge belongs to the current vertex selection only
            # when its endpoints are selected. This prevents an old click from
            # steering a new Vertex Straight action to the wrong island.
            if picked and vertex_mode:
                ref = picked[0][1]
                if not (ref.vert.select and ref.link_loop_next.vert.select):
                    picked = None
            face_to_i = {f:i for i,g in enumerate(groups) for f in g}
            candidate_by_island = {}
            for i,group in enumerate(groups):
                candidate_by_island[i] = _selected_uv_edges(context,bm,layer,group,
                    picked[0][1] if picked and picked[0][0] is group else None,
                    vertex_mode=vertex_mode)
            possible = [i for i,d in candidate_by_island.items() if d]
            # Virtual-Edge Chain: in Vertex mode only edges with BOTH
            # endpoint vertices selected are candidates. The selection is
            # read fresh, not changed from vertex to edge select in Blender.
            # Prioritize a unique island whose *UV corner* flags describe
            # the complete selection (Blender 5.x UV Sync). This matters at
            # Mesh seams, where selected mesh vertices occur in both islands.
            uv_unique = None
            if vertex_mode and sync and bool(getattr(bm, 'uv_select_sync_valid', False)):
                uv_rank = []
                for i in possible:
                    g = groups[i]
                    uv_points = set()
                    for f in g:
                        for lp in f.loops:
                            if lp.vert.select and _uv_selection(lp, layer)[0]:
                                uv_points.add(_point_key(lp, layer))
                    uv_edges = {key: lp for key, lp in candidate_by_island[i].items()
                                if key[0] in uv_points and key[1] in uv_points}
                    try:
                        _find_chain(uv_edges, allow_one_edge=True)
                        uv_rank.append((len(uv_edges), i))
                    except ValueError:
                        pass
                if uv_rank:
                    uv_rank.sort(reverse=True)
                    if len(uv_rank) == 1 or uv_rank[0][0] > uv_rank[1][0]:
                        uv_unique = uv_rank[0][1]
            if not possible:
                raise ValueError('No selected UV chain. Vertex mode: select 3+ connected points along one path; Edge mode: select 2+ connected edges.')
            # A fresh Box Select is authoritative over older click memory.
            # A normal Shift-click uses the persistent island anchor instead.
            if uv_unique is not None:
                target_i = uv_unique
            elif boxed_vertex and face_to_i[boxed_vertex[0][0]] in possible:
                target_i = face_to_i[boxed_vertex[0][0]]
            elif picked_vertex and face_to_i[picked_vertex[1].face] in possible:
                target_i = face_to_i[picked_vertex[1].face]
            elif picked and face_to_i[picked[0][1].face] in possible:
                target_i = face_to_i[picked[0][1].face]
            elif picked and not vertex_mode:
                raise ValueError('Stored edge no longer matches current UV selection.')
            elif len(possible)==1:
                target_i=possible[0]
            else:
                # Avoid arbitrary island selection when Sync joins UV seams.
                raise ValueError('Several UV islands match this vertex selection. Deselect all, select a point on the desired UV island, then add points or Box Select. No UVs changed.')
            island=groups[target_i]
            selected=candidate_by_island[target_i]
            chain=_find_chain(selected, allow_one_edge=vertex_mode)
            targets=_straight_positions(chain,w,h)
            snapshot=_all_uv_snapshot(bm,layer)
            guided_graph, guided_key_loops = _prepare_guided_graph(island, layer, snapshot)
            # Smart Unwrap's distortion metric uses physical pixels (w,h),
            # not square UV normalized coordinates. Save baseline before edits.
            from . import _group_edge_density_spread
            unit_scale = max(float(context.scene.unit_settings.scale_length), 1e-10)
            before_spread = _group_edge_density_spread(
                island, obj, layer, w, h, unit_scale, snapshot)

            all_loops=list(snapshot)
            original_pin={lp:bool(lp[layer].pin_uv) for lp in all_loops}
            original_uvsel={lp:_uv_selection(lp,layer) for lp in all_loops}
            original_sync=sync
            verts={v:v.select for v in bm.verts}
            edges={e:e.select for e in bm.edges}
            faces={f:f.select for f in bm.faces}
            island_set=set(island)
            # Only existing UV corners of the chosen island with matching mesh
            # vertex + UV coordinates are moved. No adjacent island is moved.
            anchor_loops = {}
            fixed_keys=set(chain)
            for key,loops_for_key in guided_key_loops.items():
                if any(original_pin[lp] for lp in loops_for_key):
                    fixed_keys.add(key)
            for face in island:
                for lp in face.loops:
                    key=_point_key(lp,layer)
                    if key in targets:
                        anchor_loops[lp] = key
                        lp[layer].uv=targets[key]
                        lp[layer].pin_uv=True
            bmesh.update_edit_mesh(obj.data,loop_triangles=False,destructive=False)
            if self.relax and self.relax_solver == 'SMART':
                # Anchored displacement-based relaxation. No native unwrap,
                # no rescaling of the island, no temporary mesh selection.
                _guided_relax_prepared(
                    guided_graph, guided_key_loops, snapshot, fixed_keys, w, h, strength=self.relax_strength)
                # exact UV anchors even if solver rounding causes a deviation
                for lp,key in anchor_loops.items():
                    lp[layer].uv=targets[key]
            if self.relax and self.relax_solver == 'CONSTRAINED':
                # Compare with custom Reflow. Entire selected island is the
                # solve domain, selected chain is pinned, other islands are
                # protected and restored exactly.
                fixed_values = {lp: lp[layer].uv.copy() for lp in anchor_loops}
                for lp in all_loops:
                    if lp.face in island_set and original_pin[lp]:
                        fixed_values.setdefault(lp, lp[layer].uv.copy())
                _constrained_island_unwrap(
                    context, obj, bm, layer, island, snapshot,
                    fixed_values, all_loops, w, h, self.correct_aspect)
            if self.relax and self.relax_solver == 'NATIVE':
                # IMPORTANT: Pin anchors and selection are temporary. Native
                # Blender unwrap works only on the selected island while Sync
                # is temporarily OFF; other islands' UVs are restored exactly.
                ts.use_uv_select_sync=False
                # Hard isolation: pin every corner outside the intended island
                # while native Unwrap runs, in addition to selecting only the
                # target faces. Restore these pins in finally below.
                for lp in all_loops:
                    if lp.face not in island_set:
                        lp[layer].pin_uv = True
                for face in bm.faces:
                    face.select_set(face in island_set)
                    for lp in face.loops:
                        _set_uv_selection(lp,layer,face in island_set,face in island_set)
                bmesh.update_edit_mesh(obj.data,loop_triangles=False,destructive=False)
                result=bpy.ops.uv.unwrap(method='ANGLE_BASED', fill_holes=True,
                                          correct_aspect=False, margin=0.0)
                if 'FINISHED' not in result:
                    raise ValueError('Relax unwrap did not complete.')
                # Hard-isolate unrelated islands regardless of native API state.
                for lp,old in snapshot.items():
                    if lp.face not in island_set:
                        lp[layer].uv=old
                # Pin constraints are exact in normalized coordinates.
                for lp,key in anchor_loops.items():
                    lp[layer].uv = targets[key]
            if self.relax and self.relax_solver in {'SMART', 'CONSTRAINED'}:
                after_spread = _group_edge_density_spread(island,obj,layer,w,h,unit_scale)
                if (before_spread is not None and after_spread is not None
                        and after_spread > max(4.0, before_spread * 1.6)):
                    raise ValueError(
                        f'Smart Relax increased edge-density spread ({before_spread:.2f} -> {after_spread:.2f}). '
                        'UVs restored. Try fewer anchors or disable Relax.')
            if self.relax and self.relax_solver == 'CONSTRAINED':
                # Constrained native unwrap may find a different scale with
                # limited pins. Reject major resizing, don't auto-rescale.
                original_area = sum(abs(_area_of_uv_face(f, layer, snapshot)) for f in island)
                current_area = sum(abs(_area_of_uv_face(f, layer)) for f in island)
                if original_area > 1e-12 and not (0.65 <= current_area / original_area <= 1.55):
                    raise ValueError('Constrained Unwrap resized the UV island too much; UVs restored. Try Smart Reflow.')
            # Reject severe UV foldovers and collapsed faces; report + rollback.
            def signed_area(coords):
                return 0.5 * sum(a.x*b.y-b.x*a.y for a,b in
                                 zip(coords, coords[1:]+coords[:1]))
            for face in island:
                old_uv = [snapshot[lp] for lp in face.loops]
                new_uv = [lp[layer].uv.copy() for lp in face.loops]
                old_area = signed_area(old_uv)
                new_area = signed_area(new_uv)
                if abs(old_area)>1e-12 and (old_area*new_area<=0 or
                                          abs(new_area)<abs(old_area)*0.002):
                    raise ValueError('Straight caused a collapsed/flipped UV face. Original UVs restored.')
            # Defensive check: even if native Unwrap affects additional
            # geometry, no other island may leave this operator altered.
            for lp,old in snapshot.items():
                if lp.face not in island_set and (lp[layer].uv-old).length > 1e-9:
                    lp[layer].uv = old
            changed=sum((lp[layer].uv-snapshot[lp]).length>1e-8 for lp in all_loops)
            if not changed:
                raise ValueError('UV chain was already straight; no change needed.')
            self.report({'INFO'}, f'Smart Straight: {len(chain)} points, axis-aligned; Relax {self.relax_solver if self.relax else "OFF"}; space {pixel_source} {int(w)}x{int(h)}.')
            return {'FINISHED'}
        except (ValueError,RuntimeError,AttributeError,TypeError,IndexError,KeyError) as exc:
            if obj is not None and snapshot is not None:
                try:
                    for lp,uv in snapshot.items(): lp[bm.loops.layers.uv.active].uv=uv
                except (ReferenceError,RuntimeError): pass
            self.report({'WARNING'},'Smart Straight: '+str(exc))
            return {'CANCELLED'}
        finally:
            if obj is not None and snapshot is not None:
                try:
                    bm=bmesh.from_edit_mesh(obj.data)
                    layer=bm.loops.layers.uv.active
                    if faces is not None:
                        for f,state in faces.items(): f.select_set(state)
                    if edges is not None:
                        for e,state in edges.items(): e.select_set(state)
                    if verts is not None:
                        for v,state in verts.items(): v.select_set(state)
                    if original_pin is not None:
                        for lp,pinned in original_pin.items(): lp[layer].pin_uv=pinned
                    if original_uvsel is not None:
                        for lp,(v,e) in original_uvsel.items(): _set_uv_selection(lp,layer,v,e)
                    if original_sync is not None:
                        context.scene.tool_settings.use_uv_select_sync=original_sync
                    bmesh.update_edit_mesh(obj.data,loop_triangles=False,destructive=False)
                except (ReferenceError,RuntimeError,AttributeError): pass
