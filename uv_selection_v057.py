"""Smart UV Canvas independent UV selection resolver.

Original implementation: NCU, with ChatGPT (OpenAI) assistance.
Uses documented Blender BMesh UV selection API; no UniV code is copied.
Resolver is read-only: it never modifies selections, mesh or UV coordinates.
"""


def resolve_sync_edge_islands(bm, uv_layer, tools, island_groups):
    """Find exactly one UV island/edge under UV Sync ON.

    Blender >=5.0 may preserve distinct UV-edge selection in each BMLoop,
    provided bm.uv_select_sync_valid is true. That state is authoritative.
    When an edge touches multiple islands and Blender cannot identify which
    representation was clicked, refuse rather than rotating both islands.
    """
    if not tools.use_uv_select_sync:
        raise ValueError('UV Sync resolver requires Sync ON.')
    if tuple(tools.mesh_select_mode) != (False, True, False):
        raise ValueError('With UV Sync ON, use Mesh Edge Select (2).')

    selected_edges = [edge for edge in bm.edges if edge.select and not edge.hide]
    if len(selected_edges) != 1:
        raise ValueError(
            f'Select ONE mesh edge (found {len(selected_edges)}). Press Alt+A first.')
    edge = selected_edges[0]
    loops = [lp for lp in edge.link_loops if not lp.face.hide]
    if not loops:
        raise ValueError('Selected mesh edge has no visible UV faces.')

    face_to_island = {
        face: idx for idx, group in enumerate(island_groups)
        for face in group
    }
    by_island = {}
    for loop in loops:
        index = face_to_island.get(loop.face)
        if index is None:
            continue
        a, b = loop[uv_layer].uv, loop.link_loop_next[uv_layer].uv
        if (a - b).length_squared < 1e-14:
            raise ValueError('Selected edge has a zero-length UV representation.')
        # Multiple representations of an edge within the same UV island
        # are normal when two adjacent faces share a UV border.
        by_island.setdefault(index, []).append(loop)
    if not by_island:
        raise ValueError('No visible UV island found for the selected edge.')

    if len(by_island) == 1:
        index, candidates = next(iter(by_island.items()))
        return [(island_groups[index], candidates[0])]

    # Blender 5.0+ stores UV edge flags independently from the mesh edge,
    # but only when the synchronized state is valid. Do NOT use stale flags.
    if not bool(getattr(bm, 'uv_select_sync_valid', False)):
        raise ValueError(
            f'This mesh edge belongs to {len(by_island)} UV islands. '
            'Blender UV Sync selection is not valid, so the target is ambiguous. '
            'Click an edge directly in the UV Editor to establish its UV selection, '
            'or turn Sync OFF to select that island explicitly.')

    selected_by_island = {}
    for index, candidates in by_island.items():
        selected = [lp for lp in candidates
                    if bool(getattr(lp, 'uv_select_edge', False))]
        if selected:
            selected_by_island[index] = selected

    if len(selected_by_island) != 1:
        raise ValueError(
            f'Selected mesh edge touches {len(by_island)} UV islands, but '
            f'{len(selected_by_island)} islands have selected UV-edge flags. '
            'To avoid moving neighboring islands, deselect all and click '
            'the intended UV edge in the UV Editor. If it remains ambiguous, '
            'turn Sync OFF and select the edge there.')

    index, candidates = next(iter(selected_by_island.items()))
    return [(island_groups[index], candidates[0])]


# UV edge picked by an explicit click in the UV Editor (session-only data).
# In Sync ON, the mesh-edge selection alone cannot distinguish both sides
# of an UV seam. This pick stores one exact face-loop, not an entire BMEdge.
_PICK = None


def clear_target_pick():
    global _PICK
    _PICK = None


def set_target_pick(obj, uv_layer, face_index, loop_index, a_uv, b_uv):
    global _PICK
    _PICK = (obj.as_pointer(), uv_layer.name, face_index, loop_index,
             tuple(a_uv), tuple(b_uv))


def _is_close_uv(a, b, target, eps=1e-6):
    return abs(a[0]-target[0]) <= eps and abs(a[1]-target[1]) <= eps and abs(b[0]-target[2]) <= eps and abs(b[1]-target[3]) <= eps


def resolve_picked_target(obj, bm, uv_layer, island_groups, *, validate_selection=False):
    """Return the exact island and loop selected by UV viewport picking.

    Validates the stored reference against the current topology and UV data;
    never uses a bounding box to infer island membership.
    """
    if _PICK is None:
        return None
    pointer, layer_name, face_index, loop_index, a, b = _PICK
    if pointer != obj.as_pointer() or layer_name != uv_layer.name:
        clear_target_pick()
        return None
    bm.faces.ensure_lookup_table()
    bm.faces.index_update()
    if not (0 <= face_index < len(bm.faces)):
        clear_target_pick()
        return None
    face = bm.faces[face_index]
    if face.hide or not (0 <= loop_index < len(face.loops)):
        clear_target_pick()
        return None
    loop = face.loops[loop_index]
    new_a = loop[uv_layer].uv
    new_b = loop.link_loop_next[uv_layer].uv
    if (abs(new_a.x-a[0]) > 1e-6 or abs(new_a.y-a[1]) > 1e-6
            or abs(new_b.x-b[0]) > 1e-6 or abs(new_b.y-b[1]) > 1e-6):
        clear_target_pick()
        return None
    if validate_selection and (not loop.edge.select or loop.edge.hide):
        # A different Mesh edge is selected now. The click memory is stale.
        clear_target_pick()
        return None
    for group in island_groups:
        if face in group:
            return [(group, loop)]
    clear_target_pick()
    return None


def capture_edge_near_click(obj, bm, uv_layer, region, mouse_x, mouse_y, tolerance_px=10.0):
    """Remember the UV loop closest to an ordinary UV-editor click.

    This reads UV coordinates without changing Blender's own selection.  When
    two different islands overlap on the same displayed edge, refuse a guess.
    Return True only when a unique UV island could be identified.
    """
    bm.faces.ensure_lookup_table()
    bm.faces.index_update()
    best_dist2 = float(tolerance_px) ** 2
    hits = []
    for face in bm.faces:
        if face.hide:
            continue
        for k, loop in enumerate(face.loops):
            a = loop[uv_layer].uv
            b = loop.link_loop_next[uv_layer].uv
            ax, ay = region.view2d.view_to_region(a.x, a.y, clip=False)
            bx, by = region.view2d.view_to_region(b.x, b.y, clip=False)
            dx, dy = bx-ax, by-ay
            denom = dx*dx + dy*dy
            if denom < 1e-8:
                continue
            t = max(0., min(1., ((mouse_x-ax)*dx+(mouse_y-ay)*dy)/denom))
            dist2 = (mouse_x-(ax+t*dx))**2 + (mouse_y-(ay+t*dy))**2
            if dist2 <= float(tolerance_px)**2:
                hits.append((dist2, face.index, k, loop, (a.x,a.y), (b.x,b.y)))
            if dist2 < best_dist2:
                best_dist2 = dist2
    if not hits or best_dist2 >= float(tolerance_px)**2:
        clear_target_pick()
        return False
    near = [hit for hit in hits if hit[0] <= best_dist2 + 2.25]
    # A shared UV edge is often represented twice inside the SAME UV island.
    # Resolve UV connectivity with the same island grouping as Auto Align.
    # Delayed import prevents a circular import from __init__.py.
    from . import _islands
    islands = _islands(bm, uv_layer)
    face_group = {face:index for index, group in enumerate(islands) for face in group}
    candidate_islands = {face_group[hit[3].face] for hit in near
                         if hit[3].face in face_group}
    if len(candidate_islands) != 1:
        clear_target_pick()
        return False
    hit = min(near, key=lambda item: item[0])
    _, face_index, loop_index, loop, a, b = hit
    set_target_pick(obj, uv_layer, face_index, loop_index, a, b)
    return True


# The vertex anchor is intentionally separate from the edge anchor: the same
# BMVertex can have different UV corners on independent islands.
_VERTEX_PICK = None
# Sticky *unambiguous* UV-island anchor from the current selection session.
# Adding more points (Shift-click / Box Select) must not destroy this hint.
_VERTEX_ANCHOR = None


def clear_vertex_session():
    global _VERTEX_PICK, _VERTEX_ANCHOR, _VERTEX_REGION, _VERTEX_REGION_TARGET
    _VERTEX_PICK = None
    _VERTEX_ANCHOR = None
    _VERTEX_REGION = None
    _VERTEX_REGION_TARGET = None


def clear_vertex_pick():
    global _VERTEX_PICK
    _VERTEX_PICK = None


def capture_vertex_near_click(obj, bm, uv_layer, region, mouse_x, mouse_y, tolerance_px=11.0):
    """Remember the *UV corner* under a normal vertex-select click.

    Never modifies Blender's selection. Refuses ambiguous overlapping UV islands.
    The click can precede the native selection update; verification is deferred
    to the Straight operation.
    """
    global _VERTEX_PICK, _VERTEX_ANCHOR
    bm.faces.ensure_lookup_table()
    bm.faces.index_update()
    from . import _islands
    islands = _islands(bm, uv_layer)
    face_group = {face:i for i,group in enumerate(islands) for face in group}
    threshold2 = tolerance_px*tolerance_px
    found=[]
    for face in bm.faces:
        if face.hide: continue
        for k,lp in enumerate(face.loops):
            if lp.vert.hide: continue
            uv=lp[uv_layer].uv
            x,y=region.view2d.view_to_region(uv.x,uv.y,clip=False)
            d=(mouse_x-x)**2+(mouse_y-y)**2
            if d<=threshold2 and face in face_group:
                found.append((d,face_group[face],face.index,k,lp.vert.index,uv.x,uv.y))
    if not found:
        clear_vertex_pick()
        return False
    minimum=min(item[0] for item in found)
    close=[item for item in found if item[0]<=minimum+2.25]
    if len({item[1] for item in close})!=1:
        clear_vertex_pick()
        return False
    best=min(close,key=lambda item:item[0])
    _VERTEX_PICK=(obj.as_pointer(),uv_layer.name,*best[2:])
    # Keep a stable island identity across ordinary additional selections.
    # A genuinely unambiguous click on another island intentionally changes it.
    _VERTEX_ANCHOR = _VERTEX_PICK
    return True


def resolve_picked_vertex(obj,bm,uv_layer,island_groups, *, require_selected=True):
    """Resolve the current UV island using a click or a sticky anchor.

    Every candidate is validated against the *current* selected mesh vertex,
    face/loop identity and unchanged UV coordinate, so a later unrelated
    selection or topology edit cannot silently resurrect an old island.
    """
    global _VERTEX_PICK, _VERTEX_ANCHOR
    bm.faces.ensure_lookup_table()
    bm.faces.index_update()

    def validated(record):
        if record is None: return None
        ptr,name,fi,li,vi,u,v=record
        if ptr!=obj.as_pointer() or name!=uv_layer.name: return None
        if not (0<=fi<len(bm.faces)): return None
        face=bm.faces[fi]
        if face.hide or not (0<=li<len(face.loops)): return None
        lp=face.loops[li]
        p=lp[uv_layer].uv
        if (lp.vert.index!=vi or abs(p.x-u)>1e-6 or abs(p.y-v)>1e-6
                or (require_selected and (not lp.vert.select or lp.vert.hide))):
            return None
        for group in island_groups:
            if face in group: return (group,lp)
        return None

    result=validated(_VERTEX_PICK)
    if result is not None:
        _VERTEX_ANCHOR = _VERTEX_PICK
        return result
    _VERTEX_PICK = None
    result=validated(_VERTEX_ANCHOR)
    if result is None:
        _VERTEX_ANCHOR = None
    return result


# The UI region of the last box/drag selection. Unlike a Mesh vertex flag,
# this region can distinguish UV islands sharing the same mesh vertices.
# Stored in UV coordinate space; no selection or UV coordinates are changed.
_VERTEX_REGION = None
# Structural face signature of the island chosen by a box gesture. Does not
# depend on the current UV coordinates, so translating/aligning UVs cannot
# invalidate the box's intent.
_VERTEX_REGION_TARGET = None


def clear_vertex_region():
    global _VERTEX_REGION, _VERTEX_REGION_TARGET
    _VERTEX_REGION = None
    _VERTEX_REGION_TARGET = None


def capture_vertex_region(obj, bm, uv_layer, region, x0, y0, x1, y1):
    """Capture box bounds AND the mesh-face identity of its UV island.

    Resolve at gesture time before UV coordinates change. Bounding-box pixels
    are only a spatial seed, never an absolute anchor for subsequent editing.
    Selection may not yet have updated, so count UV points inside the box
    without requiring their selected state. Equal competing islands stay
    ambiguous rather than arbitrarily touching neighboring seam islands.
    """
    global _VERTEX_REGION, _VERTEX_REGION_TARGET
    u0,v0 = region.view2d.region_to_view(x0,y0)
    u1,v1 = region.view2d.region_to_view(x1,y1)
    if abs(x1-x0)<6 or abs(y1-y0)<6:
        clear_vertex_region()
        return False
    bounds = (min(u0,u1),min(v0,v1),max(u0,u1),max(v0,v1))
    _VERTEX_REGION = (obj.as_pointer(), uv_layer.name, *bounds)
    _VERTEX_REGION_TARGET = None
    from . import _islands
    islands = _islands(bm, uv_layer)
    ranked=[]
    for island in islands:
        keys=set()
        for face in island:
            if face.hide: continue
            for lp in face.loops:
                uv=lp[uv_layer].uv
                if bounds[0]-1e-8<=uv.x<=bounds[2]+1e-8 and bounds[1]-1e-8<=uv.y<=bounds[3]+1e-8:
                    keys.add((lp.vert.index,round(uv.x,7),round(uv.y,7)))
        if len(keys)>=2:
            ranked.append((len(keys), frozenset(f.index for f in island)))
    ranked.sort(key=lambda item:item[0],reverse=True)
    if ranked and (len(ranked)==1 or ranked[0][0]>ranked[1][0]):
        _VERTEX_REGION_TARGET=(obj.as_pointer(),uv_layer.name,ranked[0][1])
    return True


def resolve_vertex_region(obj, bm, uv_layer, island_groups, *, minimum_selected=2):
    """Resolve previously boxed island by structural identity after UV movement.

    Always re-check current selected mesh vertices, and return only an actual
    current island with matching face membership. No stale coordinate match.
    """
    if _VERTEX_REGION is None:
        return None
    ptr,name,u0,v0,u1,v1=_VERTEX_REGION
    if ptr!=obj.as_pointer() or name!=uv_layer.name:
        clear_vertex_region()
        return None
    if _VERTEX_REGION_TARGET is not None:
        tptr,tname,face_ids=_VERTEX_REGION_TARGET
        if tptr==obj.as_pointer() and tname==uv_layer.name:
            for island in island_groups:
                if frozenset(f.index for f in island)==face_ids:
                    count=len({lp.vert.index for face in island for lp in face.loops
                               if lp.vert.select and not lp.vert.hide})
                    if count>=minimum_selected:
                        return (island,count)
                    return None
            # UV topology/island connectivity changed: never pick another island.
            return None
    # A box encompassing equally represented overlapping islands cannot be
    # resolved by coordinates alone, especially after the UVs have moved.
    return None
