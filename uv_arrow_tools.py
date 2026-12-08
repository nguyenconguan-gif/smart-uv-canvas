"""Smart UV Canvas: original directional align / one-tile move operators.

Behaviour inspired by studying UniV's publicly provided interaction design.
No UniV implementation is copied. Maintainer NCU; development ChatGPT.
"""
import bmesh
import bpy
from bpy.props import EnumProperty, BoolProperty

DIRECTIONS = (
    ('NW', 'North west', ''), ('N', 'North', ''), ('NE', 'North east', ''),
    ('W', 'West', ''), ('CENTER', 'Center', ''), ('E', 'East', ''),
    ('SW', 'South west', ''), ('S', 'South', ''), ('SE', 'South east', ''),
    ('H', 'Straight horizontal', ''), ('V', 'Straight vertical', ''),
)
MOVE = {'NW':(-1,1), 'N':(0,1), 'NE':(1,1), 'W':(-1,0),
        'E':(1,0), 'SW':(-1,-1), 'S':(0,-1), 'SE':(1,-1)}


def _picked(lp, layer, tools):
    """Blender 5 native UV-corner selection, even when UV Sync is enabled.

    UV Sync in Blender 5 has BMLoop/BMFace UV selection flags. Reading the
    Mesh vertex flag would indiscriminately include corners on adjacent UV
    islands that share a mesh vertex. No mode changes or selection writes.
    """
    mode = tools.mesh_select_mode if tools.use_uv_select_sync else None
    if mode is not None:
        if mode[2]:
            return bool(lp.face.uv_select and not lp.face.hide)
        if mode[1]:
            return bool(lp.uv_select_edge or lp.link_loop_prev.uv_select_edge)
        return bool(lp.uv_select_vert)

    uv_mode = tools.uv_select_mode
    if uv_mode == 'FACE':
        return bool(lp.face.uv_select and not lp.face.hide)
    if uv_mode == 'EDGE':
        return bool(lp.uv_select_edge or lp.link_loop_prev.uv_select_edge)
    return bool(lp.uv_select_vert)


def _picked_tile(lp, layer, tools):
    """Keep v0.9.6 Shift+Arrow selection semantics unchanged."""
    if tools.use_uv_select_sync:
        if tools.mesh_select_mode[2]:
            return bool(lp.face.select and not lp.face.hide)
        if tools.mesh_select_mode[1]:
            return bool((lp.edge.select and not lp.edge.hide) or
                        (lp.link_loop_prev.edge.select and not lp.link_loop_prev.edge.hide))
        return bool(lp.vert.select and not lp.vert.hide)
    return _picked(lp, layer, tools)


def _full_island_groups(groups, layer, tools):
    """Shift+Arrow keeps its v0.9.2 whole-island selection rule.

    UV-key deduplication prevents seam-corner duplicates from changing the
    definition of a fully selected island. No selection memory is consulted.
    """
    result = []
    for group in groups:
        loops = [lp for face in group if not face.hide for lp in face.loops]
        if not loops:
            continue
        selected = [lp for lp in loops if _picked_tile(lp, layer, tools)]
        if not selected:
            continue
        def key(lp):
            uv = lp[layer].uv
            return (lp.vert.index, round(float(uv.x), 7), round(float(uv.y), 7))
        if {key(lp) for lp in selected} == {key(lp) for lp in loops}:
            result.append((loops, selected))
    if not result:
        raise ValueError('Move one UV tile: select the complete UV island first.')
    return result


def _absolute_selected(groups, layer, tools, bm=None):
    """Return Blender 5 UV-corner selection without island inference.

    The BMesh loop flags represent the UV-editor selection. Do not grow
    by BMVert selection or position, even if several islands overlap.
    """
    if bm is None:
        # Compatibility with earlier direct helper callers.
        return [lp for group in groups for face in group if not face.hide
                for lp in face.loops if _picked(lp, layer, tools)]
    return [lp for group in groups for face in group if not face.hide
            for lp in face.loops if _picked(lp, layer, tools)]


def _bbox(loops, layer):
    xs = [float(lp[layer].uv.x) for lp in loops]
    ys = [float(lp[layer].uv.y) for lp in loops]
    return min(xs), min(ys), max(xs), max(ys)

def _is_element_mode(tools):
    """Blender 5: UV Island mode, or synced Mesh Face selection."""
    if tools.use_uv_select_sync:
        return bool(tools.mesh_select_mode[2])
    return tools.uv_select_mode == 'ISLAND'


def _element_offsets(bounds, target, direction):
    """Translate, never reshape, each selected UV island toward selection bounds."""
    xmin, ymin, xmax, ymax = bounds
    txmin, tymin, txmax, tymax = target
    dx = dy = 0.0
    if direction in ('NW', 'W', 'SW'):
        dx = txmin - xmin
    elif direction in ('NE', 'E', 'SE'):
        dx = txmax - xmax
    elif direction in ('CENTER', 'V'):
        dx = 0.5 * (txmin + txmax - xmin - xmax)
    if direction in ('NW', 'N', 'NE'):
        dy = tymax - ymax
    elif direction in ('SW', 'S', 'SE'):
        dy = tymin - ymin
    elif direction in ('CENTER', 'H'):
        dy = 0.5 * (tymin + tymax - ymin - ymax)
    return dx, dy


def _selected_elements(groups, layer, tools):
    """Return entire UV islands, with no selection inference from shared BMVerts.

    In Island mode Blender marks UV corners. Requiring all UV corners of the
    target island prevents moving a neighboring island at shared mesh vertices.
    """
    selected_groups = []
    for group in groups:
        loops = [lp for face in group if not face.hide for lp in face.loops]
        if not loops:
            continue
        selected = [lp for lp in loops if _picked(lp, layer, tools)]
        if not selected:
            continue
        if len(selected) != len(loops):
            raise ValueError('Island Align: select complete UV islands; use Vertex/Edge mode for partial selections.')
        selected_groups.append(loops)
    return selected_groups




class SMARTUV_OT_arrow_align_move(bpy.types.Operator):
    bl_idname = 'smart_uv.arrow_align_move'
    bl_label = 'Directional UV Align / Move'
    bl_description = 'Island mode: align whole UV islands without deformation; Vertex/Edge: absolute alignment; Shift+arrow: move one tile'
    bl_options = {'REGISTER', 'UNDO'}

    direction: EnumProperty(name='Direction', items=DIRECTIONS, default='E')
    move_tile: BoolProperty(name='Move by one tile', default=False)

    @classmethod
    def poll(cls, context):
        return bool(context.area and context.area.type == 'IMAGE_EDITOR'
                    and context.edit_object and context.edit_object.type == 'MESH'
                    and context.edit_object.mode == 'EDIT')

    def invoke(self, context, event):
        self.move_tile = bool(event.shift)
        return self.execute(context)

    def execute(self, context):
        from . import _tool_context, _islands
        obj = None
        before = None
        try:
            obj, bm, layer, st, width, height = _tool_context(context)
            tools = context.scene.tool_settings
            groups = _islands(bm, layer)
            # Full-island tile movement remains separate from Absolute Align.
            # No overlap guards, active-face heuristic or coordinate memory.
            if self.move_tile:
                selected_groups = _full_island_groups(groups, layer, tools)
                selected_loops = [lp for _, picked in selected_groups for lp in picked]
                before = {lp: lp[layer].uv.copy() for loops, _ in selected_groups for lp in loops}
            else:
                if _is_element_mode(tools):
                    selected_groups = _selected_elements(groups, layer, tools)
                    selected_loops = [lp for loops in selected_groups for lp in loops]
                else:
                    selected_loops = _absolute_selected(groups, layer, tools, bm)
                before = {lp: lp[layer].uv.copy() for lp in selected_loops}
            if not selected_loops:
                raise ValueError('No UV corners selected. Select UV vertices/edges or UV islands in the UV Editor.')
            if self.move_tile:
                if self.direction not in MOVE:
                    raise ValueError('Shift + one of the eight arrow buttons moves exactly one tile.')
                du, dv = MOVE[self.direction]
                # Move whole UV islands, not just selected boundary corners.
                for loops, _ in selected_groups:
                    for lp in loops:
                        uv = lp[layer].uv
                        uv.x += du
                        uv.y += dv
                action = f'Moved {len(selected_groups)} island(s) by ({du}, {dv}) UV tiles'
            elif _is_element_mode(tools):
                # One shared selection bbox is the alignment reference.  Each
                # island receives only a translation: no collapsing vertices,
                # scaling, rotating, or changes to its internal UV coordinates.
                target = _bbox(selected_loops, layer)
                for loops in selected_groups:
                    dx, dy = _element_offsets(_bbox(loops, layer), target, self.direction)
                    for lp in loops:
                        uv = lp[layer].uv
                        uv.x += dx
                        uv.y += dy
                action = f'Aligned {len(selected_groups)} whole UV island(s) without deformation'
            else:
                # v0.11.2 absolute Vertex/Edge semantics remain untouched.
                xmin, ymin, xmax, ymax = _bbox(selected_loops, layer)
                dst_x = {'NW': xmin, 'W': xmin, 'SW': xmin,
                         'NE': xmax, 'E': xmax, 'SE': xmax,
                         'CENTER': (xmin+xmax)*0.5, 'V': (xmin+xmax)*0.5}
                dst_y = {'NW': ymax, 'N': ymax, 'NE': ymax,
                         'SW': ymin, 'S': ymin, 'SE': ymin,
                         'CENTER': (ymin+ymax)*0.5, 'H': (ymin+ymax)*0.5}
                for lp in selected_loops:
                    uv = lp[layer].uv
                    if self.direction in dst_x:
                        uv.x = dst_x[self.direction]
                    if self.direction in dst_y:
                        uv.y = dst_y[self.direction]
                action = (f'Absolute aligned {len(selected_loops)} UV corners; ' + ('UV Sync ON (Blender 5 UV corner flags)' if tools.use_uv_select_sync else 'UV Sync OFF (UV corner flags)'))
            moved = sum((lp[layer].uv - uv).length > 1e-8 for lp, uv in before.items())
            if not moved:
                raise ValueError('No UV coordinates changed. Try a different selection or direction.')
            bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
            self.report({'INFO'}, action)
            return {'FINISHED'}
        except (ValueError, RuntimeError, AttributeError, IndexError) as exc:
            if before is not None and obj is not None:
                for lp, uv in before.items(): lp[layer].uv = uv
                bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
