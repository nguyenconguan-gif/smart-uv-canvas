bl_info = {
    'name': 'Smart UV Canvas - Texel Density',
    'author': 'NCU, with development assistance from ChatGPT (OpenAI)',
    'version': (0, 11, 6),
    'blender': (5, 0, 0),
    'location': 'UV Editor > Sidebar > Smart UV',
    'description': 'Geometry-first unwrap, texel density, UV align, pack and small-island selection',
    'category': 'UV',
}

import bpy
import bmesh
from .smart_straight import SMARTUV_OT_smart_straight
from .uv_unfold import SMARTUV_OT_unfold_u, SMARTUV_OT_unfold_v
from .uv_arrow_tools import SMARTUV_OT_arrow_align_move
from .checker_canvas import (SMARTUV_OT_checker_preview, get_or_create_checker_image,
    get_or_create_canvas_material, apply_canvas_material)
from .uv_selection_v057 import (resolve_sync_edge_islands, resolve_picked_target,
                           set_target_pick, clear_target_pick, capture_edge_near_click, capture_vertex_near_click, clear_vertex_pick, clear_vertex_session,
                           capture_vertex_region, clear_vertex_region)
from bpy.props import BoolProperty, FloatProperty, IntProperty, PointerProperty, EnumProperty
from math import sqrt, isfinite, atan2, cos, sin, pi, degrees
from pathlib import Path
from mathutils import Vector
from mathutils.geometry import tessellate_polygon

EPS = 1e-10


def _uv_selected(loop, uv_layer, sync):
    if sync:
        return bool(loop.face.select or loop.vert.select)
    if hasattr(loop, 'uv_select_vert'):
        return bool(loop.uv_select_vert)
    return bool(loop[uv_layer].select)


# Explicit Canvas workflow: editing width/height never changes the UV editor.
# Active external textures define the pixel ratio while displayed; if no valid
# texture is visible, tools use the last *committed* custom canvas dimensions.
_CANVAS_PREFIX = "SmartUV Custom Canvas "
_CANVAS_TAG = "smart_uv_toolkit_canvas"
_CANVAS_MAX_PIXELS = 8_388_608


def _is_canvas(image):
    return bool(image and image.get(_CANVAS_TAG, False))


def _valid_external_image(image):
    if image is None or _is_canvas(image) or image.source == 'TILED':
        return False
    return int(image.size[0]) > 0 and int(image.size[1]) > 0


def _editor_image(context=None):
    context = context or bpy.context
    area = getattr(context, 'area', None)
    if area is not None and area.type == 'IMAGE_EDITOR':
        return area.spaces.active.image
    return None


def _texture_size(settings, context=None):
    # Never derive resolution from uncommitted Canvas Width/Height fields.
    # Read the UV Editor image in the invoking context, not a cached material
    # image, shader node, or the last active image in a different editor.
    img = _editor_image(context)
    if _valid_external_image(img):
        return int(img.size[0]), int(img.size[1])
    if _is_canvas(img):
        w = int(img.get('smart_uv_target_width', img.size[0]))
        h = int(img.get('smart_uv_target_height', img.size[1]))
    else:
        w = int(settings.applied_width)
        h = int(settings.applied_height)
    if w <= 0 or h <= 0:
        raise ValueError('Canvas dimensions must be greater than zero.')
    return w, h


def _canvas_image(w, h):
    scale = min(1.0, (_CANVAS_MAX_PIXELS / (w * h)) ** 0.5)
    pw = max(1, round(w * scale))
    ph = max(1, round(h * scale))
    name = f'{_CANVAS_PREFIX}{w}x{h} (preview {pw}x{ph})'
    image = bpy.data.images.get(name)
    if image is None or not _is_canvas(image):
        image = bpy.data.images.new(name, width=pw, height=ph, alpha=False, float_buffer=False)
        image[_CANVAS_TAG] = True
        image['smart_uv_target_width'] = w
        image['smart_uv_target_height'] = h
        image.generated_type = 'BLANK'
        image.generated_color = (0.16, 0.16, 0.16, 1.0)
        image.use_fake_user = False
    return image


def _image_property_changed(settings, context):
    # Explicit image pick may display an image; clearing the picker never
    # restores or manufactures a custom canvas.
    img = settings.image
    area = getattr(context, 'area', None) if context else None
    if area is not None and area.type == 'IMAGE_EDITOR' and _valid_external_image(img):
        area.spaces.active.image = img
        area.tag_redraw()


class SMARTUV_OT_set_canvas(bpy.types.Operator):
    bl_idname = 'smart_uv.set_canvas'
    bl_label = 'Set Canvas'
    bl_description = ('Apply the entered custom canvas size explicitly. '
                      'Changing texture images or unlinking an image will not restore it automatically.')
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.area is not None and context.area.type == 'IMAGE_EDITOR'

    def execute(self, context):
        st = context.scene.smart_uv_density
        w, h = int(st.width), int(st.height)
        if w <= 0 or h <= 0:
            self.report({'ERROR'}, 'Canvas width and height must be positive')
            return {'CANCELLED'}
        try:
            checker_size = int(st.checker_size) if st.canvas_checker else 0
            image = (get_or_create_checker_image(w, h, checker_size)
                     if checker_size else _canvas_image(w, h))
            material = get_or_create_canvas_material(w, h, checker_size, image)
            count = apply_canvas_material(context, material)
        except Exception as exc:
            self.report({'WARNING'}, f'Set Canvas: {exc}')
            return {'CANCELLED'}
        st.applied_width, st.applied_height = w, h
        context.area.spaces.active.image = image
        context.area.tag_redraw()
        if count:
            for area in context.screen.areas:
                if area.type == 'VIEW_3D':
                    area.spaces.active.shading.type = 'MATERIAL'
        self.report({'INFO'}, f'Canvas {w}x{h}, checker {checker_size}px; {count} mesh(es); reused existing assets when available')
        return {'FINISHED'}


def _edge_signature(loop, uv_layer):
    # Sort UV endpoints by mesh vertex index to compare shared edge orientation safely.
    a = (loop.vert.index, loop[uv_layer].uv.copy())
    b = (loop.link_loop_next.vert.index, loop.link_loop_next[uv_layer].uv.copy())
    return (a[1], b[1]) if a[0] < b[0] else (b[1], a[1])


def _islands(bm, uv_layer, tolerance=1e-6):
    faces = list(bm.faces)
    idx = {f: i for i, f in enumerate(faces)}
    parent = list(range(len(faces)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def merge(a, b):
        x, y = root(a), root(b)
        if x != y:
            parent[y] = x

    edge_lookup = {}
    for f in faces:
        for loop in f.loops:
            x, y = _edge_signature(loop, uv_layer)
            for other_f, other_x, other_y in edge_lookup.get(loop.edge, []):
                if (x - other_x).length <= tolerance and (y - other_y).length <= tolerance:
                    merge(idx[f], idx[other_f])
            edge_lookup.setdefault(loop.edge, []).append((f, x, y))

    groups = {}
    for f in faces:
        groups.setdefault(root(idx[f]), []).append(f)
    return list(groups.values())


def _tessellated_area(points):
    """Calculate polygon area using tessellation indices or vector triangles.

    In Blender 5.x, tessellate_polygon returns triangle index triplets.
    This helper also accepts vector triplets for compatibility with older APIs.
    """
    if len(points) < 3:
        return 0.0
    triangles = tessellate_polygon([points])
    area = 0.0
    for tri in triangles:
        a, b, c = (points[int(i)] if isinstance(i, int) else i for i in tri)
        area += (b - a).cross(c - a).length * 0.5
    return area


def _world_area(face, matrix, unit_scale):
    points = [matrix @ loop.vert.co for loop in face.loops]
    return _tessellated_area(points) * (unit_scale ** 2)


def _uv_pixels_area(face, uv_layer, w, h):
    # Convert normalized UV coordinates to actual texture pixel coordinates.
    points = [Vector((float(loop[uv_layer].uv.x) * w,
                      float(loop[uv_layer].uv.y) * h, 0.0))
              for loop in face.loops]
    return _tessellated_area(points)


def _collect(context, settings):
    obj = context.edit_object
    if obj is None or obj.type != 'MESH':
        raise ValueError('Enter Edit Mode on a mesh first.')
    bm = bmesh.from_edit_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.verts.index_update()
    uv_layer = bm.loops.layers.uv.active
    if uv_layer is None:
        raise ValueError('Mesh has no active UV map. Unwrap the mesh first.')
    w, h = _texture_size(settings)
    sync = context.scene.tool_settings.use_uv_select_sync
    groups = _islands(bm, uv_layer)
    selected = [g for g in groups if any(_uv_selected(l, uv_layer, sync) for f in g for l in f.loops)]
    if not selected:
        raise ValueError('Select at least one UV vertex/edge/face inside the island(s) to process.')
    unit_scale = float(context.scene.unit_settings.scale_length)
    if unit_scale <= EPS:
        unit_scale = 1.0
    return obj, bm, uv_layer, selected, w, h, unit_scale


def _collect_pixel_selection(context, settings):
    """Gather CURRENT selection for Get/Set Pixel, never the last sampled island.

    Kept separate from _collect, since _collect is also used by the stable
    Smart Unwrap and must not be modified as part of this measurement fix.
    Blender's UV Sync selection mode is authoritative: do not allow stale
    face.select flags to expand an edge/vertex selection to other islands.
    """
    obj = context.edit_object
    if obj is None or obj.type != 'MESH':
        raise ValueError('Enter Edit Mode on a mesh first.')
    bm = bmesh.from_edit_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.verts.index_update()
    uv_layer = bm.loops.layers.uv.active
    if uv_layer is None:
        raise ValueError('Mesh has no active UV map.')
    w, h = _texture_size(settings)
    tools = context.scene.tool_settings
    sync = bool(tools.use_uv_select_sync)
    groups = _islands(bm, uv_layer)

    if sync:
        modes = tuple(tools.mesh_select_mode)
        if modes[2]:  # Face Select: only actually selected faces
            match = lambda f, l: f.select and not f.hide
        elif modes[1]:  # Edge Select: do not use f.select here
            match = lambda f, l: l.edge.select and not l.edge.hide
        else:  # Vertex Select: only selected mesh vertices
            match = lambda f, l: l.vert.select and not l.vert.hide
    else:
        uv_mode = tools.uv_select_mode
        if uv_mode == 'EDGE':
            def match(f, l):
                return (bool(l[uv_layer].select_edge) or
                        (bool(l[uv_layer].select) and
                         bool(l.link_loop_next[uv_layer].select)))
        elif uv_mode == 'FACE':
            match = lambda f, l: all(c[uv_layer].select for c in f.loops)
        else:
            match = lambda f, l: bool(l[uv_layer].select)

    selected = [group for group in groups
                if any(match(f, l) for f in group if not f.hide for l in f.loops)]
    if not selected:
        raise ValueError('Select UV element(s) to measure or set pixel density.')

    # An Edge Select mesh edge on a UV seam can represent both islands.
    # Reuse the proven UV click memory only when it matches a single selected
    # mesh edge. Never apply a stale remembered face to a fresh selection.
    if sync and tuple(tools.mesh_select_mode) == (False, True, False):
        selected_edges = [e for e in bm.edges if e.select and not e.hide]
        if len(selected_edges) == 1:
            try:
                picked = resolve_picked_target(obj, bm, uv_layer, groups,
                                               validate_selection=True)
            except (ValueError, IndexError):
                picked = None
            if picked is not None:
                target_group = picked[0][0]
                if target_group in selected:
                    selected = [target_group]

    unit_scale = float(context.scene.unit_settings.scale_length)
    if unit_scale <= EPS:
        unit_scale = 1.0
    return obj, bm, uv_layer, selected, w, h, unit_scale


def _metrics(group, obj, uv_layer, w, h, unit_scale):
    mesh_m2 = sum(_world_area(f, obj.matrix_world, unit_scale) for f in group)
    uv_px2 = sum(_uv_pixels_area(f, uv_layer, w, h) for f in group)
    if mesh_m2 <= EPS or uv_px2 <= EPS:
        return mesh_m2, uv_px2, None
    return mesh_m2, uv_px2, sqrt(uv_px2 / mesh_m2)


class SmartUVDensitySettings(bpy.types.PropertyGroup):
    image: PointerProperty(name='Texture Image (optional)', type=bpy.types.Image, update=_image_property_changed)
    width: IntProperty(name='Custom Width (px)', default=2048, min=1, max=16384)
    height: IntProperty(name='Custom Height (px)', default=2048, min=1, max=16384)
    canvas_checker: BoolProperty(name='Checker Canvas', default=True, description='Create a reusable checker Canvas image and shader when Set Canvas is clicked')
    checker_size: IntProperty(name='Checker Size (px)', default=64, min=2, max=4096, description='Square checker cell size in source texture pixels')
    applied_width: IntProperty(name='Applied Canvas Width (px)', default=2048, min=1, options={'HIDDEN'})
    applied_height: IntProperty(name='Applied Canvas Height (px)', default=2048, min=1, options={'HIDDEN'})
    target: FloatProperty(name='Target (px/m)', default=512, min=0.01, max=10000000, precision=2)
    measured: FloatProperty(name='Measured (px/m)', default=0, min=0, precision=3)
    pixel_set_target: FloatProperty(name='Set target (px/m)', default=512.0, min=0.01, max=10000000, precision=2, description='Density to apply with Set Pixel; Get Pixel copies the sampled value here without changing Smart Unwrap target')
    measured_count: IntProperty(name='Island Count', default=0, min=0)
    min_edge_density: FloatProperty(name='Edge min px/m', default=0.0, precision=3)
    max_edge_density: FloatProperty(name='Edge max px/m', default=0.0, precision=3)
    measured_edges: IntProperty(name='Edges measured', default=0)
    unwrap_mode: EnumProperty(name='Curved Unwrap', items=[('ANGLE_BASED', 'Angle Based', 'Recommended for curved meshes and spheres'), ('CONFORMAL', 'Conformal', 'Often works well for hard surfaces')], default='ANGLE_BASED')
    guard_distortion: BoolProperty(name='Guard Against Distortion', default=True, description='Cancel unwrap if the UV edge stretch ratio becomes much worse than before')
    relax_iterations: IntProperty(name='Relax Iterations', default=30, min=1, max=1000, description='Iterations for Blender Minimize Stretch')
    relax_preserve_density: BoolProperty(name='Preserve Density & Position', default=True, description='Keep measured density and center of each island when relaxing')
    keep_position: BoolProperty(name='Keep Island Position', default=True, description='Restore original island center after unwrap or relax')
    quad_mode: EnumProperty(name='Quad Edge Lengths', items=[('LENGTH_AVERAGE', 'Length Average', 'Use average geometric edge lengths'), ('LENGTH', 'Length', 'Use each original mesh edge length'), ('EVEN', 'Even', 'Evenly spaced quad rows')], default='LENGTH_AVERAGE')
    stitch_tolerance: FloatProperty(name='Stitch Tolerance (px)', default=2.0, min=0.0, max=256.0, precision=2, description='Maximum mismatch at selected common-edge endpoints before alignment; large distances can produce surprising matches')
    pack_rotate: BoolProperty(name='Rotate', default=True)
    pack_scale: BoolProperty(name='Scale to Fill', default=True, description='Global Scale and progressive enlargement of smaller UV groups in Tight mode; texel density may vary')
    pack_keep_overlap: BoolProperty(name='Keep Overlap Groups', default=True, description='Move already overlapping islands together with the native Merge Overlapping option')
    pack_margin_px: FloatProperty(name='Padding (px)', default=2.0, min=0.0, max=64.0, precision=1, description='Conservative pixel padding estimate using the shorter texture dimension; gaps can be larger in the longer dimension of non-square textures')
    pack_quality: EnumProperty(name='Packing Quality', items=[('TIGHT', 'Tight', 'Accurate concave island shapes; slower on dense meshes'), ('FAST', 'Fast', 'Bounding-box island packing; faster but can waste space')], default='TIGHT')
    pack_rotation: EnumProperty(name='Rotation Steps', items=[('ANY', 'Any Angle', 'Rotate islands freely'), ('CARDINAL', '90 Degree Steps', 'Only use quarter turns')], default='ANY')
    unwrap_set_density: BoolProperty(name='Apply Target after Unwrap', default=True, description='Scale unwrapped island to target px/m')
    small_island_max_px: FloatProperty(name='Max Island Size (px)', default=32.0, min=0.1, max=16384.0, precision=1, description='Only select UV islands whose width AND height are at most this many image pixels')
    small_island_tolerance: FloatProperty(name='Similarity Tolerance (%)', default=8.0, min=0.0, max=100.0, precision=1, description='Relative tolerance for pixel area and width/height when comparing against the selected reference island')


class SMARTUV_OT_get_density(bpy.types.Operator):
    bl_idname = 'smart_uv.get_density'
    bl_label = 'Get Texel Density'
    bl_description = 'Measure total selected UV island texel density; all selected islands are included'
    bl_options = {'REGISTER'}

    @classmethod
    def poll(cls, context):
        return context.edit_object is not None and context.edit_object.type == 'MESH'

    def execute(self, context):
        st = context.scene.smart_uv_density
        try:
            obj, bm, layer, selected, w, h, scale = _collect_pixel_selection(context, st)
        except ValueError as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        mesh_a = uv_a = 0.0
        valid = 0
        for group in selected:
            m, u, density = _metrics(group, obj, layer, w, h, scale)
            if density is not None:
                mesh_a += m
                uv_a += u
                valid += 1
        if not valid:
            self.report({'WARNING'}, 'No island with valid UV area and nonzero 3D area.')
            return {'CANCELLED'}
        st.measured = sqrt(uv_a / mesh_a)
        # Sampling one island prepares Set Pixel for another, without touching
        # the Smart Unwrap density target in section 02.
        st.pixel_set_target = st.measured
        st.measured_count = valid
        # Per-edge pixel length / physical edge length reveals non-uniform
        # stretch hidden by an area-based geometric-mean density measurement.
        edge_densities = []
        for group in selected:
            for face in group:
                for lp in face.loops:
                    next_lp = lp.link_loop_next
                    distance_m = ((obj.matrix_world @ next_lp.vert.co) -
                                  (obj.matrix_world @ lp.vert.co)).length * scale
                    du = (next_lp[layer].uv.x - lp[layer].uv.x) * w
                    dv = (next_lp[layer].uv.y - lp[layer].uv.y) * h
                    if distance_m > EPS:
                        edge_densities.append(sqrt(du * du + dv * dv) / distance_m)
        st.measured_edges = len(edge_densities)
        st.min_edge_density = min(edge_densities) if edge_densities else 0.0
        st.max_edge_density = max(edge_densities) if edge_densities else 0.0
        self.report({'INFO'}, f'Density: {st.measured:.3f} px/m over {valid} island(s), {w} x {h} px')
        return {'FINISHED'}


class SMARTUV_OT_set_density(bpy.types.Operator):
    bl_idname = 'smart_uv.set_density'
    bl_label = 'Set Texel Density'
    bl_description = 'Apply sampled or user-entered pixel density to CURRENT selected UV islands'
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.edit_object is not None and context.edit_object.type == 'MESH'

    def execute(self, context):
        st = context.scene.smart_uv_density
        try:
            obj, bm, layer, selected, w, h, scale = _collect_pixel_selection(context, st)
        except ValueError as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        if st.pixel_set_target <= EPS:
            self.report({'WARNING'}, 'Target density must be greater than zero.')
            return {'CANCELLED'}
        changes = []  # built only from current UV/Mesh selection, not Get Pixel history
        for group in selected:
            _mesh_a, _uv_a, density = _metrics(group, obj, layer, w, h, scale)
            if density is None:
                continue
            factor = st.pixel_set_target / density
            if not isfinite(factor) or factor > 10000 or factor < 0.0001:
                self.report({'WARNING'}, 'Unsafe scale factor encountered; nothing changed.')
                return {'CANCELLED'}
            loops = [l for f in group for l in f.loops]
            center = sum((l[layer].uv for l in loops), Vector((0.0, 0.0))) / len(loops)
            changes.append((loops, center, factor))
        if not changes:
            self.report({'WARNING'}, 'No valid islands to scale.')
            return {'CANCELLED'}
        for loops, center, factor in changes:
            for loop in loops:
                uv = loop[layer].uv
                uv[:] = center + (uv - center) * factor
        bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
        self.report({'INFO'}, f'Applied {st.pixel_set_target:g} px/m to {len(changes)} complete island(s); pack later to reposition.')
        return {'FINISHED'}


class SMARTUV_OT_rectify_quads(bpy.types.Operator):
    bl_idname = 'smart_uv.rectify_quad_pixel'
    bl_label = 'Rectify Quad (Pixel Aspect)'
    bl_description = ('For isolated planar UV quad islands: create an orthogonal '
                      'pixel-space mapping using actual world edge lengths and target px/m')
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.edit_object is not None and context.edit_object.type == 'MESH'

    def execute(self, context):
        st = context.scene.smart_uv_density
        try:
            obj, bm, layer, selected, w, h, unit_scale = _collect(context, st)
        except ValueError as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        if not isfinite(st.target) or st.target <= EPS:
            self.report({'WARNING'}, 'Enter a positive Target density first.')
            return {'CANCELLED'}
        changes = []
        skipped = 0
        for group in selected:
            if len(group) != 1 or len(group[0].loops) != 4:
                skipped += 1
                continue
            lp = list(group[0].loops)
            pts = [obj.matrix_world @ l.vert.co for l in lp]
            base = pts[0]
            a = pts[1] - base
            b = pts[3] - base
            if a.length <= EPS or b.length <= EPS:
                self.report({'WARNING'}, 'Degenerate quad edges.')
                return {'CANCELLED'}
            axis_x = a.normalized()
            axis_y_raw = b - axis_x * b.dot(axis_x)
            if axis_y_raw.length <= EPS:
                self.report({'WARNING'}, 'Quad has parallel adjacent edges.')
                return {'CANCELLED'}
            axis_y = axis_y_raw.normalized()
            # Project onto the best-fitting orthogonal tangent basis.
            projected = [Vector(((p-base).dot(axis_x) * unit_scale,
                                 (p-base).dot(axis_y) * unit_scale)) for p in pts]
            # UV's existing first edge fixes visual rotation in *pixel* space.
            previous = [Vector((float(l[layer].uv.x) * w,
                                float(l[layer].uv.y) * h)) for l in lp]
            pixel_forward = previous[1] - previous[0]
            if pixel_forward.length <= EPS:
                pixel_forward = Vector((1.0, 0.0))
            pixel_forward.normalize()
            handedness = ((previous[1].x - previous[0].x) * (previous[3].y - previous[0].y)
                          - (previous[1].y - previous[0].y) * (previous[3].x - previous[0].x))
            # For 2D Vector cross returns a scalar; fall back if degenerate.
            sign = -1.0 if handedness < 0.0 else 1.0
            pixel_up = Vector((-pixel_forward.y, pixel_forward.x)) * sign
            xy_px = [pixel_forward * (p.x * st.target) +
                     pixel_up * (p.y * st.target) for p in projected]
            old_center = sum(previous, Vector((0.0, 0.0))) / 4
            new_center = sum(xy_px, Vector((0.0, 0.0))) / 4
            targets = [old_center + (p - new_center) for p in xy_px]
            if any(not isfinite(c) for pt in targets for c in pt):
                self.report({'WARNING'}, 'Unsafe computed UV coordinate; nothing changed.')
                return {'CANCELLED'}
            changes.append((lp, targets))
        if not changes:
            self.report({'WARNING'}, 'No isolated single-quad island found among selection. Select the UV corners of a single quad island.')
            return {'CANCELLED'}
        for lp, targets in changes:
            for loop, xy in zip(lp, targets):
                loop[layer].uv = (xy.x / w, xy.y / h)
        bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
        self.report({'INFO'}, f'Rectified {len(changes)} quad island(s); skipped {skipped} complex island(s).')
        return {'FINISHED'}



# --- Native UV execution engine ---
# The addon computes aspect ratios itself and calls Blender unwrap with
# correct_aspect=False, so behavior never depends on material image nodes.
# No external UV add-on code is copied or imported.

def _uv_selection(loop, layer):
    if hasattr(loop, 'uv_select_vert'):
        return (bool(loop.uv_select_vert), bool(loop.uv_select_edge))
    return (bool(loop[layer].select), bool(loop[layer].select_edge))


def _set_uv_selection(loop, layer, v, e):
    if hasattr(loop, 'uv_select_vert'):
        loop.uv_select_vert = bool(v)
        loop.uv_select_edge = bool(e)
    else:
        loop[layer].select = bool(v)
        loop[layer].select_edge = bool(e)


def _island_loops(groups):
    return [[loop for face in group for loop in face.loops] for group in groups]


def _center_px(loops, layer, w, h, snapshot=None):
    center = Vector((0.0, 0.0))
    for l in loops:
        uv = snapshot[l] if snapshot is not None else l[layer].uv
        center.x += uv.x * w
        center.y += uv.y * h
    return center / len(loops)


def _affine_island(loops, layer, w, h, center_from, center_to, factor):
    for loop in loops:
        uv = loop[layer].uv.copy()
        px = Vector((uv.x * w, uv.y * h))
        new = center_to + (px - center_from) * factor
        if not all(isfinite(x) for x in new):
            raise ValueError('Unsafe UV transformation calculated.')
        loop[layer].uv[:] = (new.x / w, new.y / h)


def _validate_island(group, original_uv, layer, w, h, operation):
    """Fail closed if the solver collapses/overstretches/flips a polygon.

    Compare absolute triangle areas and loop edge lengths in pixel space;
    preserve pre-existing winding sign unless the original face was degenerate.
    """
    for face in group:
        lp = list(face.loops)
        if len(lp) < 3:
            raise ValueError('Invalid face topology.')
        old = [Vector((original_uv[l].x*w, original_uv[l].y*h)) for l in lp]
        now = [Vector((l[layer].uv.x*w, l[layer].uv.y*h)) for l in lp]
        if not all(isfinite(q) for pt in now for q in pt):
            raise ValueError('Non-finite UV coordinate; original UVs restored.')
        def signed_area(poly):
            return sum(poly[i].x*poly[(i+1)%len(poly)].y -
                       poly[(i+1)%len(poly)].x*poly[i].y for i in range(len(poly))) * .5
        a0, a1 = signed_area(old), signed_area(now)
        if abs(a1) <= 1e-8:
            raise ValueError('A UV face collapsed; original UVs restored.')
        if abs(a0) > 1e-8 and a0*a1 < 0:
            raise ValueError('UV face was flipped; original UVs restored.')
        if abs(a0) > 1e-8:
            ratio = abs(a1 / a0)
            limit = 100.0 if operation == 'UNWRAP' else 16.0
            if not 1/limit < ratio < limit:
                raise ValueError('UV face area changed too much; original UVs restored.')


def _selected_face_groups(context, bm, layer):
    """Only FULLY selected UV faces; never expand the selection to whole islands.

    A partially selected face is intentionally ignored to avoid unexpectedly
    unwrapping it just because the user clicked one UV corner.
    """
    sync = context.scene.tool_settings.use_uv_select_sync
    chosen = set()
    for face in bm.faces:
        if sync:
            if face.select:
                chosen.add(face)
        elif all(_uv_selected(lp, layer, False) for lp in face.loops):
            chosen.add(face)
    if not chosen:
        raise ValueError('Select ALL UV corners of one or more faces (UV Face Select recommended). No faces changed.')
    all_groups = _islands(bm, layer)
    groups = []
    for group in all_groups:
        subset = [f for f in group if f in chosen]
        if subset:
            groups.append(subset)
    return groups, len(chosen)


def _group_edge_density_spread(group, obj, layer, w, h, unit_scale, uv_snapshot=None):
    """Robust spread of 2D/3D edge length ratios; 10th..90th percentile.

    Excludes zero-length geometry, without pretending area-density certifies
    angle/length preservation. Used only to prevent worsening a known-good UV.
    """
    values = []
    for face in group:
        for lp in face.loops:
            end = lp.link_loop_next
            length_m = ((obj.matrix_world @ end.vert.co) -
                        (obj.matrix_world @ lp.vert.co)).length * unit_scale
            if length_m <= EPS:
                continue
            a = uv_snapshot[lp] if uv_snapshot is not None else lp[layer].uv
            b = uv_snapshot[end] if uv_snapshot is not None else end[layer].uv
            px_len = sqrt(((b.x-a.x)*w)**2 + ((b.y-a.y)*h)**2)
            if px_len > EPS:
                values.append(px_len / length_m)
    if len(values) < 4:
        return None
    values.sort()
    lo = values[int((len(values)-1)*0.10)]
    hi = values[int((len(values)-1)*0.90)]
    return hi/max(lo, EPS)


def _restore_island_orientation(result, group_loops, original_uv, w, h):
    """Rotate an unwrapped island to retain its original UV orientation.

    The native unwrap solver is untouched. Matching loop coordinates provide
    a least-squares 2D rigid rotation in true pixel space (not normalized UV),
    avoiding errors on non-square canvases. No scale or reflection is applied.
    A near-degenerate correspondence leaves the Blender result unchanged.
    """
    if len(group_loops) < 3:
        return result
    old = [Vector((original_uv[lp].x * w, original_uv[lp].y * h))
           for lp in group_loops]
    new = [Vector((result[lp][0] * w, result[lp][1] * h))
           for lp in group_loops]
    old_center = sum(old, Vector((0.0, 0.0))) / len(old)
    new_center = sum(new, Vector((0.0, 0.0))) / len(new)
    dot = 0.0
    cross = 0.0
    old_spread = new_spread = 0.0
    for a, b in zip(old, new):
        a = a - old_center
        b = b - new_center
        dot += a.dot(b)
        cross += a.x * b.y - a.y * b.x
        old_spread += a.length_squared
        new_spread += b.length_squared
    if old_spread <= EPS or new_spread <= EPS:
        return result
    if dot * dot + cross * cross < 1e-12 * old_spread * new_spread:
        # Symmetry/correspondence is too ambiguous to choose an angle safely.
        return result
    # Angle from new coordinates back toward original orientation.
    angle = -atan2(cross, dot)
    c, si = cos(angle), sin(angle)
    for lp, p in zip(group_loops, new):
        q = p - new_center
        rotated = Vector((c*q.x - si*q.y, si*q.x + c*q.y)) + new_center
        result[lp] = (rotated.x / w, rotated.y / h)
    return result


def _smart_unwrap_geometry(context):
    """Unwrap only fully selected UV faces; preserve all nonselected UV loops.

    Mesh seam flags may be used temporarily at the region border, but are
    ALWAYS restored to their original values. Native unwrap acts
    only on temporarily selected UV faces; any accidental edits to other UV
    loops are explicitly reverted. Existing UV islands are used only to group
    operations, NEVER to expand the affected selection.
    """
    st = context.scene.smart_uv_density
    obj = context.edit_object
    if obj is None or obj.type != 'MESH':
        raise ValueError('Enter Edit Mode on a mesh.')
    bm = bmesh.from_edit_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.verts.index_update()
    layer = bm.loops.layers.uv.active
    if layer is None:
        raise ValueError('The mesh has no active UV map.')
    # Resolve the active Canvas exactly once at invocation. Native unwrap may
    # change Blender context/selection temporarily, but the pixel basis must
    # remain fixed for unwrap, density, distortion and output conversion.
    w, h = _texture_size(st, context)
    unit_scale = float(context.scene.unit_settings.scale_length)
    if unit_scale <= EPS:
        unit_scale = 1.0
    if not isfinite(st.target) or st.target <= EPS:
        raise ValueError('Target px/m must be a positive finite number.')

    groups, face_count = _selected_face_groups(context, bm, layer)
    faces = list(bm.faces)
    loops = [lp for face in faces for lp in face.loops]
    original_uv = {lp: lp[layer].uv.copy() for lp in loops}
    original_vsel = {v: v.select for v in bm.verts}
    original_esel = {e: e.select for e in bm.edges}
    original_fsel = {f: f.select for f in faces}
    original_uvsel = {lp: _uv_selection(lp, layer) for lp in loops}
    original_seams = {e: e.seam for e in bm.edges}
    original_sync = context.scene.tool_settings.use_uv_select_sync
    computed = {}
    quad_count = 0
    try:
        context.scene.tool_settings.use_uv_select_sync = False
        for group in groups:
            group_faces = set(group)
            group_loops = [lp for face in group for lp in face.loops]
            original_center_px = _center_px(group_loops, layer, w, h, original_uv)

            # Each group begins with the original unmodified UV mapping.
            for lp in loops:
                lp[layer].uv[:] = original_uv[lp]
                selected = lp in group_loops
                _set_uv_selection(lp, layer, selected, selected)
            for face in faces:
                face.select_set(face in group_faces)

            if len(group) == 1 and len(group[0].loops) == 4:
                # This direct planar mapping preserves the old face orientation
                # and obtains BOTH UV directions from world-space geometry.
                face_loops = list(group[0].loops)
                points = [obj.matrix_world @ lp.vert.co for lp in face_loops]
                u_edge = points[1] - points[0]
                v_edge = points[3] - points[0]
                if u_edge.length <= EPS or v_edge.length <= EPS:
                    raise ValueError('Degenerate quad: zero-length edge.')
                basis_u = u_edge.normalized()
                orth_v = v_edge - basis_u * v_edge.dot(basis_u)
                if orth_v.length <= EPS:
                    raise ValueError('Degenerate quad: adjacent edges parallel.')
                basis_v = orth_v.normalized()
                old_px = [Vector((lp[layer].uv.x*w, lp[layer].uv.y*h)) for lp in face_loops]
                along = old_px[1] - old_px[0]
                if along.length <= EPS:
                    along = Vector((1.0, 0.0))
                along.normalize()
                signed = ((old_px[1].x-old_px[0].x)*(old_px[3].y-old_px[0].y)
                          -(old_px[1].y-old_px[0].y)*(old_px[3].x-old_px[0].x))
                perpendicular = Vector((-along.y, along.x)) * (-1 if signed < 0 else 1)
                new_px = []
                for pt in points:
                    delta = pt-points[0]
                    new_px.append((along*delta.dot(basis_u)+perpendicular*delta.dot(basis_v))*(unit_scale*st.target))
                center = sum(new_px, Vector((0.0,0.0)))/len(new_px)
                target_center = original_center_px if st.keep_position else center
                result = {lp: ((p-center+target_center).x/w, (p-center+target_center).y/h)
                          for lp,p in zip(face_loops,new_px)}
                quad_count += 1
            else:
                # Temporary boundary seams isolate ONLY the selected UV region.
                # This honors pre-existing UV cuts even if the mesh seam flag
                # was never marked (common on a newly created cylinder/sphere).
                # The finally block restores every mesh seam flag exactly.
                boundary_edges = set()
                for f in group:
                    for lp in f.loops:
                        if any(other not in group_faces for other in lp.edge.link_faces):
                            boundary_edges.add(lp.edge)
                for edge in boundary_edges:
                    edge.seam = True
                bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
                status = bpy.ops.uv.unwrap(method=st.unwrap_mode, correct_aspect=False,
                                           fill_holes=False, margin=0.0)
                if 'FINISHED' not in status:
                    raise ValueError('Blender Unwrap did not finish. Check selected faces / UV topology.')
                # Native unwrap uses isotropic geometry coordinates when
                # correct_aspect=False. Convert BOTH axes using same factor.
                native = {lp: Vector((lp[layer].uv.x*w, lp[layer].uv.y*w)) for lp in group_loops}
                mesh_area = sum(_world_area(f,obj.matrix_world,unit_scale) for f in group)
                px_area = sum(_tessellated_area([Vector((native[lp].x,native[lp].y,0.0)) for lp in f.loops])
                              for f in group)
                if mesh_area <= EPS or px_area <= EPS:
                    raise ValueError('Unwrap produced a zero-area result. Select a valid UV face region.')
                measured = sqrt(px_area/mesh_area)
                factor = st.target/measured if st.unwrap_set_density else 1.0
                if not isfinite(factor) or not (0.001 < factor < 1000):
                    raise ValueError('Unsafe UV scale. Unwrap cancelled without changing UVs.')
                center = sum(native.values(),Vector((0.0,0.0)))/len(native)
                target_center = original_center_px if st.keep_position else center
                result = {}
                for lp,point in native.items():
                    p = target_center+(point-center)*factor
                    result[lp]=(p.x/w,p.y/h)
            # Preserve the original angle after native Unwrap; this operation
            # is a rotation only, so texel density, scale and UV area stay put.
            if len(group) > 1:
                _restore_island_orientation(result, group_loops, original_uv, w, h)
            if any(not isfinite(c) or abs(c)>1e7 for uv in result.values() for c in uv):
                raise ValueError('Unwrap produced invalid UV coordinates.')
            computed.update(result)

        # Apply computed loops only; ALL other UV loop coordinates untouched.
        for lp,uv in original_uv.items():
            lp[layer].uv[:] = computed.get(lp,uv)
        for group in groups:
            mesh_area, px_area, density = _metrics(group,obj,layer,w,h,unit_scale)
            if density is None or not isfinite(density):
                raise ValueError('Unwrap created collapsed UVs; original UVs restored.')
            if st.unwrap_set_density and abs(density/st.target-1)>0.02:
                raise ValueError('Texel density exceeds 2% tolerance; original UVs restored.')
            # Catch a new long/narrow UV distortion that an area-only texel
            # density measurement (geometric mean) would completely miss.
            if st.guard_distortion and len(group) > 1:
                before = _group_edge_density_spread(group,obj,layer,w,h,unit_scale,original_uv)
                after = _group_edge_density_spread(group,obj,layer,w,h,unit_scale)
                if (before is not None and after is not None and
                        after > max(4.0, before * 1.35)):
                    raise ValueError(
                        f'UV edge stretch worsened (spread {before:.1f} -> {after:.1f}). '
                        'Original UVs restored. Check UV cuts or add seams.')
    except Exception:
        for lp,uv in original_uv.items():
            lp[layer].uv[:] = uv
        raise
    finally:
        for edge,seam in original_seams.items():
            edge.seam=seam
        for face,selected in original_fsel.items():
            face.select_set(selected)
        for edge,selected in original_esel.items():
            edge.select_set(selected)
        for vert,selected in original_vsel.items():
            vert.select_set(selected)
        for lp,flags in original_uvsel.items():
            _set_uv_selection(lp,layer,*flags)
        context.scene.tool_settings.use_uv_select_sync=original_sync
        bmesh.update_edit_mesh(obj.data,loop_triangles=False,destructive=False)
    return len(groups),quad_count,face_count


class SMARTUV_OT_smart_unwrap(bpy.types.Operator):
    bl_idname = 'smart_uv.smart_unwrap'
    bl_label = 'Smart Unwrap'
    bl_description = ('Unwrap only fully selected UV faces in one click. Never permanently mark seams or auto-recover seams.')
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return (context.area is not None and context.area.type == 'IMAGE_EDITOR'
                and context.edit_object is not None and context.edit_object.type == 'MESH')

    def execute(self, context):
        try:
            count, quads, faces = _smart_unwrap_geometry(context)
        except Exception as exc:
            self.report({'ERROR'}, 'Smart Unwrap cancelled (UV restored): ' + str(exc))
            return {'CANCELLED'}
        self.report({'INFO'}, f'Smart Unwrap: {faces} face(s), {count} region(s), {quads} quads. Original seam marks preserved.')
        return {'FINISHED'}


class SMARTUV_OT_relax_uv(bpy.types.Operator):
    bl_idname = 'smart_uv.relax_selected'
    bl_label = 'Relax UV'
    bl_description = ('Minimize Stretch in pixel-corrected space without relying on a material image')
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return (context.area is not None and context.area.type == 'IMAGE_EDITOR'
                and context.edit_object is not None and context.edit_object.type == 'MESH')

    def execute(self, context):
        try:
            count, skipped = _native_operation(context, 'RELAX')
        except (ValueError, RuntimeError, TypeError, AttributeError) as exc:
            self.report({'ERROR'}, 'Relax failed; UV restored: ' + str(exc))
            return {'CANCELLED'}
        self.report({'INFO'}, f'Relaxed {count} island(s), skipped {skipped} single quads. Density preserved when enabled.')
        return {'FINISHED'}




# --- Additional UV workflow tools (0.4.0) ---
# No automatic seam generation. All UV geometry is processed in normalized UV
# coordinates but align and stitch use pixel coordinates so non-square images
# have the correct geometric aspect.

def _tool_context(context):
    if context.area is None or context.area.type != 'IMAGE_EDITOR':
        raise ValueError('Open the UV Editor to use this tool.')
    obj = context.edit_object
    if obj is None or obj.type != 'MESH':
        raise ValueError('Enter Edit Mode on a mesh.')
    bm = bmesh.from_edit_mesh(obj.data)
    layer = bm.loops.layers.uv.active
    if layer is None:
        raise ValueError('Mesh needs a UV map.')
    st = context.scene.smart_uv_density
    w, h = int(st.width), int(st.height)
    if not w or not h:
        raise ValueError('Canvas needs valid dimensions.')
    return obj,bm,layer,st,w,h


def _tool_selection(context,bm,layer):
    sync = context.scene.tool_settings.use_uv_select_sync
    selected_faces = {f for f in bm.faces if (f.select if sync else all(_uv_selected(l,layer,False) for l in f.loops))}
    return selected_faces


def _edge_uv_selected(loop,layer,sync):
    if sync:
        return bool(loop.edge.select)
    return _uv_selection(loop,layer)[1]


def _pick_single_edge(context,bm,layer):
    """Resolve exactly one explicitly selected UV edge, without guessing.

    UV face selection can keep edge flags on thousands of loops. A tool that
    guesses the "active" edge in that case could rotate an unrelated island.
    Require UV Edge Select with UV Sync OFF (or Mesh Edge Select with sync ON).
    """
    tools=context.scene.tool_settings
    sync=tools.use_uv_select_sync
    if sync:
        if tuple(tools.mesh_select_mode)!=(False, True, False):
            raise ValueError('UV Sync is ON: switch to Mesh Edge Select and select one edge, or turn UV Sync OFF.')
        edges=[e for e in bm.edges if e.select and not e.hide]
        if len(edges)!=1:
            raise ValueError(f'Select exactly one mesh edge; found {len(edges)}. Deselect all first.')
        edge=edges[0]
        loops=[l for l in edge.link_loops if not l.face.hide]
        if not loops:
            raise ValueError('Selected edge has no visible UV face.')
        return loops[0]

    if tools.uv_select_mode!='EDGE':
        raise ValueError('Switch UV Editor to Edge Select (2), deselect all (Alt+A), then choose one edge.')

    # Only authoritative UV edge flags. Do not fall back to a pair of selected
    # UV vertices, which is ambiguous in Face and Vertex selection modes.
    bm.edges.index_update()
    flagged=[]
    for f in bm.faces:
        if f.hide or not f.select:
            continue
        for l in f.loops:
            if _uv_selection(l,layer)[1]:
                flagged.append(l)
    if not flagged:
        raise ValueError('No UV edge selected. Select one edge in UV Edge Select mode.')

    # Both adjacent faces can represent the *same* UV edge; deduplicate using
    # the corresponding mesh edge and its actual UV endpoints.
    distinct={}
    for l in flagged:
        a,b=_edge_signature(l,layer)
        key=(l.edge.index,round(a.x,6),round(a.y,6),round(b.x,6),round(b.y,6))
        distinct[key]=l
    if len(distinct)!=1:
        raise ValueError(f'{len(distinct)} UV edges are selected. In UV Edge Select, press Alt+A, then select ONLY the reference edge.')
    return next(iter(distinct.values()))


def _pick_align_reference_edge(context, bm, layer):
    """Find the single UV edge *visibly* selected in UV Edge mode.

    Blender 5.x stores UV edge and UV vertex flags separately. Some edit
    operations leave edge flags set while their endpoint UV vertices are no
    longer selected. We prefer edge+endpoint-confirmed candidates, and refuse
    ambiguous states rather than rotating a random island.

    This resolver is exclusive to Align. Stitch retains its prior behavior.
    """
    ts = context.scene.tool_settings
    if ts.use_uv_select_sync:
        return _pick_single_edge(context, bm, layer)
    if ts.uv_select_mode != 'EDGE':
        raise ValueError('Use UV Edge Select (2) with UV Sync OFF, then select one edge.')
    bm.edges.index_update()
    candidates = {}
    confirmed = {}
    for face in bm.faces:
        if face.hide or not face.select:
            continue
        for loop in face.loops:
            v_selected, e_selected = _uv_selection(loop, layer)
            if not e_selected:
                continue
            uv_a, uv_b = _edge_signature(loop, layer)
            key = (loop.edge.index, round(uv_a.x, 7), round(uv_a.y, 7),
                   round(uv_b.x, 7), round(uv_b.y, 7))
            candidates.setdefault(key, loop)
            if v_selected and _uv_selection(loop.link_loop_next, layer)[0]:
                confirmed.setdefault(key, loop)
    if not candidates:
        raise ValueError('No selected UV edge found. In UV Edge Select press Alt+A, then select one edge.')
    # The endpoint test prevents interpreting old UV edge selection flags as
    # active edges, but never silently guess if multiple remain confirmed.
    if len(confirmed) == 1:
        return next(iter(confirmed.values()))
    if len(confirmed) > 1:
        raise ValueError(f'{len(confirmed)} UV edges have selected endpoints. Press Alt+A and select one edge only.')
    if len(candidates) == 1:
        return next(iter(candidates.values()))
    raise ValueError(f'{len(candidates)} UV edge flags found but none have selected endpoints. Press Alt+A and reselect one edge.')


def _pixel_uv(loop,layer,w,h):
    uv = loop[layer].uv
    return Vector((uv.x*w,uv.y*h))


def _all_uv_snapshot(bm,layer):
    return {l:l[layer].uv.copy() for f in bm.faces for l in f.loops}


def _uv_restore(snapshot,layer):
    for loop,uv in snapshot.items():
        loop[layer].uv = uv


def _point_side(a,b,p):
    return (b.x-a.x)*(p.y-a.y) - (b.y-a.y)*(p.x-a.x)


def _point_inside_strict(point,poly,eps=1e-5):
    # Strict interior only. Touching a shared border is legal for stitched UVs.
    x,y=point.x,point.y
    inside=False
    for i in range(len(poly)):
        a,b=poly[i],poly[(i+1)%len(poly)]
        if abs(_point_side(a,b,point)) < eps and min(a.x,b.x)-eps <= x <= max(a.x,b.x)+eps and min(a.y,b.y)-eps <= y <= max(a.y,b.y)+eps:
            return False
        if ((a.y>y)!=(b.y>y)) and x < (b.x-a.x)*(y-a.y)/(b.y-a.y)+a.x:
            inside=not inside
    return inside


def _segments_cross_strict(a,b,c,d,eps=1e-6):
    x1,x2=_point_side(a,b,c),_point_side(a,b,d)
    y1,y2=_point_side(c,d,a),_point_side(c,d,b)
    return (x1*x2 < -eps and y1*y2 < -eps)


def _polys_interior_overlap(p,q):
    # Early AABB reject; then strict edge crossing or sample points strictly inside.
    if max(x.x for x in p) <= min(x.x for x in q)+1e-5 or max(x.x for x in q) <= min(x.x for x in p)+1e-5:
        return False
    if max(x.y for x in p) <= min(x.y for x in q)+1e-5 or max(x.y for x in q) <= min(x.y for x in p)+1e-5:
        return False
    for i in range(len(p)):
        for j in range(len(q)):
            if _segments_cross_strict(p[i],p[(i+1)%len(p)],q[j],q[(j+1)%len(q)]):
                return True
    # Centroids and edge midpoints catch most polygon containments. Concave
    # polygons are handled conservatively: reject uncertain overlaps upstream.
    samples_p = p + [(p[i]+p[(i+1)%len(p)])*0.5 for i in range(len(p))] + [sum(p,Vector((0,0)))/len(p)]
    samples_q = q + [(q[i]+q[(i+1)%len(q)])*0.5 for i in range(len(q))] + [sum(q,Vector((0,0)))/len(q)]
    return any(_point_inside_strict(pt,q) for pt in samples_p) or any(_point_inside_strict(pt,p) for pt in samples_q)


def _rotate_uv_island_px(loops, layer, w, h, angle):
    # Rotate in pixel-space, not normalized UV-space, so non-square canvases
    # do not distort the island or its texel density.
    center=sum((_pixel_uv(l,layer,w,h) for l in loops),Vector((0,0)))/len(loops)
    c,s=cos(angle),sin(angle)
    rotated={}
    for loop in loops:
        v=_pixel_uv(loop,layer,w,h)-center
        r=center+Vector((c*v.x-s*v.y,s*v.x+c*v.y))
        rotated[loop]=(r.x/w,r.y/h)
    for loop,uv in rotated.items():
        loop[layer].uv=uv


def _align_max_pixel_stretch(faces, snapshot, layer, w, h):
    max_error = 0.0
    for face in faces:
        for loop in face.loops:
            nxt = loop.link_loop_next
            a0, b0 = snapshot[loop], snapshot[nxt]
            a1, b1 = loop[layer].uv, nxt[layer].uv
            old_len = ((a0.x-b0.x)**2*w*w + (a0.y-b0.y)**2*h*h)**0.5
            new_len = ((a1.x-b1.x)**2*w*w + (a1.y-b1.y)**2*h*h)**0.5
            if old_len > 1e-5:
                max_error = max(max_error, abs(new_len-old_len)/old_len)
    return max_error


class SMARTUV_OT_pick_target_edge(bpy.types.Operator):
    """Choose the precise UV edge under the cursor, independent of mesh Sync."""
    bl_idname = 'smart_uv.pick_target_edge'
    bl_label = 'Pick Target UV Edge'
    bl_description = ('Click an actual UV edge in the editor to designate one island. '
                      'Then press Auto Align Edge. Esc or right-click cancels.')
    bl_options = {'REGISTER'}

    @classmethod
    def poll(cls, context):
        return (context.area is not None and context.area.type == 'IMAGE_EDITOR'
                and context.edit_object is not None
                and context.edit_object.type == 'MESH')

    def invoke(self, context, event):
        self._area_ptr = context.area.as_pointer()
        self._obj_ptr = context.edit_object.as_pointer()
        clear_target_pick()
        context.window_manager.modal_handler_add(self)
        self.report({'INFO'}, 'Click exactly one UV edge in the UV Editor; Esc cancels.')
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        if event.type in {'ESC', 'RIGHTMOUSE'} and event.value == 'PRESS':
            clear_target_pick()
            self.report({'INFO'}, 'UV target pick cancelled.')
            return {'CANCELLED'}
        if event.type != 'LEFTMOUSE' or event.value != 'PRESS':
            return {'PASS_THROUGH'}
        area = context.area
        obj = context.edit_object
        if not area or area.as_pointer() != self._area_ptr or not obj or obj.as_pointer() != self._obj_ptr:
            clear_target_pick()
            self.report({'WARNING'}, 'UV Editor or object changed; pick cancelled.')
            return {'CANCELLED'}
        # Modal events may originate in the panel (UI region). Only a click
        # inside the editor canvas should be interpreted as a UV-edge pick.
        region = next((r for r in area.regions if r.type == 'WINDOW'
                       and r.x <= event.mouse_x < r.x+r.width
                       and r.y <= event.mouse_y < r.y+r.height), None)
        if region is None:
            return {'RUNNING_MODAL'}
        rx = event.mouse_x-region.x
        ry = event.mouse_y-region.y
        try:
            bm = bmesh.from_edit_mesh(obj.data)
            layer = bm.loops.layers.uv.active
            if layer is None:
                raise ValueError('No active UV map.')
            bm.faces.ensure_lookup_table()
            bm.faces.index_update()
            best = None
            best_dist2 = 14.0 ** 2  # 14 screen pixels; no across-island guessing.
            for face in bm.faces:
                if face.hide:
                    continue
                for k, lp in enumerate(face.loops):
                    a = lp[layer].uv
                    b = lp.link_loop_next[layer].uv
                    ax, ay = region.view2d.view_to_region(a.x, a.y, clip=False)
                    bx, by = region.view2d.view_to_region(b.x, b.y, clip=False)
                    dx, dy = bx-ax, by-ay
                    denom = dx*dx+dy*dy
                    if denom < 1e-5:
                        continue
                    t = max(0.0, min(1.0, ((rx-ax)*dx+(ry-ay)*dy)/denom))
                    d2 = (rx-(ax+t*dx))**2 + (ry-(ay+t*dy))**2
                    if d2 < best_dist2:
                        best_dist2 = d2
                        best = (face.index, k, (a.x,a.y), (b.x,b.y))
            if best is None:
                self.report({'WARNING'}, 'No UV edge within 14 screen pixels. Zoom in and try again.')
                return {'RUNNING_MODAL'}
            # Distinct UV edges can overlap exactly. A cursor click alone
            # cannot disambiguate them; refuse rather than arbitrarily pick.
            fi, li, a, b = best
            winner_face = bm.faces[fi]
            winner_loop = winner_face.loops[li]
            competitors = set()
            for face in bm.faces:
                if face.hide:
                    continue
                for lp in face.loops:
                    u, v = lp[layer].uv, lp.link_loop_next[layer].uv
                    aa, bb = (u.x,u.y), (v.x,v.y)
                    if ((abs(aa[0]-a[0])<1e-6 and abs(aa[1]-a[1])<1e-6 and
                         abs(bb[0]-b[0])<1e-6 and abs(bb[1]-b[1])<1e-6) or
                        (abs(aa[0]-b[0])<1e-6 and abs(aa[1]-b[1])<1e-6 and
                         abs(bb[0]-a[0])<1e-6 and abs(bb[1]-a[1])<1e-6)):
                        competitors.add(lp.face)
            groups = _islands(bm, layer)
            face_group = {f:i for i,g in enumerate(groups) for f in g}
            if len({face_group[f] for f in competitors}) > 1:
                self.report({'WARNING'}, 'UV edges from different islands overlap exactly. Move one island apart before picking.')
                return {'CANCELLED'}
            set_target_pick(obj, layer, fi, li, a, b)
            self.report({'INFO'}, 'Target UV edge captured. Press Auto Align Edge.')
            return {'FINISHED'}
        except (ValueError, RuntimeError, AttributeError, IndexError) as exc:
            clear_target_pick()
            self.report({'WARNING'}, 'Pick UV edge: '+str(exc))
            return {'CANCELLED'}


class SMARTUV_OT_align_edge(bpy.types.Operator):
    bl_idname = 'smart_uv.align_selected_edge'
    bl_label = 'Auto Align UV by Selected Edge'
    bl_description = ('Align UV islands using one selected reference edge. Supports UV Sync OFF or Mesh Edge Select with UV Sync ON.')
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return (context.area is not None and context.area.type == 'IMAGE_EDITOR'
                and context.edit_object is not None and context.edit_object.type == 'MESH')

    def execute(self, context):
        obj = None
        snapshot = None
        try:
            obj, bm, layer, st, w, h = _tool_context(context)
            ts = context.scene.tool_settings
            if ts.use_uv_select_sync:
                # New isolated resolver. UV Sync OFF keeps the original native
                # Blender operator path completely unchanged.
                groups = _islands(bm, layer)
                targets = resolve_picked_target(obj, bm, layer, groups, validate_selection=True)
                if targets is None:
                    targets = resolve_sync_edge_islands(bm, layer, ts, groups)
                snapshot = _all_uv_snapshot(bm, layer)
                affected = set()
                # Rotate only the UV island resolved by Blender's UV edge
                # selection. Never rotate all islands bordering a seam.
                for group, reference in targets:
                    all_loops = [l for f in group for l in f.loops]
                    start_uv, end_uv = _edge_signature(reference, layer)
                    dx = (end_uv.x - start_uv.x) * w
                    dy = (end_uv.y - start_uv.y) * h
                    if dx * dx + dy * dy < 1e-12:
                        raise ValueError('Reference UV edge has zero pixel length; no island was changed.')
                    angle = atan2(dy, dx)
                    # Auto-orthogonal: preserve the closest axis orientation.
                    # Near-vertical edges align to V; near-horizontal edges to U.
                    # This fixes the near-90-degree island spin seen in v0.5.3.
                    # Use pixel-space dx/dy to support non-square textures.
                    target_angle = round(angle / (pi / 2)) * (pi / 2)
                    correction = target_angle - angle
                    _rotate_uv_island_px(all_loops, layer, w, h, correction)
                    affected.update(group)
                moved = [loop for loop, uv in snapshot.items()
                         if (loop[layer].uv - uv).length > 1e-8]
                if not moved:
                    raise ValueError('Selected reference edge is already axis-aligned; UV unchanged.')
                max_rel_error = _align_max_pixel_stretch(affected, snapshot, layer, w, h)
                if max_rel_error > 0.002:
                    raise ValueError(f'UV Sync Align changed pixel edge lengths ({max_rel_error*100:.3f}%). Restored.')
                bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
                clear_target_pick()
                self.report({'INFO'}, f'UV Sync Align: {len(targets)} target island(s), {len(moved)} UV corners; pixel stretch {max_rel_error*100:.3f}%.')
                return {'FINISHED'}
            if ts.uv_select_mode != 'EDGE':
                raise ValueError('Turn OFF UV Sync and use UV Edge Select (2). Select one edge, then press Align.')

            # Native Blender edge selection is authoritative. Do not guess a
            # reference edge from BMesh loop flags: Blender can retain old
            # edge/vertex flags not equivalent to the highlighted UV edge.
            snapshot = _all_uv_snapshot(bm, layer)
            # Blender's core UV solver rotates the entire selected island(s).
            # The active UV Editor image is synchronized with our canvas size.
            result = bpy.ops.uv.align_rotation(
                method='EDGE', axis='X', correct_aspect=True)
            if 'FINISHED' not in result:
                raise ValueError('Blender native Align Rotation did not finish.')

            # Blender native operators can update the edit BMesh in place.
            # Compare the actual UV coordinates, not the success return code.
            moved = [loop for loop, uv in snapshot.items()
                     if (loop[layer].uv - uv).length > 1e-8]
            if not moved:
                self.report({'WARNING'},
                            'No UV coordinates changed. In UV Edge Select, press Alt+A, select one slanted UV edge, then Align.')
                return {'CANCELLED'}

            # Check that texel-edge lengths remain unchanged in pixel space.
            # A rigid rotation must not stretch UVs, even on 1024x4096 images.
            # Only affected face edges are sampled. All other faces are left alone.
            changed_faces = {loop.face for loop in moved}
            max_rel_error = 0.0
            for face in changed_faces:
                for loop in face.loops:
                    nxt = loop.link_loop_next
                    a0, b0 = snapshot[loop], snapshot[nxt]
                    a1, b1 = loop[layer].uv, nxt[layer].uv
                    old_len = ((a0.x-b0.x)**2 * w*w + (a0.y-b0.y)**2 * h*h)**0.5
                    new_len = ((a1.x-b1.x)**2 * w*w + (a1.y-b1.y)**2 * h*h)**0.5
                    if old_len > 1e-5:
                        max_rel_error = max(max_rel_error, abs(new_len-old_len)/old_len)
            if max_rel_error > 0.002:
                _uv_restore(snapshot, layer)
                bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
                raise ValueError(f'Native Align changed pixel edge lengths ({max_rel_error*100:.2f}%). UV restored. Check canvas/image aspect ratio.')
            bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
            self.report({'INFO'}, f'Native Edge Align applied: {len(changed_faces)} face(s), {len(moved)} UV corners changed; pixel stretch {max_rel_error*100:.3f}%.')
            return {'FINISHED'}
        except (ValueError, RuntimeError, TypeError, AttributeError) as exc:
            if obj is not None and snapshot is not None:
                try:
                    _uv_restore(snapshot, obj.data and bmesh.from_edit_mesh(obj.data).loops.layers.uv.active)
                    bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
                except Exception:
                    pass
            clear_target_pick()
            self.report({'WARNING'}, 'Align cancelled: ' + str(exc))
            return {'CANCELLED'}


def _selected_uv_island_groups_for_rotate(context, bm, layer):
    """Resolve islands by UV selection, preferring complete islands in vertex mode.

    In Blender a seam/shared mesh vertex can be selected in multiple UV islands
    while the artist selects all vertices in only one UV element. A single
    selected corner is not enough to decide that its neighbouring island should
    rotate. Complete-island priority prevents this selection spillover.
    """
    tools = context.scene.tool_settings
    sync = bool(tools.use_uv_select_sync)
    mode = tools.uv_select_mode
    groups = _islands(bm, layer)
    candidates = []
    complete = []
    for group in groups:
        loops = [l for f in group if not f.hide for l in f.loops]
        if not loops:
            continue
        if sync:
            mesh_mode = tuple(tools.mesh_select_mode)
            if mesh_mode[2]:
                selected = [l for l in loops if l.face.select]
            elif mesh_mode[1]:
                selected = [l for l in loops if l.edge.select and not l.edge.hide]
            else:
                selected = [l for l in loops if l.vert.select and not l.vert.hide]
        elif mode == 'FACE':
            selected = [l for l in loops if all(_uv_selection(x, layer)[0] for x in l.face.loops)]
        elif mode == 'EDGE':
            selected = [l for l in loops if _uv_selection(l, layer)[1]]
        else:
            selected = [l for l in loops if _uv_selection(l, layer)[0]]
        if selected:
            candidates.append(group)
            if len(selected) == len(loops):
                complete.append(group)

    if not candidates:
        raise ValueError('Select a UV vertex, edge, face or island before Rotate 90°.')
    # Vertex and Island selection: complete UV islands take precedence over
    # neighbouring islands sharing selected mesh vertices at the seam.
    if (sync and tools.mesh_select_mode[0]) or (not sync and mode in {'VERTEX', 'ISLAND'}):
        if complete:
            return complete
        if len(candidates) > 1:
            raise ValueError('Ambiguous UV vertex selection across multiple islands. Select the full target island or use UV Edge/Island mode.')
    return candidates


class SMARTUV_OT_rotate_island_90(bpy.types.Operator):
    bl_idname='smart_uv.rotate_island_90'
    bl_label='Rotate UV Island 90°'
    bl_description='Rotate each selected UV island clockwise 90 degrees; works with UV Face, Edge, Vertex, or Island selection, and leaves selection flags untouched'
    bl_options={'REGISTER','UNDO'}

    @classmethod
    def poll(cls,context):
        return context.area is not None and context.area.type=='IMAGE_EDITOR' and context.edit_object is not None and context.edit_object.type=='MESH'

    def execute(self,context):
        before = None
        obj = None
        try:
            obj,bm,layer,st,w,h=_tool_context(context)
            groups=_selected_uv_island_groups_for_rotate(context,bm,layer)
            # Snapshot only affected loops; selection, topology and seams untouched.
            loops=[l for g in groups for f in g for l in f.loops]
            before={l:l[layer].uv.copy() for l in loops}
            for group in groups:
                island_loops=[l for f in group for l in f.loops]
                _rotate_uv_island_px(island_loops,layer,w,h,-pi/2)
            moved=sum(1 for l,uv in before.items() if (l[layer].uv-uv).length>1e-8)
            if not moved:
                raise ValueError('Rotate produced no UV coordinate change. Original UV preserved.')
            bmesh.update_edit_mesh(obj.data,loop_triangles=False,destructive=False)
            self.report({'INFO'},f'Rotated {len(groups)} UV island(s) clockwise 90°; {moved} UV corners changed.')
            return {'FINISHED'}
        except (ValueError,StopIteration) as exc:
            if before is not None and obj is not None:
                for l, uv in before.items(): l[layer].uv=uv
                bmesh.update_edit_mesh(obj.data,loop_triangles=False,destructive=False)
            self.report({'WARNING'},str(exc))
            return {'CANCELLED'}


class SMARTUV_OT_quad_grid(bpy.types.Operator):
    bl_idname = 'smart_uv.quad_grid'
    bl_label = 'Straighten Quad Strip'
    bl_description = 'Use Blender Follow Active Quads; make a selected quad active and select the entire quad strip'
    bl_options = {'REGISTER','UNDO'}

    @classmethod
    def poll(cls,context):
        return context.area is not None and context.area.type=='IMAGE_EDITOR' and context.edit_object is not None and context.edit_object.type=='MESH'

    def execute(self,context):
        try:
            obj,bm,layer,st,w,h=_tool_context(context)
            faces=_tool_selection(context,bm,layer)
            if len(faces)<2 or any(len(f.verts)!=4 for f in faces):
                raise ValueError('Select at least two complete quad UV faces (no triangles or n-gons).')
            active=bm.faces.active
            if active not in faces:
                raise ValueError('Choose an active quad face as the straight-grid reference.')
            original=_all_uv_snapshot(bm,layer)
            seam={e:e.seam for e in bm.edges}
            # Blender's native follow-active solver handles multiple quad rows.
            try:
                result=bpy.ops.uv.follow_active_quads(mode=st.quad_mode)
                if 'FINISHED' not in result:
                    raise RuntimeError('Blender Follow Active Quads could not process the selection.')
                # Native operator can extend to faces outside the explicit UV selection;
                # force all non-selected UV faces to original coordinates.
                for f in bm.faces:
                    if f not in faces:
                        for l in f.loops: l[layer].uv=original[l]
                for f in faces:
                    if len({(round(l[layer].uv.x,8),round(l[layer].uv.y,8)) for l in f.loops})<3:
                        raise ValueError('Quad grid became degenerate; restored original UVs.')
            except Exception:
                _uv_restore(original,layer)
                raise
            finally:
                for edge,flag in seam.items(): edge.seam=flag
                bmesh.update_edit_mesh(obj.data,loop_triangles=False,destructive=False)
            self.report({'INFO'},f'Straightened {len(faces)} selected quads using active quad; unselected UV faces retained.')
            return {'FINISHED'}
        except (ValueError,RuntimeError,TypeError) as exc:
            self.report({'WARNING'},str(exc));return {'CANCELLED'}


class SMARTUV_OT_guarded_stitch(bpy.types.Operator):
    bl_idname = 'smart_uv.guarded_stitch'
    bl_label = 'Guarded Stitch Edge'
    bl_description = 'Join exactly two UV islands along one selected shared mesh edge; do not merge unrelated nearby borders or alter mesh seams'
    bl_options = {'REGISTER','UNDO'}

    @classmethod
    def poll(cls,context):
        return context.area is not None and context.area.type=='IMAGE_EDITOR' and context.edit_object is not None and context.edit_object.type=='MESH'

    def execute(self,context):
        try:
            obj,bm,layer,st,w,h=_tool_context(context)
            l0=_pick_single_edge(context,bm,layer)
            if len(l0.edge.link_faces)!=2:
                raise ValueError('Select an interior mesh edge shared by exactly two faces.')
            l1=next((l for l in l0.edge.link_loops if l.face!=l0.face),None)
            if l1 is None:
                raise ValueError('No neighboring face exists on this edge.')
            groups=_islands(bm,layer)
            fixed=next(g for g in groups if l0.face in g)
            moving=next(g for g in groups if l1.face in g)
            if fixed is moving:
                raise ValueError('The selected edge already belongs to one continuous UV island.')
            # Map the same mesh endpoints, irrespective of the opposite loop order.
            def endpoints(lp):
                return {lp.vert:_pixel_uv(lp,layer,w,h),lp.link_loop_next.vert:_pixel_uv(lp.link_loop_next,layer,w,h)}
            target=endpoints(l0); source=endpoints(l1)
            verts=list(target.keys())
            a,b=target[verts[0]],target[verts[1]]
            p,q=source[verts[0]],source[verts[1]]
            if (p-q).length <= 1e-7 or (a-b).length <= 1e-7:
                raise ValueError('Zero-length boundary: cannot stitch safely.')
            if abs((p-q).length-(a-b).length) > st.stitch_tolerance:
                raise ValueError('Edge lengths mismatch beyond Stitch Tolerance (px).')
            # Rotate, translate and, only minimally, fit the entire adjacent island.
            ratio=(b-a).length/(q-p).length
            if ratio < 0.95 or ratio > 1.05:
                raise ValueError('UV boundary edge requires >5% scaling: stitch rejected to protect texel density.')
            theta=atan2((b-a).y,(b-a).x)-atan2((q-p).y,(q-p).x)
            c,s=cos(theta),sin(theta)
            moving_loops=[l for f in moving for l in f.loops]
            old={l:l[layer].uv.copy() for l in moving_loops}
            def transform(pt):
                v=pt-p
                return a + ratio*Vector((c*v.x-s*v.y,s*v.x+c*v.y))
            for loop in moving_loops:
                xy=transform(_pixel_uv(loop,layer,w,h))
                loop[layer].uv=(xy.x/w,xy.y/h)
            # Stop if polygon interiors will overlap. Shared edges/vertices may touch.
            fixed_polys=[[ _pixel_uv(l,layer,w,h) for l in f.loops ] for f in fixed]
            moving_polys=[[ _pixel_uv(l,layer,w,h) for l in f.loops ] for f in moving]
            overlaps=False
            if len(fixed_polys)*len(moving_polys)>25000:
                overlaps=True
                error='Too many island face pairs for safe overlap verification (25,000 limit).'
            else:
                for ppoly in fixed_polys:
                    if any(_polys_interior_overlap(ppoly,qpoly) for qpoly in moving_polys):
                        overlaps=True
                        error='Stitch rejected: islands would overlap after snapping.'
                        break
            if overlaps:
                _uv_restore(old,layer)
                bmesh.update_edit_mesh(obj.data,loop_triangles=False,destructive=False)
                raise ValueError(error)
            bmesh.update_edit_mesh(obj.data,loop_triangles=False,destructive=False)
            self.report({'INFO'},'Stitched one shared boundary; seam flags unchanged; no unrelated borders welded.')
            return {'FINISHED'}
        except (ValueError,StopIteration) as exc:
            self.report({'WARNING'},str(exc));return {'CANCELLED'}


def _selected_pack_groups(context, bm, layer):
    """Find touched UV islands from either UV selection or mesh Sync selection.

    Sync ON is resolved through BMesh mesh selection, never stale UV-loop flags.
    """
    sync = bool(context.scene.tool_settings.use_uv_select_sync)
    seeds = set()
    if sync:
        mesh_mode = context.scene.tool_settings.mesh_select_mode
        if mesh_mode[2]:
            seeds = {f for f in bm.faces if f.select and not f.hide}
        elif mesh_mode[1]:
            selected_edges = {e for e in bm.edges if e.select and not e.hide}
            seeds = {f for e in selected_edges for f in e.link_faces if not f.hide}
        else:
            selected_verts = {v for v in bm.verts if v.select and not v.hide}
            seeds = {f for v in selected_verts for f in v.link_faces if not f.hide}
    else:
        mode = context.scene.tool_settings.uv_select_mode
        for face in bm.faces:
            if face.hide:
                continue
            if mode == 'FACE':
                picked = all(_uv_selection(l, layer)[0] for l in face.loops)
            elif mode == 'EDGE':
                picked = any(_uv_selection(l, layer)[1] for l in face.loops)
            else:
                picked = any(_uv_selection(l, layer)[0] for l in face.loops)
            if picked:
                seeds.add(face)
    if not seeds:
        raise ValueError('Select UV islands (Sync OFF) or mesh faces/edges/vertices (Sync ON) before Pack.')
    return [g for g in _islands(bm, layer) if any(f in seeds for f in g)]


def _polygon_area_abs(face, layer, w, h):
    points = [Vector((l[layer].uv.x * w, l[layer].uv.y * h)) for l in face.loops]
    return abs(sum(a.x * b.y - b.x * a.y for a, b in
                   zip(points, points[1:] + points[:1]))) * 0.5



# Progressive Scale Packing (opt-in through existing Scale to Fill checkbox).
# This layer makes only rigid moves / uniform scaling of already-packed UV groups.
# It does not alter any mesh topology, pins, seams or texel geometry.

def _sp_triangles(face, layer, w, h):
    from mathutils.geometry import tessellate_polygon
    pts=[Vector((float(l[layer].uv.x)*w,float(l[layer].uv.y)*h)) for l in face.loops]
    if len(pts)<3: return []
    indices=tessellate_polygon([[Vector((p.x,p.y,0)) for p in pts]])
    return [tuple(pts[int(k)] if isinstance(k, int) else Vector((k.x,k.y)) for k in t) for t in indices]


def _sp_box(tris):
    pts=[p for tri in tris for p in tri]
    return (min(p.x for p in pts),min(p.y for p in pts),
            max(p.x for p in pts),max(p.y for p in pts)) if pts else None


def _sp_tri_intersect(t1,t2,clearance=0.0):
    # SAT for convex triangles.  A positive clearance is enforced conservatively.
    for t in (t1,t2):
        for a,b in zip(t,t[1:]+t[:1]):
            dx,dy=b.x-a.x,b.y-a.y
            length=(dx*dx+dy*dy)**0.5
            if length<1e-9:continue
            nx,ny=-dy/length,dx/length
            a0,a1=sorted((min(p.x*nx+p.y*ny for p in t1), max(p.x*nx+p.y*ny for p in t1)))
            b0,b1=sorted((min(p.x*nx+p.y*ny for p in t2), max(p.x*nx+p.y*ny for p in t2)))
            if a1+clearance<=b0+1e-7 or b1+clearance<=a0+1e-7:
                return False
    return True


def _sp_transform_tris(tris, scale, dx, dy, cx, cy):
    return [tuple(Vector((cx+(p.x-cx)*scale+dx,
                          cy+(p.y-cy)*scale+dy)) for p in tri) for tri in tris]


def _sp_tri_groups_collide(a,b,clearance, budget):
    box_a=_sp_box(a);box_b=_sp_box(b)
    if not box_a or not box_b:return False
    if (box_a[2]+clearance<=box_b[0] or box_b[2]+clearance<=box_a[0] or
        box_a[3]+clearance<=box_b[1] or box_b[3]+clearance<=box_a[1]):return False
    for ta in a:
        ba=_sp_box([ta])
        for tb in b:
            budget[0]-=1
            if budget[0]<0:raise RuntimeError('Progressive collision budget reached')
            bb=_sp_box([tb])
            if (ba[2]+clearance<=bb[0] or bb[2]+clearance<=ba[0] or
                ba[3]+clearance<=bb[1] or bb[3]+clearance<=ba[1]):continue
            if _sp_tri_intersect(ta,tb,clearance):return True
    return False


def _sp_overlap_components(groups, layer, w, h):
    # Overlap groups are established ONCE, before any native pack/scale.
    triangles=[[t for f in isl for t in _sp_triangles(f,layer,w,h)] for isl in groups]
    boxes=[_sp_box(t) for t in triangles]
    parent=list(range(len(groups)))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    checks=[180000]
    for i in range(len(groups)):
        bi=boxes[i]
        if not bi:continue
        for j in range(i+1,len(groups)):
            bj=boxes[j]
            if not bj or bi[2]<=bj[0] or bj[2]<=bi[0] or bi[3]<=bj[1] or bj[3]<=bi[1]:continue
            if _sp_tri_groups_collide(triangles[i],triangles[j],0.0,checks):
                parent[root(j)]=root(i)
    components={}
    for i,g in enumerate(groups):components.setdefault(root(i),[]).extend(g)
    return list(components.values())


def _sp_progressive_fill(groups, layer, w, h, padding_px):
    # Work in TEXTURE PIXELS, not normalized UV, for non-square textures.
    # Native Pack has already produced a valid global-scale layout.
    if len(groups)>500 or sum(len(g) for g in groups)>3500:
        return 0, 'Large selection: native exact-shape packing retained'
    gettris=lambda face_list:[t for f in face_list for t in _sp_triangles(f,layer,w,h)]
    entries=[]
    for group in groups:
        tris=gettris(group)
        if not tris:continue
        box=_sp_box(tris)
        area=sum(abs((b.x-a.x)*(c.y-a.y)-(b.y-a.y)*(c.x-a.x))*0.5 for a,b,c in tris)
        entries.append({'faces':group,'tris':tris,'box':box,'area':area})
    if len(entries)<2:return 0, 'No smaller independent group to scale'
    # Smaller islands first at each tier, but the tiers themselves descend in size.
    entries.sort(key=lambda e:e['area'],reverse=True)
    original=[{l:l[layer].uv.copy() for f in e['faces'] for l in f.loops} for e in entries]
    accepted=0
    trials=0
    max_trials=900
    total_budget=[270000]
    # More expansive islands are left untouched; smaller groups are tested progressively.
    for tier in (0.50,0.72,0.90,1.0):
        start=max(1,int(len(entries)*tier*0.6))
        stop=max(start+1,min(len(entries),int(len(entries)*tier)))
        for ix in range(start,stop):
            if trials>=max_trials:break
            e=entries[ix];box=e['box'];oldtris=e['tris']
            bw,bh=box[2]-box[0],box[3]-box[1]
            if bw<=1e-8 or bh<=1e-8:continue
            # This is a *uniform* scale; if the longest dimension is at tile limit, skip it.
            maximum=min((w-2*padding_px)/bw,(h-2*padding_px)/bh)
            scale=min(1.12,maximum)
            if scale<=1.015:continue
            cx,cy=(box[0]+box[2])/2,(box[1]+box[3])/2
            scaled=_sp_transform_tris(oldtris,scale,0,0,cx,cy)
            sb=_sp_box(scaled)
            others=[o for j,o in enumerate(entries) if j!=ix]
            # Candidate positions: current location and boundaries of occupied groups.
            # Include gap corners so concave shapes can interlock when precise collision test permits.
            xs=[sb[0],padding_px]
            ys=[sb[1],padding_px]
            for o in others:
                b=o['box']
                xs.extend((b[2]+padding_px,b[0]-(sb[2]-sb[0])-padding_px))
                ys.extend((b[3]+padding_px,b[1]-(sb[3]-sb[1])-padding_px))
            xs=sorted(set(round(x,3) for x in xs if x>=padding_px-1e-5 and x+sb[2]-sb[0]<=w-padding_px+1e-5))
            ys=sorted(set(round(y,3) for y in ys if y>=padding_px-1e-5 and y+sb[3]-sb[1]<=h-padding_px+1e-5))
            # Prefer minimal relocation to prevent unnecessary UV layout jumps.
            candidates=sorted(((abs(x-sb[0])+abs(y-sb[1]),x,y) for x in xs for y in ys),key=lambda v:v[0])
            for _,x,y in candidates[:220]:
                if trials>=max_trials:break
                trials+=1
                dx,dy=x-sb[0],y-sb[1]
                proposal=_sp_transform_tris(scaled,1,dx,dy,cx,cy)
                try:
                    if any(_sp_tri_groups_collide(proposal,o['tris'],padding_px,total_budget) for o in others):continue
                except RuntimeError:
                    # Cannot establish collision safety within budget. Keep prior accepted layout.
                    trials=max_trials;break
                for face in e['faces']:
                    for lp in face.loops:
                        p=lp[layer].uv
                        px,py=p.x*w,p.y*h
                        p.x=(cx+(px-cx)*scale+dx)/w
                        p.y=(cy+(py-cy)*scale+dy)/h
                e['tris']=proposal;e['box']=_sp_box(proposal);e['area']*=scale*scale
                accepted+=1
                break
        if trials>=max_trials:break
    return accepted, f'{trials} trial positions'


class SMARTUV_OT_pack_selected(bpy.types.Operator):
    bl_idname = 'smart_uv.pack_selected'
    bl_label = 'Smart Pack UV'
    bl_description = ('Pack selected entire UV islands in the current 0-1 texture tile. '
                      'Tight/fast, rotate, scale, and preserve overlap groups.')
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return (context.area is not None and context.area.type == 'IMAGE_EDITOR'
                and context.edit_object is not None and context.edit_object.type == 'MESH')

    def execute(self, context):
        obj = None
        before = None
        uv_selection = None
        seams = None
        layer = None
        original_sync = None
        try:
            obj, bm, layer, st, w, h = _tool_context(context)
            groups = _selected_pack_groups(context, bm, layer)
            overlap_groups = (_sp_overlap_components(groups, layer, w, h)
                              if st.pack_keep_overlap and st.pack_scale else groups)
            selected_faces = {f for group in groups for f in group}
            if len(selected_faces) > 250000:
                raise ValueError('Packing over 250,000 UV faces is not enabled in this beta; split into batches.')
            # Save all UVs and selections because native Blender operators may update selection.
            before = _all_uv_snapshot(bm, layer)
            uv_selection = {loop: _uv_selection(loop, layer)
                            for face in bm.faces for loop in face.loops}
            seams = {edge: edge.seam for edge in bm.edges}
            # Native UV Pack works with UV-loop selections. When Sync is ON,
            # temporarily switch to UV-only selection and restore it afterwards.
            original_sync = bool(context.scene.tool_settings.use_uv_select_sync)
            if original_sync:
                context.scene.tool_settings.use_uv_select_sync = False
            # Temporarily expand any chosen vertex/edge to its ENTIRE island.
            # The user-selection state is restored immediately after packing.
            for face in bm.faces:
                select = face in selected_faces
                for loop in face.loops:
                    _set_uv_selection(loop, layer, select, select)
            bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
            result = bpy.ops.uv.pack_islands(
                rotate=st.pack_rotate,
                rotate_method=st.pack_rotation,
                scale=st.pack_scale,
                merge_overlap=st.pack_keep_overlap,
                # Native ADD margin is in UV units, not pixels. Use the smaller
                # canvas dimension for a conservative padding estimate.
                margin_method='ADD',
                margin=st.pack_margin_px / min(w, h),
                shape_method='CONCAVE' if st.pack_quality == 'TIGHT' else 'AABB',
                udim_source='CLOSEST_UDIM',
            )
            if 'FINISHED' not in result:
                raise ValueError('Blender packing did not finish; original UVs restored.')
            # Some Blender versions choose another UDIM tile based on 2D cursor.
            # Translate whole result only if every selected UV is in the SAME tile;
            # never move different islands relative to one another.
            packed_loops = [l for g in groups for f in g for l in f.loops]
            if not packed_loops:
                raise ValueError('Nothing was selected for packing.')
            x_min = min(l[layer].uv.x for l in packed_loops)
            y_min = min(l[layer].uv.y for l in packed_loops)
            x_max = max(l[layer].uv.x for l in packed_loops)
            y_max = max(l[layer].uv.y for l in packed_loops)
            if not all(isfinite(v) for v in (x_min, y_min, x_max, y_max)):
                raise ValueError('Invalid packed UV coordinates; original UVs restored.')
            if st.pack_scale and (x_max-x_min > 1.00001 or y_max-y_min > 1.00001):
                raise ValueError('Packed selection exceeds one tile. Original UVs restored.')
            # Bring packed islands to the origin tile when blender targets another UDIM.
            # This translation does not distort texture resolution or spacing.
            shift_u = int(x_min // 1)
            shift_v = int(y_min // 1)
            if shift_u or shift_v:
                for l in packed_loops:
                    l[layer].uv.x -= shift_u
                    l[layer].uv.y -= shift_v
            pack_note = ''
            if st.pack_scale and st.pack_quality == 'TIGHT':
                # Native pack remains the fallback. The progressive stage only
                # accepts geometrically verified non-colliding improvements.
                progressive_snapshot = {l:l[layer].uv.copy() for group in overlap_groups for f in group for l in f.loops}
                try:
                    count_extra, detail = _sp_progressive_fill(
                        overlap_groups, layer, w, h, st.pack_margin_px)
                    pack_note = f' Progressive enlarged {count_extra} groups ({detail}).'
                except Exception as progress_exc:
                    # Restore native pack layout if progressive processing raises.
                    _uv_restore(progressive_snapshot, layer)
                    pack_note = f' Progressive skipped: {progress_exc}.'
            # Check packing for nonfinite UVs (other objects and faces untouched).
            if any(not (isfinite(l[layer].uv.x) and isfinite(l[layer].uv.y))
                   for l in packed_loops):
                raise ValueError('Nonfinite UV coordinate after pack; original UVs restored.')
            count = len(groups)
            self.report({'INFO'}, f'Packed {count} UV island(s) ({st.pack_quality.lower()}). '
                       + ('Scale may change px/m; measure with Get Pixel.' if st.pack_scale
                          else 'Island size retained.') + pack_note)
            return {'FINISHED'}
        except Exception as exc:
            if before is not None and layer is not None:
                _uv_restore(before, layer)
            self.report({'WARNING'}, 'Pack cancelled: ' + str(exc))
            return {'CANCELLED'}
        finally:
            if obj is not None and layer is not None:
                if uv_selection is not None:
                    for loop, (v, e) in uv_selection.items():
                        _set_uv_selection(loop, layer, v, e)
                if seams is not None:
                    for edge, flag in seams.items():
                        edge.seam = flag
                # Restore Sync AFTER restoring UV loop selection flags.
                if original_sync is not None:
                    context.scene.tool_settings.use_uv_select_sync = original_sync
                bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)



# Experimental Free Space UV Full: the stable Smart Pack operator is unchanged.
# Uses a coarse spatial occupancy grid for the broad phase, plus conservative
# group AABBs for collision safety. Never makes new inter-group overlaps.
# This intentionally trades some concave-gap coverage for safe speed.

def _sp_full_group_key(group):
    """Stable-in-session group identity: face indices, never UV coordinates.

    This key is only reused while the exact previous UV snapshot matches,
    so changed topology, selection, or layout automatically invalidates it.
    """
    return ','.join(map(str, sorted(face.index for face in group)))


def _sp_full_cluster_large(entries, layer, w, h, margin, frozen_keys):
    """Bounded large-first spatial compaction BEFORE progressive scaling.

    Translate only eligible large groups. Locked groups are immutable obstacles.
    Candidate layout must preserve AABB clearance and cannot reduce the largest
    free axis-aligned rectangle on a 32x32 conservative occupancy grid.
    This is a heuristic, not a global polygon packing solver.
    """
    from math import floor
    if len(entries) < 3:
        return 0, 0
    usable = max(1.0, (w-2*margin)*(h-2*margin))
    areas = [(max(0.,e['box'][2]-e['box'][0]) *
              max(0.,e['box'][3]-e['box'][1])) for e in entries]
    order = sorted(range(len(entries)), key=lambda i:areas[i], reverse=True)
    # Large means among the largest few items AND at least 1% of the tile.
    large = [i for i in order[:12] if areas[i] >= usable*.01]
    if len(large) < 2:
        return 0, 0
    occupied = [e['box'] for e in entries]
    fixed = set(i for i,e in enumerate(entries)
                if e['key'] in frozen_keys or e['frozen'])
    # Width/height-bound islands are stable anchors even on the first run.
    for i,e in enumerate(entries):
        a=e['box']; bw=a[2]-a[0];bh=a[3]-a[1]
        if bw>0 and bh>0 and min((w-2*margin)/bw,(h-2*margin)/bh)<=1.025:
            fixed.add(i)

    def safe_box(box, i):
        l,b,r,t=box
        if l<margin-1e-5 or b<margin-1e-5 or r>w-margin+1e-5 or t>h-margin+1e-5:
            return False
        for j,(ol,ob,orr,ot) in enumerate(occupied):
            if i!=j and l<orr+margin-1e-6 and r>ol-margin+1e-6 and b<ot+margin-1e-6 and t>ob-margin+1e-6:
                return False
        return True

    def largest_free_rectangle():
        # Cheap estimate of usable connected rectangular space after placement.
        n=32; hist=[0]*n; best=0
        occ=[bytearray(n) for _ in range(n)]
        for a in occupied:
            l,b,r,t=a
            x0=max(0,min(n-1,int(floor(max(0,l-margin)/w*n))))
            x1=max(0,min(n-1,int(floor(min(w,r+margin)/w*n))))
            y0=max(0,min(n-1,int(floor(max(0,b-margin)/h*n))))
            y1=max(0,min(n-1,int(floor(min(h,t+margin)/h*n))))
            for yy in range(y0,y1+1):occ[yy][x0:x1+1]=b'\x01'*(x1-x0+1)
        for row in occ:
            for j in range(n):hist[j]=0 if row[j] else hist[j]+1
            stack=[]
            for j in range(n+1):
                hh=hist[j] if j<n else 0
                start=j
                while stack and stack[-1][1]>hh:
                    k,hgt=stack.pop();start=k;best=max(best,hgt*(j-k))
                if not stack or stack[-1][1]<hh:stack.append((start,hh))
        return best

    def compact_area():
        b=[occupied[i] for i in large]
        return (max(x[2] for x in b)-min(x[0] for x in b)) * (max(x[3] for x in b)-min(x[1] for x in b))

    baseline_free=largest_free_rectangle()
    baseline_compact=compact_area()
    moved=0; trials=0
    # Place up to ten movable large groups next to existing large-group edges.
    for i in large:
        if i in fixed:continue
        old=occupied[i];bw=old[2]-old[0];bh=old[3]-old[1]
        candidates=[]
        for j in large:
            if j==i:continue
            l,b,r,t=occupied[j]
            for x in (r+margin,l-bw-margin,l,r-bw):
                for y in (b,t-bh):candidates.append((x,y))
            for y in (t+margin,b-bh-margin,b,t-bh):
                for x in (l,r-bw):candidates.append((x,y))
        # Corner-aligned placements have a chance to compact an irregular atlas.
        for x in (margin,w-margin-bw):
            for y in (margin,h-margin-bh):candidates.append((x,y))
        best=None
        for x,y in dict.fromkeys((round(x,5),round(y,5)) for x,y in candidates):
            trials+=1
            if trials>600:break
            target=(x,y,x+bw,y+bh)
            if abs(x-old[0])+abs(y-old[1])<1e-5 or not safe_box(target,i):continue
            occupied[i]=target
            new_compact=compact_area()
            # Avoid expensive free-space scoring for candidates without
            # a meaningful clustering benefit.
            if new_compact < baseline_compact-1e-3:
                new_free=largest_free_rectangle()
                if new_free >= baseline_free:
                    score=(baseline_compact-new_compact, new_free-baseline_free,
                           -abs(x-old[0])-abs(y-old[1]))
                    if best is None or score>best[0]:best=(score,target,new_free,new_compact)
            occupied[i]=old
        if best is not None:
            _,target,baseline_free,baseline_compact=best
            dx=(target[0]-old[0])/w;dy=(target[1]-old[1])/h
            for lp in entries[i]['loops']:
                uv=lp[layer].uv;uv.x+=dx;uv.y+=dy
            entries[i]['box']=target
            entries[i]['polys']=[[(x+dx*w,y+dy*h) for x,y in poly]
                                 for poly in entries[i]['polys']]
            occupied[i]=target
            moved+=1
        if trials>600:break
    return moved, trials


def _sp_full_group_density(entry, layer, w, h, world_matrix=None):
    """Estimated pixel density from face UV area / mesh area in world units.

    UV area is additive by face (including intentional overlapping UVs), NOT
    occupancy. This is solely a per-group scale-priority metric. A singular
    object matrix falls back to mesh-local geometry. It is not a proof of
    achievable packing density or a substitute for the Get Pixel operator.
    """
    uv_area = 0.0
    mesh_area = 0.0
    m3 = world_matrix.to_3x3() if world_matrix is not None else None
    normal_matrix = None
    determinant = 1.0
    if m3 is not None:
        try:
            determinant = abs(m3.determinant())
            normal_matrix = m3.inverted().transposed() if determinant > 1e-15 else None
        except (ValueError, ZeroDivisionError):
            normal_matrix = None
    for face in entry['faces']:
        points = [lp[layer].uv for lp in face.loops]
        twice = sum(a.x*b.y-b.x*a.y for a,b in zip(points,points[1:]+points[:1]))
        uv_area += abs(twice)*0.5*w*h
        face_area = face.calc_area()
        if normal_matrix is not None:
            face_area *= determinant * (normal_matrix @ face.normal).length
        mesh_area += face_area
    return sqrt(uv_area/mesh_area) if mesh_area > 1e-12 else 0.0


def _sp_full_free_space_fill(groups, layer, w, h, padding_px, frozen_keys=None, cluster_large=False, world_matrix=None):
    """Refine a valid native pack, using free-space rectangles per candidate.

    Pack Groups (not individual overlapping islands) are transformed together.
    This is a bounded AABB-safe heuristic, not exact concave polygon nesting.
    The ordinary Smart Pack operator is completely independent of this path.
    """
    from math import floor
    margin = max(0.0, float(padding_px))
    if w <= 2 * margin or h <= 2 * margin:
        return 0, 'No usable canvas after padding'
    frozen_keys = frozen_keys if frozen_keys is not None else set()
    entries = []
    for group in groups:
        loops = [lp for f in group for lp in f.loops]
        if not loops:
            continue
        xs = [float(lp[layer].uv.x) * w for lp in loops]
        ys = [float(lp[layer].uv.y) * h for lp in loops]
        box = (min(xs), min(ys), max(xs), max(ys))
        if (box[2] - box[0]) < 1e-7 or (box[3] - box[1]) < 1e-7:
            continue
        entries.append({'loops': loops, 'box': box, 'faces': list(group),
                        'key': _sp_full_group_key(group), 'frozen': False,
                        'polys': [[(float(lp[layer].uv.x)*w, float(lp[layer].uv.y)*h)
                                   for lp in face.loops] for face in group]})
    # Large-first prepass runs only after fresh native packing, BEFORE
    # saturation/freezing. Repeat-click refinement never rearranges large UVs.
    clustered = 0
    cluster_trials = 0
    if cluster_large:
        clustered, cluster_trials = _sp_full_cluster_large(
            entries, layer, w, h, margin, frozen_keys)

    # Saturation is a per-group property, not a global stop condition.
    # A group whose bounding dimension is already within 2.5% of the tile
    # usable span cannot accept the normal primary growth step. Lock its
    # complete transform, not just its scale. The full-overlap component is
    # the unit of locking; its constituent islands must never separate.
    for entry in entries:
        l, b, r, t = entry['box']
        width, height = r - l, t - b
        limit = min((w - 2*margin)/width, (h - 2*margin)/height)
        entry['frozen'] = entry['key'] in frozen_keys or limit <= 1.005
    # The first geometrically saturated group becomes a scale REFERENCE.
    # Its density informs which large/medium groups deserve more attention.
    # It never imposes a shared density ceiling: different 3D shapes have
    # different attainable limits. A temporarily blocked group stays active.
    for entry in entries:
        entry['density'] = _sp_full_group_density(entry, layer, w, h, world_matrix)
    initial_references = [e for e in entries if e['frozen'] and e['density'] > 0]
    reference = max(initial_references,
                    key=lambda e: ((e['box'][2]-e['box'][0]) *
                                   (e['box'][3]-e['box'][1]), -e['density']),
                    default=None)
    reference_density = reference['density'] if reference is not None else 0.0
    initially_frozen = sum(e['frozen'] for e in entries)
    if len(entries) < 2:
        frozen_keys.update(e['key'] for e in entries if e['frozen'])
        return 0, f'FROZEN={initially_frozen}, ACTIVE={len(entries)-initially_frozen}; fewer than two pack groups'

    def intersects(a, b):
        # Require at least margin distance between independent pack-group AABBs.
        return (a[0] < b[2] + margin - 1e-6 and
                a[2] > b[0] - margin + 1e-6 and
                a[1] < b[3] + margin - 1e-6 and
                a[3] > b[1] - margin + 1e-6)

    def valid(box, skip):
        if box[0] < margin - 1e-5 or box[1] < margin - 1e-5:
            return False
        if box[2] > w - margin + 1e-5 or box[3] > h - margin + 1e-5:
            return False
        return not any(intersects(box, other['box'])
                       for j, other in enumerate(entries) if j != skip)

    # Distribute search work over ALL candidates. In 0.10.5 the first large
    # groups could exhaust 30,000 trials before small groups got a turn.
    GRID = 48
    def free_rectangles(exclude):
        # Broad phase: conservative rasterized occupancy. A blocked grid cell
        # includes the inter-group padding. Narrow gaps may be missed safely.
        occ = [bytearray(GRID) for _ in range(GRID)]
        for j, other in enumerate(entries):
            if j == exclude:
                continue
            l,b,r,t = other['box']
            l = max(margin, l - margin)
            b = max(margin, b - margin)
            r = min(w - margin, r + margin)
            t = min(h - margin, t + margin)
            i0 = max(0, min(GRID-1, int(floor(l / w * GRID))))
            i1 = max(0, min(GRID-1, int(floor(r / w * GRID))))
            j0 = max(0, min(GRID-1, int(floor(b / h * GRID))))
            j1 = max(0, min(GRID-1, int(floor(t / h * GRID))))
            for yy in range(j0, j1 + 1):
                occ[yy][i0:i1+1] = b'\x01' * (i1-i0+1)
        heights = [0] * GRID
        rects = {}
        for yy in range(GRID):
            for xx in range(GRID):
                heights[xx] = 0 if occ[yy][xx] else heights[xx] + 1
            stack = []
            for xx in range(GRID + 1):
                cur = heights[xx] if xx < GRID else 0
                left = xx
                while stack and stack[-1][1] > cur:
                    ix, ht = stack.pop()
                    left = ix
                    if ht:
                        x0 = max(margin, ix * w / GRID)
                        x1 = min(w - margin, xx * w / GRID)
                        y0 = max(margin, (yy + 1 - ht) * h / GRID)
                        y1 = min(h - margin, (yy + 1) * h / GRID)
                        if x1 > x0 and y1 > y0:
                            rects[(x0,y0,x1,y1)] = (x1-x0)*(y1-y0)
                if not stack or stack[-1][1] < cur:
                    stack.append((left,cur))
        return [rect for rect,area in sorted(rects.items(),key=lambda kv:kv[1],reverse=True)[:32]]

    # Narrow phase ONLY for small hole-fill candidates. The primary passes retain
    # the previous conservative fast AABB validator, unchanged.
    def segment_distance_sq(a,b,c,d):
        def orient(p,q,r):
            return (q[0]-p[0])*(r[1]-p[1])-(q[1]-p[1])*(r[0]-p[0])
        def on_seg(p,q,r):
            return min(p[0],q[0])-1e-9<=r[0]<=max(p[0],q[0])+1e-9 and min(p[1],q[1])-1e-9<=r[1]<=max(p[1],q[1])+1e-9
        o1,o2,o3,o4=orient(a,b,c),orient(a,b,d),orient(c,d,a),orient(c,d,b)
        if ((o1*o2 < 0 and o3*o4 < 0) or
            (abs(o1)<1e-9 and on_seg(a,b,c)) or
            (abs(o2)<1e-9 and on_seg(a,b,d)) or
            (abs(o3)<1e-9 and on_seg(c,d,a)) or
            (abs(o4)<1e-9 and on_seg(c,d,b))):
            return 0.0
        def point_seg(p,q,r):
            dx=r[0]-q[0];dy=r[1]-q[1]
            t=max(0.0,min(1.0,((p[0]-q[0])*dx+(p[1]-q[1])*dy)/(dx*dx+dy*dy))) if dx*dx+dy*dy>1e-16 else 0.0
            return (p[0]-q[0]-t*dx)**2+(p[1]-q[1]-t*dy)**2
        return min(point_seg(a,c,d),point_seg(b,c,d),point_seg(c,a,b),point_seg(d,a,b))

    def point_inside(p, poly):
        inside=False
        x,y=p
        for a,b in zip(poly,poly[1:]+poly[:1]):
            if (a[1]>y)!=(b[1]>y):
                xcut=a[0]+(y-a[1])*(b[0]-a[0])/(b[1]-a[1])
                if x<xcut:inside=not inside
        return inside

    def polygon_collision(pa,pb):
        # Positive-area overlap OR boundary distance below padding.
        # Avoid degenerate zero-area faces for this narrow-phase test.
        if len(pa)<3 or len(pb)<3:return False
        if point_inside(pa[0],pb) or point_inside(pb[0],pa):return True
        for a,b in zip(pa,pa[1:]+pa[:1]):
            for c,d in zip(pb,pb[1:]+pb[:1]):
                if segment_distance_sq(a,b,c,d) < max(1e-8,margin*margin-1e-7):return True
        return False

    def micro_valid(box, transformed, idx):
        if box[0]<margin-1e-6 or box[1]<margin-1e-6 or box[2]>w-margin+1e-6 or box[3]>h-margin+1e-6:return False
        # Only costly when AABBs potentially touch; different pack groups
        # can have intersecting boxes if their actual concave polygons do not.
        for j,other in enumerate(entries):
            if j==idx or not intersects(box,other['box']):continue
            # Protect performance for dense/large groups: remain conservative.
            if sum(len(p) for p in transformed)*sum(len(p) for p in other['polys'])>32000:
                return False
            for poly in transformed:
                for prev in other['polys']:
                    if polygon_collision(poly,prev):return False
        return True

    def micro_polys(entry, target, factor):
        box=entry['box'];cx=(box[0]+box[2])*0.5;cy=(box[1]+box[3])*0.5
        nx=(target[0]+target[2])*0.5;ny=(target[1]+target[3])*0.5
        return [[(nx+(x-cx)*factor,ny+(y-cy)*factor) for x,y in poly] for poly in entry['polys']]

    def place(entry, target, factor):
        old=entry['box'];cx=(old[0]+old[2])*0.5;cy=(old[1]+old[3])*0.5
        nx=(target[0]+target[2])*0.5;ny=(target[1]+target[3])*0.5
        new_polys=micro_polys(entry,target,factor)
        for lp in entry['loops']:
            uv=lp[layer].uv
            uv.x=(nx+(float(uv.x)*w-cx)*factor)/w
            uv.y=(ny+(float(uv.y)*h-cy)*factor)/h
        entry['polys']=new_polys
        entry['box']=target

    accepted = 0
    operations = 0
    passes = 0
    gain = 0.0
    blocked_count = 0
    # Footprint determines size tier; measured px/world-unit within a tier
    # determines who is underserved relative to the first frozen reference.
    # This is a SEARCH PRIORITY, not a freeze rule or forced texel target.
    accepted = 0
    operations = 0
    passes = 0
    gain = 0.0
    blocked_count = 0
    ranked = sorted(range(len(entries)),
                    key=lambda i:(entries[i]['box'][2]-entries[i]['box'][0]) *
                                 (entries[i]['box'][3]-entries[i]['box'][1]),reverse=True)
    n = len(ranked)
    first = max(1,(n+3)//4)
    second = max(first,(n*65+99)//100)
    # A bounded reference pass goes first: large and medium candidates get a
    # second chance to reach the landmark before any small island can grow.
    # Native packing and all other addon modules remain untouched.
    reference_targets = ranked[:second] if reference_density > 0 else []
    tiers = ([('REFERENCE',reference_targets,2)] if reference_targets else []) + [
             ('LARGE',ranked[:first],3),
             ('MEDIUM',ranked[first:second],3),
             ('SMALL',ranked[second:],2)]
    phase_grows = {'REFERENCE':0,'LARGE':0,'MEDIUM':0,'SMALL':0}
    def priority(i):
        e=entries[i]
        area=(e['box'][2]-e['box'][0])*(e['box'][3]-e['box'][1])
        density=e['density']
        if reference_density > 0 and density > 1e-9:
            deficit=max(0.0,reference_density/density-1.0)
        else:
            deficit=0.0
        return (deficit,area)
    for tier_name, tier_indices, max_passes in tiers:
        if not tier_indices:
            continue
        for pass_no in range(max_passes):
            passes += 1
            progress = False
            # Prioritize high-area candidates within the current tier; even
            # blocked groups stay eligible on later passes, never auto-freeze.
            ordered = sorted(tier_indices, key=priority, reverse=True)
            for i in ordered:
                if entries[i]['frozen']:
                    continue
                old = entries[i]['box']
                bw,bh = old[2]-old[0],old[3]-old[1]
                if tier_name == 'REFERENCE':
                    # Already at/above the reference? It gets handled in its
                    # normal size-tier pass, not this targeted wave.
                    if (entries[i]['density'] <= 1e-9 or
                        entries[i]['density'] >= reference_density*0.995):
                        continue
                if bw <= 0 or bh <= 0:
                    continue
                cap = min((w - 2*margin)/bw, (h - 2*margin)/bh)
                if cap <= 1.005:
                    # The island's OWN dimension spans the usable canvas: a
                    # provable tile-only ceiling. Obstruction by other islands
                    # is NOT a frozen condition.
                    entries[i]['frozen'] = True
                    continue
                best = None
                # Additional factor based on the frozen reference, on top of
                # the existing conservative increments. No shrink allowed.
                density=entries[i]['density']
                ref_factor=(min(1.30,reference_density/density)
                            if reference_density>0 and density>1e-9 else 1.0)
                factors_base=(1.18,1.10,1.035)
                if ref_factor>1.012:
                    factors_base=(ref_factor,)+factors_base
                for rect in free_rectangles(i):
                    rx0,ry0,rx1,ry1 = rect
                    rw,rh = rx1-rx0,ry1-ry0
                    possible = min(cap,rw/bw,rh/bh,1.8)
                    if possible < 1.012:
                        continue
                    # Moderate common growth increments discourage tiny groups
                    # from becoming oversized before larger groups are treated.
                    for factor in (min(possible,f) for f in factors_base):
                        if factor < 1.012:continue
                        nw,nh = bw*factor,bh*factor
                        for xx in (rx0,(rx0+rx1-nw)*.5,rx1-nw):
                            for yy in (ry0,(ry0+ry1-nh)*.5,ry1-nh):
                                operations += 1
                                target=(xx,yy,xx+nw,yy+nh)
                                if not valid(target,i):continue
                                improved=bw*bh*(factor*factor-1)
                                displacement=abs(xx-old[0])+abs(yy-old[1])
                                score=improved-displacement*.0001
                                if best is None or score>best[0]:
                                    best=(score,factor,target,improved)
                for factor in (min(cap,f) for f in factors_base):
                    if factor < 1.012:continue
                    for x_anchor in (old[0],old[2]-bw*factor):
                        for y_anchor in (old[1],old[3]-bh*factor):
                            operations += 1
                            target=(x_anchor,y_anchor,x_anchor+bw*factor,y_anchor+bh*factor)
                            if valid(target,i):
                                improved=bw*bh*(factor*factor-1)
                                if best is None or improved>best[0]:
                                    best=(improved,factor,target,improved)
                if best is None:
                    # BLOCKED: cannot enlarge in this layout, can be retried
                    # after other groups change. This is not permanent lock.
                    blocked_count += 1
                    continue
                _,factor,target,improved=best
                place(entries[i],target,factor)
                entries[i]['density'] *= factor
                gain+=improved
                accepted+=1
                phase_grows[tier_name]+=1
                progress=True
            if not progress:
                break


    # Micro-fill: once the standard AABB-safe improvement is saturated,
    # move and grow small groups in 1-2 pixel steps. Search anchors derived
    # from other group edges and polygon vertices, including concave cavities.
    micro_added=0
    checks=0
    MAX_MICRO_CHECKS=2400
    # Do not spend unbounded time retesting dense concave boundaries. The
    # heavy standard pack remains valid even when micro-fill stops early.
    from time import perf_counter
    micro_deadline = perf_counter() + 2.5
    for micro_pass in range(2):
        made=False
        order=sorted(range(len(entries)),key=lambda i:(entries[i]['box'][2]-entries[i]['box'][0])*(entries[i]['box'][3]-entries[i]['box'][1]))
        for i in order:
            if entries[i]['frozen']:
                continue
            if checks>=MAX_MICRO_CHECKS or perf_counter()>=micro_deadline:break
            e=entries[i];old=e['box'];bw=old[2]-old[0];bh=old[3]-old[1]
            if bw<1e-6 or bh<1e-6 or max(bw,bh)>min(w,h)*.4:continue
            if sum(len(p) for p in e['polys'])>200:continue
            cap=min((w-2*margin)/bw,(h-2*margin)/bh)
            if cap<=1.005:
                e['frozen'] = True
                continue
            # Maintain a true +1 or +2 pixel increase on the longer dimension.
            # No shrink at any step.
            factors=[min(cap,1+d/max(bw,bh),1.3) for d in (2.,1.)]
            for factor in factors:
                if factor<=1.00001:continue
                nw,nh=bw*factor,bh*factor
                # All current group endpoints, island vertices, and tile edges
                # are candidate anchors; no sampling the entire atlas blindly.
                xs=[margin,max(margin,w-margin-nw),old[0],old[2]-nw]
                ys=[margin,max(margin,h-margin-nh),old[1],old[3]-nh]
                # Micro-fill is a LOCAL pass. Other groups far away cannot
                # define small cavities around this island. Only consider
                # nearby edges/vertices to avoid quadratic candidate growth.
                nearby=[]
                reach=max(24.,max(bw,bh)*2.5)
                for j,other in enumerate(entries):
                    if j==i:continue
                    b=other['box']
                    distance=max(0.,b[0]-old[2],old[0]-b[2],b[1]-old[3],old[1]-b[3])
                    if distance<=reach:nearby.append((distance,j,other))
                for _,j,other in sorted(nearby,key=lambda v:v[0])[:20]:
                    b=other['box'];xs.extend((b[0]-nw-margin,b[2]+margin))
                    ys.extend((b[1]-nh-margin,b[3]+margin))
                    if len(other['polys'])<=128:
                        for poly in other['polys']:
                            for x,y in poly:
                                xs.append(x-nw-margin);xs.append(x+margin)
                                ys.append(y-nh-margin);ys.append(y+margin)
                # keep search deterministic and bounded for large selections
                xs=sorted(set(round(min(max(x,margin),w-margin-nw),3) for x in xs if w-margin-nw>=margin))
                ys=sorted(set(round(min(max(y,margin),h-margin-nh),3) for y in ys if h-margin-nh>=margin))
                # Prefer vicinity; test coarse cross product of anchors.
                xs=sorted(xs,key=lambda x:abs(x-old[0]))[:24]
                ys=sorted(ys,key=lambda y:abs(y-old[1]))[:24]
                best=None
                group_checks=0
                for x in xs:
                    for y in ys:
                        if perf_counter()>=micro_deadline or group_checks>=72:break
                        checks+=1;group_checks+=1
                        if checks>MAX_MICRO_CHECKS:break
                        target=(x,y,x+nw,y+nh)
                        # Pre-screen using exact polygons ONLY for micro candidates.
                        transformed=micro_polys(e,target,factor)
                        if micro_valid(target,transformed,i):
                            shift=abs(x-old[0])+abs(y-old[1])
                            if best is None or shift<best[0]:best=(shift,target)
                    if checks>MAX_MICRO_CHECKS or perf_counter()>=micro_deadline or group_checks>=72:break
                if best is not None:
                    place(e,best[1],factor)
                    e['density'] *= factor
                    micro_added+=1;gain+=bw*bh*(factor*factor-1)
                    made=True
                    break
        if not made or checks>=MAX_MICRO_CHECKS or perf_counter()>=micro_deadline:break

    # Mutate only the local set passed by the operator; the operator writes
    # stable integer face-ID groups to the mesh only after a successful run.
    frozen_keys.update(e['key'] for e in entries if e['frozen'])
    frozen_count = sum(e['frozen'] for e in entries)
    reference_label = (f'ref ~{reference_density:.2f} px/world-unit'
                       if reference_density>0 else 'ref unavailable')
    return accepted+micro_added, (f'{reference_label}; FROZEN={frozen_count}, FLEXIBLE={len(entries)-frozen_count}, blocked trials={blocked_count}; '
                      f'{clustered} large moves/{cluster_trials} trials; '
                      f'ref/large/medium/small grows={phase_grows["REFERENCE"]}/{phase_grows["LARGE"]}/{phase_grows["MEDIUM"]}/{phase_grows["SMALL"]}; '
                      f'{passes} tier passes, {operations} placements; {micro_added} micro grows, {checks} hole checks; '
                      f'{100*gain/(w*h):.1f}% extra AABB area; '
                      'bounded micro-fill, conservative free-space rectangles')


def _sp_full_coverage(groups, layer, resolution=256):
    """Approximate texture coverage via union of UV polygons in 0..1.

    Scanline fill: a pixel center counts as occupied if covered by at least one
    polygon. No double counting when intentional overlap is preserved.
    This is a diagnostic estimate, not an overlap/padding validator.
    """
    res=max(64,min(512,int(resolution)))
    pixels=bytearray(res*res)
    for group in groups:
        for face in group:
            poly=[(float(lp[layer].uv.x)*res,float(lp[layer].uv.y)*res) for lp in face.loops]
            if len(poly)<3:continue
            ymin=max(0,int(min(y for x,y in poly)-1))
            ymax=min(res-1,int(max(y for x,y in poly)+1))
            for row in range(ymin,ymax+1):
                yy=row+.5; cross=[]
                for (x0,y0),(x1,y1) in zip(poly,poly[1:]+poly[:1]):
                    if (y0<=yy<y1) or (y1<=yy<y0):
                        cross.append(x0+(yy-y0)*(x1-x0)/(y1-y0))
                cross.sort()
                for a,b in zip(cross[::2],cross[1::2]):
                    lo=max(0,int(a-.5)+1);hi=min(res-1,int(b-.5))
                    if lo<=hi:pixels[row*res+lo:row*res+hi+1]=b'\x01'*(hi-lo+1)
    return 100.0*sum(pixels)/(res*res)


def _sp_full_signature(groups, layer, st):
    """Snapshot digest of selected faces + UVs + options, used only to detect
    an unchanged result of the previous FULL pack invocation. No raw BMesh
    references survive between operators.
    """
    from hashlib import sha256
    h = sha256()
    options = (bool(st.pack_rotate), str(st.pack_rotation), bool(st.pack_scale),
               bool(st.pack_keep_overlap), str(st.pack_quality),
               round(float(st.pack_margin_px), 4))
    h.update(repr(options).encode('ascii'))
    for face in sorted((f for group in groups for f in group), key=lambda f: f.index):
        h.update(('F%d:' % face.index).encode('ascii'))
        for loop in face.loops:
            uv = loop[layer].uv
            h.update(('%0.8f,%0.8f;' % (uv.x, uv.y)).encode('ascii'))
    return 'v112:' + h.hexdigest()


def _sp_full_in_tile(groups, layer, eps=1e-6):
    return all(-eps <= l[layer].uv.x <= 1+eps and
               -eps <= l[layer].uv.y <= 1+eps
               for group in groups for f in group for l in f.loops)


def _sp_full_can_refine_existing(groups, layer, w, h, margin):
    """Conservative first-click preserve path for an already packed atlas.

    Never assume an overlap is safe: grouped intentional overlaps are considered
    one item, but ambiguous crossing bounding boxes make us use native packing.
    This false-negative-only policy protects established island placements.
    """
    if not groups or len(groups) > 1200:
        return False
    bounds = []
    saturated = False
    margin = max(0.0, float(margin))
    for group in groups:
        coords = [(lp[layer].uv.x * w, lp[layer].uv.y * h)
                  for face in group for lp in face.loops]
        if not coords:
            return False
        l = min(p[0] for p in coords)
        b = min(p[1] for p in coords)
        r = max(p[0] for p in coords)
        t = max(p[1] for p in coords)
        if (l < -1e-5 or b < -1e-5 or r > w + 1e-5 or t > h + 1e-5):
            return False
        bw, bh = r-l, t-b
        if bw <= 1e-7 or bh <= 1e-7:
            return False
        if min((w-2*margin)/bw, (h-2*margin)/bh) <= 1.025:
            saturated = True
        bounds.append((l,b,r,t))
    if not saturated:
        return False
    for i, a in enumerate(bounds):
        for b in bounds[i+1:]:
            if (a[0] < b[2] + margin-1e-6 and a[2] > b[0]-margin+1e-6 and
                a[1] < b[3] + margin-1e-6 and a[3] > b[1]-margin+1e-6):
                return False
    return True


class SMARTUV_OT_pack_full(bpy.types.Operator):
    bl_idname='smart_uv.pack_full'
    bl_label='Smart Pack UV Full'
    bl_description=('Experimental: pack normally, then search free canvas space to '
                    'uniformly scale smaller UV groups while leaving full-length groups unchanged')
    bl_options={'REGISTER','UNDO'}

    @classmethod
    def poll(cls,context):
        return SMARTUV_OT_pack_selected.poll(context)

    def execute(self,context):
        # Capture the intentional overlap relationships BEFORE Blender packs.
        # The stable Smart Pack code remains a separate, unchanged operator.
        obj=None;layer=None;groups_before=None
        try:
            obj,bm,layer,st,w,h=_tool_context(context)
            selected=_selected_pack_groups(context,bm,layer)
            groups_before=(_sp_overlap_components(selected,layer,w,h)
                           if st.pack_keep_overlap else selected)
            coverage_before=_sp_full_coverage(selected,layer)
        except Exception as exc:
            self.report({'WARNING'},'Full pack preparation: '+str(exc))
            return {'CANCELLED'}

        # The stable native pack must run the FIRST time. On an immediate
        # repeated FULL press with identical UV geometry and settings, skip
        # native repacking. Otherwise it can shrink/move an already full-height
        # strip and undo prior refinement. A manual UV edit invalidates digest.
        old_signature = str(obj.data.get('_smart_uv_full_last_signature', ''))
        current_signature = _sp_full_signature(groups_before, layer, st)
        repeated_layout = (old_signature == current_signature and
                           _sp_full_in_tile(groups_before, layer))
        # An already valid, manually packed atlas with a saturated group should
        # not be repacked on its first Full click. The overlap-component boxes
        # must be conservatively nonintersecting, otherwise use Native Pack.
        preserved_first_layout = (not repeated_layout and
                                  _sp_full_can_refine_existing(
                                      groups_before,layer,w,h,st.pack_margin_px))
        skip_native = repeated_layout or preserved_first_layout
        # Freeze memory is valid ONLY on an unchanged subsequent Full press.
        # No live BMFace/BMLoop objects are serialized across operators.
        import json
        previously_frozen = set()
        if skip_native:
            try:
                raw = obj.data.get('_smart_uv_full_frozen_keys', '[]')
                previously_frozen = set(json.loads(str(raw)))
            except (TypeError, ValueError):
                previously_frozen = set()
        if not skip_native:
            outcome=bpy.ops.smart_uv.pack_selected()
            if 'FINISHED' not in outcome:return {'CANCELLED'}
        if not st.pack_scale or st.pack_quality!='TIGHT':
            self.report({'INFO'},'Full needs Tight + Scale to Fill; normal packing retained.')
            return {'FINISHED'}
        # Keep a snapshot of the native packed layout; rollback the refinement
        # on any error. The native operator already preserves selections/seams.
        snapshot=None
        try:
            obj,bm,layer,st,w,h=_tool_context(context)
            snapshot={l:l[layer].uv.copy() for group in groups_before
                      for f in group for l in f.loops}
            frozen = set(previously_frozen)
            # Validate that every pre-existing frozen group really did remain
            # byte-for-byte (within float tolerance) unchanged during packing.
            already_locked_loops = {
                lp: lp[layer].uv.copy()
                for group in groups_before if _sp_full_group_key(group) in previously_frozen
                for face in group for lp in face.loops
            }
            gained,details=_sp_full_free_space_fill(
                groups_before,layer,w,h,st.pack_margin_px,frozen,
                cluster_large=(not skip_native), world_matrix=obj.matrix_world.copy())
            if any((lp[layer].uv - old_uv).length > 1e-8
                   for lp, old_uv in already_locked_loops.items()):
                raise ValueError('Frozen group transform changed: refinement rejected')
            eps=1e-5
            for lp in snapshot:
                u,v=lp[layer].uv
                if not (isfinite(u) and isfinite(v) and -eps<=u<=1+eps and -eps<=v<=1+eps):
                    raise ValueError('Refined UV outside tile 0-1')
            coverage_after=_sp_full_coverage(groups_before,layer)
            bmesh.update_edit_mesh(obj.data,loop_triangles=False,destructive=False)
            # Store digest after all UV writes. This is only a repeat-click
            # optimization; no serialized BMesh handles are retained.
            obj.data['_smart_uv_full_last_signature'] = _sp_full_signature(groups_before, layer, st)
            obj.data['_smart_uv_full_frozen_keys'] = json.dumps(sorted(frozen))
            phase = ('refinement only (layout preserved)' if repeated_layout else
                     'initial layout preserved' if preserved_first_layout else
                     'native + refinement')
            self.report({'INFO'},f'Full UV [{phase}]: cover ~{coverage_after:.1f}%, empty ~{100-coverage_after:.1f}%, change {coverage_after-coverage_before:+.1f}pp; {gained} grows. {details}')
            return {'FINISHED'}
        except Exception as exc:
            if snapshot is not None:
                _uv_restore(snapshot,layer)
                bmesh.update_edit_mesh(obj.data,loop_triangles=False,destructive=False)
            self.report({'WARNING'},'Full refinement rolled back: '+str(exc))
            return {'FINISHED'}


# --- Select small UV islands by a reference island ---
# The pixel threshold uses max(width_px, height_px), not UV units or face count.
# Similarity uses orientation-invariant sorted extents, pixel area and UV face count.
# Mesh seams, UV coordinates, geometry, image data, and texel density are untouched.

def _small_island_descriptor(group, layer, w, h):
    uv_points = [l[layer].uv for face in group for l in face.loops]
    if not uv_points:
        return None
    x_min = min(p.x * w for p in uv_points)
    x_max = max(p.x * w for p in uv_points)
    y_min = min(p.y * h for p in uv_points)
    y_max = max(p.y * h for p in uv_points)
    extents = sorted((x_max - x_min, y_max - y_min))
    area = sum(_polygon_area_abs(f, layer, w, h) for f in group)
    if any(not isfinite(v) for v in (*extents, area)) or area <= EPS:
        return None
    return (extents[0], extents[1], area, len(group))


def _small_island_matches(ref, candidate, tolerance):
    if ref[3] != candidate[3]:
        return False
    for a, b in zip(ref[:3], candidate[:3]):
        if abs(a - b) > max(a, b, 1.0) * tolerance:
            return False
    return True


class _SMARTUV_OT_select_small_islands(bpy.types.Operator):
    bl_options = {'REGISTER', 'UNDO'}
    _want_similar = True

    @classmethod
    def poll(cls, context):
        return (context.area is not None and context.area.type == 'IMAGE_EDITOR'
                and context.edit_object is not None and context.edit_object.type == 'MESH')

    def execute(self, context):
        try:
            obj, bm, layer, st, w, h = _tool_context(context)
            sync = bool(context.scene.tool_settings.use_uv_select_sync)
            if len(bm.faces) > 250000:
                raise ValueError('Over 250,000 faces: split the selection into smaller meshes for this beta.')
            groups = _islands(bm, layer)
            if not groups:
                raise ValueError('No UV islands found.')
            # Resolve a single reference from the existing UV selection. Picking
            # one UV edge, vertex, face, or island works in the UV editor.
            mode = ('FACE' if sync else context.scene.tool_settings.uv_select_mode)
            reference_indices = []
            descriptors = []
            for index, group in enumerate(groups):
                picked = False
                for face in group:
                    if face.hide:
                        continue
                    if sync:
                        # Mesh Face selection is the source of truth in UV Sync.
                        # Vertex/Edge selection is deliberately not expanded to
                        # adjacent islands through shared mesh vertices.
                        picked = bool(face.select)
                    elif mode == 'FACE':
                        picked = all(_uv_selection(l, layer)[0] for l in face.loops)
                    elif mode == 'EDGE':
                        picked = any(_uv_selection(l, layer)[1] for l in face.loops)
                    else:
                        picked = any(_uv_selection(l, layer)[0] for l in face.loops)
                    if picked:
                        break
                if picked:
                    reference_indices.append(index)
                descriptors.append(_small_island_descriptor(group, layer, w, h))
            if sync:
                # A mesh Face can be selected on several UV islands at once.
                # Use Blender's ACTIVE Face as the reference, not all selected
                # faces. In particular, face-mode Sync ON must not turn a
                # multi-face selection into an ambiguous multi-island template.
                active_face = bm.faces.active
                if (active_face is None or not active_face.is_valid or
                        active_face.hide or not active_face.select):
                    active_face = None
                    # Some selection operations keep the active element in
                    # selection history instead of bm.faces.active.
                    history_active = bm.select_history.active
                    if (isinstance(history_active, bmesh.types.BMFace) and
                            history_active.is_valid and history_active.select and
                            not history_active.hide):
                        active_face = history_active
                if active_face is not None:
                    reference_indices = [index for index, group in enumerate(groups)
                                         if active_face in group]
                elif len(reference_indices) != 1:
                    raise ValueError(
                        f'{len(reference_indices)} islands selected, no active Face. '
                        'In Face Select mode, click one Face as the reference and retry.')
            if len(reference_indices) != 1:
                raise ValueError(f'Select ONE reference UV island (found {len(reference_indices)}).')
            ref_index = reference_indices[0]
            ref = descriptors[ref_index]
            if ref is None:
                raise ValueError('Reference island has zero/invalid UV area.')
            limit = float(st.small_island_max_px)
            tolerance = float(st.small_island_tolerance) / 100.0
            matched = []
            candidates = 0
            for index, (group, descriptor) in enumerate(zip(groups, descriptors)):
                if descriptor is None or any(face.hide for face in group):
                    continue
                if descriptor[1] > limit + 1e-5:  # sorted max(width,height)
                    continue
                candidates += 1
                same = _small_island_matches(ref, descriptor, tolerance)
                if same == self._want_similar:
                    matched.append(index)
            # Refuse to erase selection when no match exists.
            if not matched:
                self.report({'INFO'}, f'No {"similar" if self._want_similar else "different"} UV islands <= {limit:g} px; selection unchanged.')
                return {'FINISHED'}
            chosen_faces = {face for index in matched for face in groups[index]}
            if sync:
                # Convert to Face mode only AFTER resolving the reference and
                # matching island sets. Reacquire BMesh after changing modes:
                # Blender may rebuild its edit-mesh selection state.
                bm.faces.index_update()
                chosen_face_indices = {face.index for face in chosen_faces}
                # Important: bpy.ops.mesh.select_mode is context-sensitive and
                # can fail when called from the UV IMAGE_EDITOR. Set the RNA
                # selection mode directly instead, then write BMFace selection.
                tools = context.scene.tool_settings
                if not tools.mesh_select_mode[2] or any(tools.mesh_select_mode[:2]):
                    tools.mesh_select_mode = (False, False, True)
                bm = bmesh.from_edit_mesh(obj.data)
                bm.faces.ensure_lookup_table()
                bm.faces.index_update()
                # Clear the previous mesh selection first. In Face mode this
                # avoids leftover vertex/edge selection expanding to islands
                # that merely share mesh vertices.
                for face in bm.faces:
                    if not face.hide:
                        face.select_set(False)
                for face in bm.faces:
                    if not face.hide and face.index in chosen_face_indices:
                        face.select_set(True)
                bm.select_flush_mode()
                # Explicit Face mode is part of this operator's contract.
                if not tools.mesh_select_mode[2]:
                    raise ValueError('Blender did not enter Face Selection; use Face mode and retry.')
            else:
                # UV Sync OFF: preserve independent UV-corner selection behavior.
                for face in bm.faces:
                    if face.hide:
                        continue
                    chosen = face in chosen_faces
                    for loop in face.loops:
                        _set_uv_selection(loop, layer, chosen, chosen)
            bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
            self.report({'INFO'}, f'Selected {len(matched)} / {candidates} small UV islands '
                        f'({"similar" if self._want_similar else "different"}; '
                        f'{"UV Sync Face" if sync else "UV independent"}; '
                        f'max {limit:g}px, tol {st.small_island_tolerance:g}%).')
            return {'FINISHED'}
        except Exception as exc:
            self.report({'WARNING'}, f'Small Island Selection ({"Sync ON" if context.scene.tool_settings.use_uv_select_sync else "Sync OFF"}): {exc}')
            return {'CANCELLED'}


class SMARTUV_OT_select_small_similar(_SMARTUV_OT_select_small_islands):
    bl_idname = 'smart_uv.select_small_similar'
    bl_label = 'Select Similar Small Islands'
    bl_description = 'Select UV islands under the pixel size limit matching one selected reference island by size, area and quad/face count'
    _want_similar = True


class SMARTUV_OT_select_small_different(_SMARTUV_OT_select_small_islands):
    bl_idname = 'smart_uv.select_small_different'
    bl_label = 'Select Different Small Islands'
    bl_description = 'Select UV islands under the pixel size limit NOT matching one selected reference island by size, area and face count'
    _want_similar = False


class SMARTUV_PT_density(bpy.types.Panel):
    bl_label = 'Smart UV Canvas v0.11.6 Beta'
    bl_space_type = 'IMAGE_EDITOR'
    bl_region_type = 'UI'
    bl_category = 'Smart UV Canvas'

    @classmethod
    def poll(cls, context):
        return context.area is not None and context.area.type == 'IMAGE_EDITOR'

    def draw(self, context):
        st = context.scene.smart_uv_density
        col = self.layout.column(align=True)
        col.label(text='01 / TEXTURE CANVAS', icon='IMAGE_DATA')
        row = col.row(align=True)
        row.prop(st, 'width', text='Width')
        row.prop(st, 'height', text='Height')
        row = col.row(align=True)
        row.prop(st, 'canvas_checker', text='Checker Canvas')
        sub = row.row(align=True)
        sub.enabled = st.canvas_checker
        sub.prop(st, 'checker_size', text='Size (px)')
        col.operator('smart_uv.set_canvas', text='Set Canvas', icon='IMAGE_DATA')
        col.operator('smart_uv.checker_preview', text='Checker Preview ON / OFF', icon='SHADING_TEXTURE')
        col.prop(st, 'image', text='Texture (optional)')
        aw, ah = _texture_size(st)
        col.label(text=f'Active pixel space: {aw} x {ah}')
        col.label(text='Width / Height apply only with Set Canvas')
        col.separator()
        col.label(text='02 / DIRECTIONAL ALIGN', icon='ORIENTATION_GLOBAL')
        col.label(text='Absolute Align / Shift: Move 1 UV Tile')
        arrows = (('NW', 'N', 'NE'), ('W', 'CENTER', 'E'), ('SW', 'S', 'SE'))
        for arrow_row in arrows:
            ar = col.row(align=True)
            for direction in arrow_row:
                op = ar.operator('smart_uv.arrow_align_move', text={'NW':'↖','N':'↑','NE':'↗','W':'←','CENTER':'⊕','E':'→','SW':'↙','S':'↓','SE':'↘'}[direction])
                op.direction = direction
        ar=col.row(align=True)
        ar.operator('smart_uv.arrow_align_move', text='Straight H').direction='H'
        ar.operator('smart_uv.arrow_align_move', text='Straight V').direction='V'
        col.separator()
        col.label(text='03 / SMART UNWRAP', icon='UV')
        col.prop(st, 'target', text='Target px/m')
        col.prop(st, 'unwrap_mode', text='Curved Mesh')
        col.prop(st, 'unwrap_set_density', text='Apply Target Density')
        col.prop(st, 'keep_position', text='Keep Island Position')
        col.prop(st, 'guard_distortion', text='Guard Against Distortion')
        col.operator('smart_uv.smart_unwrap', text='Smart Unwrap', icon='MOD_UVPROJECT')
        col.separator()
        col.label(text='04 / MEASUREMENT', icon='TEXTURE')
        row = col.row(align=True)
        row.operator('smart_uv.get_density', text='Get Pixel', icon='EYEDROPPER')
        row.operator('smart_uv.set_density', text='Set Pixel', icon='FULLSCREEN_ENTER')
        if st.measured_count:
            col.label(text=f'Get: {st.measured:.2f} px/m  |  {st.measured_count} island(s)')
            if st.measured_edges:
                col.label(text=f'Edge: {st.min_edge_density:.1f} - {st.max_edge_density:.1f} px/m')
        col.prop(st, 'pixel_set_target', text='Set target px/m')
        col.separator()
        col.label(text='05 / ALIGN & ROTATE', icon='ORIENTATION_GLOBAL')
        row = col.row(align=True)
        row.operator('smart_uv.align_selected_edge', text='Auto Align Edge', icon='DRIVER_ROTATIONAL_DIFFERENCE')
        row.operator('smart_uv.rotate_island_90', text='Rotate 90°', icon='FILE_REFRESH')
        col.operator('smart_uv.smart_straight', text='Smart Straight', icon='IPO_LINEAR')
        row = col.row(align=True)
        row.operator('smart_uv.unfold_u', text='Unfold U', icon='UV')
        row.operator('smart_uv.unfold_v', text='Unfold V', icon='UV')
        col.separator()
        col.label(text='06 / SMART PACK', icon='UV')
        col.prop(st, 'pack_quality', text='Method')
        row = col.row(align=True)
        row.prop(st, 'pack_rotate', text='Rotate')
        row.prop(st, 'pack_scale', text='Scale to Fill')
        if st.pack_rotate:
            col.prop(st, 'pack_rotation', text='Rotation')
        col.prop(st, 'pack_keep_overlap', text='Keep Overlap Groups')
        col.prop(st, 'pack_margin_px', text='Padding (px)')
        col.operator('smart_uv.pack_selected', text='Smart Pack UV', icon='FULLSCREEN_ENTER')
        col.operator('smart_uv.pack_full', text='Smart Pack UV Full', icon='MOD_UVPROJECT')
        col.separator()
        col.label(text='07 / SMALL ISLAND SELECTION', icon='RESTRICT_SELECT_OFF')
        col.prop(st, 'small_island_max_px', text='Max Size (px)')
        col.prop(st, 'small_island_tolerance', text='Similarity (%)')
        row = col.row(align=True)
        row.operator('smart_uv.select_small_similar', text='Similar', icon='SELECT_EXTEND')
        row.operator('smart_uv.select_small_different', text='Different', icon='SELECT_SUBTRACT')



# UV Selection Memory is an optional/automatic passive service.  It receives
# mouse input but never changes Blender's selection or UV coordinates.  All
# position data is validated at Align time against the currently selected edge.
_SMARTUV_TRACKERS = set()
_SMARTUV_TRACKING_ENABLED = False


class SMARTUV_OT_selection_memory(bpy.types.Operator):
    bl_idname = 'smart_uv.selection_memory'
    bl_label = 'Smart UV Selection Memory'
    bl_description = 'Passively remember the last unambiguous UV edge click'
    bl_options = {'INTERNAL'}

    def invoke(self, context, event):
        if context.area is None or context.area.type != 'IMAGE_EDITOR' or context.window is None:
            return {'CANCELLED'}
        self._area = context.area
        self._window = context.window
        self._key = (context.window.as_pointer(), context.area.as_pointer())
        if self._key in _SMARTUV_TRACKERS:
            return {'CANCELLED'}
        self._press = None
        _SMARTUV_TRACKERS.add(self._key)
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        if (not _SMARTUV_TRACKING_ENABLED or self._area is None or
                self._area.type != 'IMAGE_EDITOR' or
                self._window is None or
                self._window.as_pointer() != self._key[0]):
            _SMARTUV_TRACKERS.discard(self._key)
            return {'CANCELLED'}
        if event.type != 'LEFTMOUSE':
            return {'PASS_THROUGH'}
        region = next((r for r in self._area.regions
                       if r.type == 'WINDOW' and r.x <= event.mouse_x < r.x+r.width
                       and r.y <= event.mouse_y < r.y+r.height), None)
        if event.value == 'PRESS':
            self._press = ((event.mouse_x, event.mouse_y), region,
                           bool(event.shift or event.ctrl or event.alt))
            return {'PASS_THROUGH'}
        if event.value != 'RELEASE' or self._press is None:
            return {'PASS_THROUGH'}
        (start_x, start_y), start_region, modified = self._press
        self._press = None
        # Clicking a sidebar button must NOT clear the UV pick just before
        # the button's Align operator runs on mouse release.
        if start_region is None:
            return {'PASS_THROUGH'}
        if region is None or region != start_region or (modified and not event.shift):
            clear_target_pick()
            clear_vertex_pick()
            return {'PASS_THROUGH'}
        if (event.mouse_x-start_x)**2 + (event.mouse_y-start_y)**2 > 64:
            clear_target_pick()
            clear_vertex_pick()
            try:
                obj=context.edit_object
                ts=context.scene.tool_settings
                if (obj is not None and obj.type=='MESH' and obj.mode=='EDIT'
                        and ts.use_uv_select_sync and ts.mesh_select_mode[0]
                        and not ts.mesh_select_mode[1]):
                    bm=bmesh.from_edit_mesh(obj.data)
                    layer=bm.loops.layers.uv.active
                    if layer is not None:
                        capture_vertex_region(obj,bm,layer,region,
                            start_x-region.x,start_y-region.y,
                            event.mouse_x-region.x,event.mouse_y-region.y)
                else:
                    clear_vertex_region()
            except (ValueError,RuntimeError,AttributeError,ReferenceError):
                clear_vertex_region()
            return {'PASS_THROUGH'}
        try:
            obj = context.edit_object
            if obj is None or obj.type != 'MESH' or obj.mode != 'EDIT':
                clear_target_pick()
                return {'PASS_THROUGH'}
            ts = context.scene.tool_settings
            if not ts.use_uv_select_sync or not (ts.mesh_select_mode[1] or ts.mesh_select_mode[0]):
                clear_target_pick()
                clear_vertex_pick()
                return {'PASS_THROUGH'}
            bm = bmesh.from_edit_mesh(obj.data)
            layer = bm.loops.layers.uv.active
            if layer is not None:
                px,py=event.mouse_x-region.x,event.mouse_y-region.y
                if ts.mesh_select_mode[0] and not ts.mesh_select_mode[1]:
                    clear_target_pick()
                    clear_vertex_region()
                    capture_vertex_near_click(obj,bm,layer,region,px,py)
                elif ts.mesh_select_mode[1]:
                    clear_vertex_pick()
                    clear_vertex_region()
                    capture_edge_near_click(obj,bm,layer,region,px,py)
            else:
                clear_target_pick()
                clear_vertex_pick()
        except (ValueError, RuntimeError, AttributeError, ReferenceError, IndexError):
            clear_target_pick()
        # IMPORTANT: Blender receives the native click. No selection flags are set.
        return {'PASS_THROUGH'}


def _smartuv_start_tracking():
    """Start once for each visible UV Editor; safe to fail and retry later."""
    if not _SMARTUV_TRACKING_ENABLED:
        return None
    if not bpy.app.background:
        for window in bpy.context.window_manager.windows:
            screen = window.screen
            if screen is None:
                continue
            for area in screen.areas:
                if area.type != 'IMAGE_EDITOR':
                    continue
                key = (window.as_pointer(), area.as_pointer())
                if key in _SMARTUV_TRACKERS:
                    continue
                region = next((r for r in area.regions if r.type == 'WINDOW'), None)
                if region is None:
                    continue
                try:
                    with bpy.context.temp_override(window=window, area=area, region=region):
                        bpy.ops.smart_uv.selection_memory('INVOKE_DEFAULT')
                except (RuntimeError, ValueError, TypeError):
                    # Native UV-sync flags remain a fallback without memory.
                    continue
    return 1.5




class SMARTUV_OT_open_extension_manager(bpy.types.Operator):
    bl_idname = 'smart_uv.open_extension_manager'
    bl_label = 'Manage / Uninstall Extension'
    bl_description = 'Open Blender Extensions settings to disable or uninstall this extension safely'

    def execute(self, context):
        try:
            bpy.ops.screen.userpref_show('INVOKE_DEFAULT')
            context.preferences.active_section = 'EXTENSIONS'
        except (RuntimeError, AttributeError, TypeError) as exc:
            self.report({'WARNING'}, f'Open Edit > Preferences > Get Extensions and search Smart UV Canvas: {exc}')
            return {'CANCELLED'}
        self.report({'INFO'}, 'In Extensions, search Smart UV Canvas and use its menu to uninstall. Restart Blender before reinstalling.')
        return {'FINISHED'}

classes = (
    SMARTUV_OT_open_extension_manager,
    SmartUVDensitySettings,
    SMARTUV_OT_set_canvas,
    SMARTUV_OT_checker_preview,
    SMARTUV_OT_get_density,
    SMARTUV_OT_set_density,
    SMARTUV_OT_smart_unwrap,
    SMARTUV_OT_pick_target_edge,
    SMARTUV_OT_selection_memory,
    SMARTUV_OT_align_edge,
    SMARTUV_OT_smart_straight,
    SMARTUV_OT_unfold_u,
    SMARTUV_OT_unfold_v,
    SMARTUV_OT_rotate_island_90,
    SMARTUV_OT_arrow_align_move,
    SMARTUV_OT_pack_selected,
    SMARTUV_OT_pack_full,
    SMARTUV_OT_select_small_similar,
    SMARTUV_OT_select_small_different,
    SMARTUV_PT_density,
)


def register():
    global _SMARTUV_TRACKING_ENABLED
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.smart_uv_density = PointerProperty(type=SmartUVDensitySettings)
    _SMARTUV_TRACKING_ENABLED = True
    if not bpy.app.timers.is_registered(_smartuv_start_tracking):
        bpy.app.timers.register(_smartuv_start_tracking, first_interval=0.7, persistent=True)


def unregister():
    global _SMARTUV_TRACKING_ENABLED
    _SMARTUV_TRACKING_ENABLED = False
    if bpy.app.timers.is_registered(_smartuv_start_tracking):
        bpy.app.timers.unregister(_smartuv_start_tracking)
    _SMARTUV_TRACKERS.clear()
    clear_target_pick()
    clear_vertex_session()
    if hasattr(bpy.types.Scene, 'smart_uv_density'):
        del bpy.types.Scene.smart_uv_density
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
