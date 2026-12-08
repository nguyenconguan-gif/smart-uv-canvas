"""Reusable checker canvas and safe preview helpers for Smart UV Canvas."""
import json
import math
import bpy
import bmesh

IMAGE_TAG = 'smart_uv_toolkit_canvas'
MATERIAL_TAG = 'smart_uv_toolkit_canvas_material'
PREVIEW_BACKUP = '_smartuv_preview_backup_v072'
MAX_CHECKER_PREVIEW_PIXELS = 1_048_576


def _matches(datablock, **tags):
    return all(datablock.get(k) == v for k, v in tags.items())


def find_canvas_image(width, height, checker_size):
    """Find by stable custom properties, never rely on .001 or exact names."""
    tags = dict(smart_uv_toolkit_canvas=True, smart_uv_target_width=width,
                smart_uv_target_height=height, smart_uv_checker_size=checker_size,
                smart_uv_canvas_mode='CHECKER' if checker_size else 'BLANK')
    for img in bpy.data.images:
        if _matches(img, **tags):
            return img
    return None


def get_or_create_checker_image(width, height, checker_size):
    img = find_canvas_image(width, height, checker_size)
    if img is not None:
        return img
    # Preview image only; the procedural material uses the true W/H values.
    ratio = min(1.0, math.sqrt(MAX_CHECKER_PREVIEW_PIXELS / float(width * height)))
    pw, ph = max(1, round(width * ratio)), max(1, round(height * ratio))
    name = f'SmartUV Checker {width}x{height} {checker_size}px'
    img = bpy.data.images.new(name, width=pw, height=ph, alpha=False, float_buffer=False)
    img[IMAGE_TAG] = True
    img['smart_uv_target_width'] = width
    img['smart_uv_target_height'] = height
    img['smart_uv_checker_size'] = checker_size
    img['smart_uv_canvas_mode'] = 'CHECKER'
    img.use_fake_user = True
    # Blender's Image.pixels are linear RGBA floats. Use NumPy efficiently to
    # avoid per-pixel Python loops, even for 1024x4096 previews.
    try:
        import numpy as np
        yy = (np.arange(ph, dtype=np.float64) + .5) * height / ph
        xx = (np.arange(pw, dtype=np.float64) + .5) * width / pw
        iy = np.floor(yy / checker_size).astype(np.int32)
        ix = np.floor(xx / checker_size).astype(np.int32)
        dark = ((iy[:, None] + ix[None, :]) & 1).astype(bool)
        pixels = np.empty((ph,pw,4),dtype=np.float32)
        # Checker shades intended as neutral, high contrast and non-glaring.
        pixels[:,:,:3] = np.where(dark[:,:,None], .18, .72)
        pixels[:,:,3] = 1.0
        img.pixels.foreach_set(pixels.ravel())
        img.update()
    except Exception:
        # Do not silently substitute a misleading checker preview.
        bpy.data.images.remove(img)
        raise
    return img


def get_or_create_canvas_material(width, height, checker_size, image):
    mode = 'CHECKER' if checker_size else 'BLANK'
    tags = dict(smart_uv_toolkit_canvas_material=True,
                smart_uv_target_width=width, smart_uv_target_height=height,
                smart_uv_checker_size=checker_size, smart_uv_canvas_mode=mode)
    for material in bpy.data.materials:
        if _matches(material, **tags):
            # User edits to an existing tagged shader remain untouched.
            return material
    name = f'SmartUV {mode.title()} {width}x{height}'
    if checker_size:
        name += f' {checker_size}px'
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    for key, val in tags.items():
        material[key] = val
    material.use_fake_user = True
    nodes = material.node_tree.nodes
    nodes.clear()
    links = material.node_tree.links
    out = nodes.new('ShaderNodeOutputMaterial')
    out.location = (460,20)
    bsdf = nodes.new('ShaderNodeBsdfPrincipled')
    bsdf.location = (200,20)
    bsdf.inputs['Roughness'].default_value = .85
    links.new(bsdf.outputs['BSDF'],out.inputs['Surface'])
    if checker_size:
        uv = nodes.new('ShaderNodeTexCoord')
        uv.location = (-700,20)
        multiply = nodes.new('ShaderNodeVectorMath')
        multiply.operation = 'MULTIPLY'
        multiply.inputs[1].default_value = (width / float(checker_size),
                                            height / float(checker_size), 1.0)
        multiply.location = (-460,20)
        checker = nodes.new('ShaderNodeTexChecker')
        checker.location = (-200,20)
        checker.inputs['Scale'].default_value = 1.0
        checker.inputs['Color1'].default_value = (.18,.18,.18,1)
        checker.inputs['Color2'].default_value = (.72,.72,.72,1)
        links.new(uv.outputs['UV'], multiply.inputs[0])
        links.new(multiply.outputs['Vector'],checker.inputs['Vector'])
        links.new(checker.outputs['Color'],bsdf.inputs['Base Color'])
    else:
        img_node = nodes.new('ShaderNodeTexImage')
        img_node.location=(-180,20)
        img_node.image=image
        links.new(img_node.outputs['Color'],bsdf.inputs['Base Color'])
    return material


def _selected_mesh_objects(context):
    return [obj for obj in context.selected_objects if obj.type == 'MESH']


def _set_all_faces(obj, material_index):
    if obj.mode == 'EDIT':
        bm=bmesh.from_edit_mesh(obj.data)
        for face in bm.faces:
            face.material_index=material_index
        bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
    else:
        for face in obj.data.polygons:
            face.material_index=material_index


def _face_indices(obj):
    if obj.mode == 'EDIT':
        bm=bmesh.from_edit_mesh(obj.data)
        bm.faces.ensure_lookup_table()
        bm.faces.index_update()
        return [f.material_index for f in bm.faces]
    return [f.material_index for f in obj.data.polygons]


def _write_face_indices(obj, indices):
    if obj.mode=='EDIT':
        bm=bmesh.from_edit_mesh(obj.data)
        bm.faces.ensure_lookup_table()
        bm.faces.index_update()
        if len(bm.faces)!=len(indices):
            raise ValueError('Face topology changed during Checker Preview')
        for face,i in zip(bm.faces,indices):
            face.material_index=int(i)
        bmesh.update_edit_mesh(obj.data,loop_triangles=False,destructive=False)
    else:
        if len(obj.data.polygons)!=len(indices):
            raise ValueError('Face topology changed during Checker Preview')
        for face,i in zip(obj.data.polygons,indices):
            face.material_index=int(i)


def apply_canvas_material(context, material):
    applied=0
    for obj in _selected_mesh_objects(context):
        if PREVIEW_BACKUP in obj:
            raise ValueError('Turn Checker Preview OFF before Set Canvas')
        if obj.data.users > 1:
            raise ValueError(f'{obj.name}: mesh data shared by multiple objects; make Single User before assigning Canvas')
        mats=obj.data.materials
        idx=next((i for i,m in enumerate(mats) if m==material),None)
        if idx is None:
            mats.append(material)
            idx=len(mats)-1
        _set_all_faces(obj,idx)
        applied+=1
    return applied


def _restore_preview_object(obj):
    if PREVIEW_BACKUP not in obj:
        return False
    data=json.loads(obj[PREVIEW_BACKUP])
    if obj.data.users>1:
        raise ValueError(f'{obj.name}: mesh became shared; cannot restore safely')
    slots=data['slots']
    if len(obj.material_slots)!=len(slots):
        raise ValueError(f'{obj.name}: material slots changed during Preview')
    # Only restore material references, leaving every polygon index untouched.
    for slot,name in zip(obj.material_slots,slots):
        if name and bpy.data.materials.get(name) is None:
            raise ValueError(f'{obj.name}: original material {name} not found')
        slot.material = bpy.data.materials.get(name) if name else None
    del obj[PREVIEW_BACKUP]
    return True


def _base_color_image_dimensions(material):
    """Read the image feeding Principled Base Color without editing its graph.

    Reroutes and simple color-processing nodes are followed. If multiple
    different images feed Base Color (a mix), return None instead of guessing.
    """
    if material is None or not material.use_nodes or not material.node_tree:
        return None
    nodes = material.node_tree.nodes
    principled = [node for node in nodes if node.type == 'BSDF_PRINCIPLED']
    if not principled:
        return None
    # Prefer BSDF routed into active Material Output when available.
    active_out = next((node for node in nodes if node.type == 'OUTPUT_MATERIAL'
                       and node.is_active_output), None)
    if active_out:
        surface = active_out.inputs.get('Surface')
        if surface and surface.is_linked:
            source = surface.links[0].from_node
            if source in principled:
                principled = [source]
    def visit_socket(sock, visited):
        if sock is None or not sock.is_linked:
            return set()
        found = set()
        for link in sock.links:
            node = link.from_node
            if node.as_pointer() in visited:
                continue
            newer = visited | {node.as_pointer()}
            if node.type == 'TEX_IMAGE':
                img = node.image
                if img and img.size[0] > 0 and img.size[1] > 0:
                    found.add((int(img.size[0]), int(img.size[1])))
            else:
                for inp in node.inputs:
                    if inp.is_linked:
                        found.update(visit_socket(inp, newer))
        return found
    for bsdf in principled:
        colors = visit_socket(bsdf.inputs.get('Base Color'), set())
        if len(colors) == 1:
            return next(iter(colors))
    return None


def _material_preview_dimensions(material, context, settings):
    return _base_color_image_dimensions(material) or _preview_dimensions(context, settings)


def toggle_checker_preview(context, material=None, material_for_slot=None):
    objs=_selected_mesh_objects(context)
    if not objs:
        raise ValueError('Select at least one Mesh object for Checker Preview')
    existing=[o for o in objs if PREVIEW_BACKUP in o]
    if existing:
        for obj in existing:
            _restore_preview_object(obj)
        return False,len(existing)
    if material is None and material_for_slot is None:
        raise ValueError('Missing checker material')
    for obj in objs:
        if obj.data.users>1:
            raise ValueError(f'{obj.name}: shared Mesh data; make Single User first')
        if len(obj.material_slots)==0 or all(s.material is None for s in obj.material_slots):
            raise ValueError(f'{obj.name}: no user shader linked; use Set Canvas instead')
        if any(s.material and s.material.get(MATERIAL_TAG) for s in obj.material_slots):
            raise ValueError(f'{obj.name}: already has a SmartUV Canvas shader; Preview is for user-linked shaders')
    # Build all replacement materials before modifying any object. Each slot
    # may use a different Base Color texture resolution.
    assignments={}
    for obj in objs:
        assignments[obj.name]=[
            (material_for_slot(slot.material) if material_for_slot and slot.material else material)
            for slot in obj.material_slots
        ]
    for obj in objs:
        obj[PREVIEW_BACKUP]=json.dumps({'slots':[s.material.name if s.material else None for s in obj.material_slots]})
        for slot,replacement in zip(obj.material_slots,assignments[obj.name]):
            if slot.material is not None and replacement is not None:
                slot.material = replacement
    return True,len(objs)


class SMARTUV_OT_checker_preview(bpy.types.Operator):
    bl_idname='smart_uv.checker_preview'
    bl_label='Checker Preview ON/OFF'
    bl_description='Temporarily show checker on meshes with user shaders; click again to restore their original materials'
    bl_options={'REGISTER','UNDO'}

    def execute(self,context):
        try:
            st=context.scene.smart_uv_density
            selected=_selected_mesh_objects(context)
            if any(PREVIEW_BACKUP in obj for obj in selected):
                on,count=toggle_checker_preview(context)
            else:
                size=int(st.checker_size)
                def preview_material(user_material):
                    w,h=_material_preview_dimensions(user_material,context,st)
                    img=get_or_create_checker_image(w,h,size)
                    return get_or_create_canvas_material(w,h,size,img)
                on,count=toggle_checker_preview(context,material_for_slot=preview_material)
            if on:
                for area in context.screen.areas:
                    if area.type=='VIEW_3D':
                        area.spaces.active.shading.type='MATERIAL'
            self.report({'INFO'},f'Checker Preview {"ON" if on else "OFF"} for {count} object(s)')
            return {'FINISHED'}
        except Exception as exc:
            self.report({'WARNING'},f'Checker Preview: {exc}')
            return {'CANCELLED'}


def _preview_dimensions(context,settings):
    """Silent fallback to the current canvas when Base Color is unavailable."""
    space=context.space_data
    img=space.image if space and space.type=='IMAGE_EDITOR' else None
    if img is not None:
        w=int(img.get('smart_uv_target_width',img.size[0]))
        h=int(img.get('smart_uv_target_height',img.size[1]))
        if w>0 and h>0:
            return w,h
    return int(settings.applied_width),int(settings.applied_height)
