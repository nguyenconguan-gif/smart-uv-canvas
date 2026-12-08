"""Selection-driven mesh-edge one-axis UV relaxation, v0.8.4 beta.

Only this module changes. Original UV solver, density, shader, Straight,
Align and packing are not modified.
NCU (Creator & Maintainer); ChatGPT (OpenAI) (Development Assistance).
"""
import math
from collections import defaultdict
from statistics import median

import bpy
import bmesh
from bpy.props import FloatProperty, EnumProperty


def _key(loop, layer):
    uv = loop[layer].uv
    return (loop.vert.index, round(float(uv.x), 7), round(float(uv.y), 7))


def _is_edge_selected(loop, layer, settings):
    if settings.use_uv_select_sync:
        return loop.edge.select and not loop.edge.hide
    if settings.uv_select_mode == 'EDGE':
        return loop[layer].select_edge
    return loop[layer].select and loop.link_loop_next[layer].select


def _shoelace(points):
    return .5 * sum(a[0]*b[1] - a[1]*b[0]
                       for a, b in zip(points, points[1:]+points[:1]))


def solve_axis_edge_graph(initial, edges, anchors, strength=1.0, max_iter=2400):
    """Pure-Python weighted least-squares graph solver, no Blender dependency.

    initial: vertex-key -> current axis pixel coordinate.
    edges: (key_a, key_b, desired SIGNED axis distance, edge_weight).
    anchors: vertex keys fixed at their original coordinates.

    Minimizes sum(w*((x_b-x_a)-target)**2) by Gauss-Seidel, preserving
    source anchor(s) and letting other vertices move without bounds/old-position
    penalties. Designed for UV seam-split vertex keys, not mesh vertices.
    """
    if not initial:
        return {}
    adj = defaultdict(list)
    for a, b, distance, weight in edges:
        if a == b or a not in initial or b not in initial or weight <= 0:
            continue
        adj[a].append((b, -distance, weight))  # x_a should be x_b - distance
        adj[b].append((a, distance, weight))   # x_b should be x_a + distance
    if not adj:
        return dict(initial)
    pinned = set(anchors) & set(initial)
    # Explicit anchoring keeps the solution translationally well-defined.
    if not pinned:
        pinned = {min(initial, key=lambda k: initial[k])}
    result = dict(initial)
    free = sorted((k for k in initial if k not in pinned and k in adj),
                  key=lambda k: initial[k])
    # Graph partitions without an anchored vertex require one local anchor.
    visited=set()
    for k in adj:
        if k in visited:
            continue
        stack=[k]; comp=set()
        while stack:
            v=stack.pop()
            if v in comp: continue
            comp.add(v)
            stack.extend(n for n,_,_ in adj[v] if n not in comp)
        visited |= comp
        if not (comp & pinned):
            pinned.add(min(comp, key=lambda v: initial[v]))
    free=[k for k in free if k not in pinned]
    for _ in range(max_iter):
        max_delta=0.0
        for key in free:
            links=adj[key]
            total=sum(w for _,_,w in links)
            if total < 1e-16:
                continue
            estimate=sum(w*(result[nbr]+offset) for nbr,offset,w in links)/total
            new=result[key] + 1.35*(estimate-result[key])
            max_delta=max(max_delta, abs(new-result[key]))
            result[key]=new
        if max_delta < 1e-6:
            break
    return {key: initial[key] + strength*(result[key]-initial[key]) for key in initial}


def _tri_angle_error(world, pixel):
    """Difference in triangle angles between world-space mesh and pixel UV.

    Returns mean normalized error 0..1. Scale alone has zero angle error;
    edge-density errors are calculated separately to catch that case.
    """
    def angles(pts):
        out=[]
        for i in range(3):
            ax,ay,az=pts[i]
            bx,by,bz=pts[(i+1)%3]
            cx,cy,cz=pts[(i+2)%3]
            ab=(bx-ax,by-ay,bz-az)
            ac=(cx-ax,cy-ay,cz-az)
            den=math.sqrt(sum(t*t for t in ab)*sum(t*t for t in ac))
            if den<1e-12: return None
            dot=sum(x*y for x,y in zip(ab,ac))/den
            out.append(math.acos(max(-1.0,min(1.0,dot))))
        return out
    a,b=angles(world),angles(pixel)
    if a is None or b is None: return 0.0
    return sum(abs(x-y) for x,y in zip(a,b))/(3.0*math.pi)


def _choose_side(edge_errors, angle_errors, anchor_x, lo, hi, preference='AUTO'):
    """Choose one direction from an anchor, using stretch + edge spacing.

    edge_errors/angle_errors: (axis-midpoint in pixels, nonnegative error).
    Explicit preference is for diagnostic F9 access only; AUTO is default.
    """
    if preference == 'POSITIVE': return 1
    if preference == 'NEGATIVE': return -1
    span=max(hi-lo,1e-6)
    # Boundary anchors have only one meaningful direction into the island.
    if anchor_x <= lo+.03*span: return 1
    if anchor_x >= hi-.03*span: return -1
    # Angle measures shape distortion; density error catches pure stretching.
    scores=[0.0,0.0]; weights=[0.0,0.0]
    for x,error in edge_errors:
        if abs(x-anchor_x) <= 1e-6: continue
        i=1 if x>anchor_x else 0
        scores[i]+=max(0.0,error);weights[i]+=1.0
    for x,error in angle_errors:
        if abs(x-anchor_x) <= 1e-6: continue
        i=1 if x>anchor_x else 0
        scores[i]+=2.0*max(0.0,error);weights[i]+=2.0
    left=scores[0]/weights[0] if weights[0] else 0.0
    right=scores[1]/weights[1] if weights[1] else 0.0
    if abs(right-left)<1e-5:
        # Deterministic tie breaker, never relax both sides automatically.
        return 1 if hi-anchor_x >= anchor_x-lo else -1
    return 1 if right>left else -1


def _island_solution(group, layer, axis, dimensions, obj, settings, strength, unit_scale, side_preference):
    # Deduplicate seam-split UV corners, retaining distinct UV points when
    # the mesh vertex is shared between UV islands.
    w,h=dimensions
    dims=(w,h)
    other=1-axis
    initial={}; loops_by_key=defaultdict(list); mesh_edges={}; selected=[]
    for face in group:
        if face.hide:
            continue
        for lp in face.loops:
            k=_key(lp,layer)
            uv=lp[layer].uv
            initial[k]=(float(uv.x)*w,float(uv.y)*h)
            loops_by_key[k].append(lp)
            if settings.use_uv_select_sync:
                is_sel = lp.vert.select and not lp.vert.hide
            else:
                is_sel = bool(lp[layer].select)
            if is_sel:
                selected.append(k)
            nl=lp.link_loop_next
            b=_key(nl,layer)
            if k==b: continue
            eid=tuple(sorted((k,b)))
            length=((obj.matrix_world@lp.vert.co)-(obj.matrix_world@nl.vert.co)).length*unit_scale
            if length < 1e-10: continue
            if eid not in mesh_edges:
                mesh_edges[eid]=(k,b,float(length),bool(_is_edge_selected(lp,layer,settings)))
            elif _is_edge_selected(lp,layer,settings):
                a0,b0,L,_=mesh_edges[eid]
                mesh_edges[eid]=(a0,b0,L,True)
    if len(initial)<3 or not mesh_edges:
        return {}, 'No connected UV edges.'

    # Texel-density reference comes from cross-axis edges. This remains
    # independent of the direction being relaxed (as far as geometry permits).
    transverse=[]
    for a,b,length,_ in mesh_edges.values():
        pa,pb=initial[a],initial[b]
        dx=abs(pb[axis]-pa[axis]); dy=abs(pb[other]-pa[other])
        if dy>1e-5 and dy>dx*1.75:
            transverse.append(dy/length)
    if not transverse:
        # A thin one-row strip has no reliable independent scale. The current
        # along-axis scale is a documented fallback, not a pretended new target.
        along=[abs(initial[b][axis]-initial[a][axis])/length
               for a,b,length,_ in mesh_edges.values()
               if abs(initial[b][axis]-initial[a][axis])>1e-5]
        if not along:
            return {}, 'No reliable texel density for the selected direction.'
        density=median(along)
    else:
        density=median(transverse)
    if not math.isfinite(density) or density<=1e-9:
        return {}, 'Invalid texel-density reference.'

    targets=[]
    edge_errors=[]
    for a,b,length,is_sel in mesh_edges.values():
        pa,pb=initial[a],initial[b]
        dx=pb[axis]-pa[axis]; dy=pb[other]-pa[other]
        uvlen=math.hypot(dx,dy)
        if uvlen<1e-8: continue
        # Preserve edge direction from initial UV. Cross-axis aligned edges
        # should not be stretched in U/V, giving coherent straight columns.
        if abs(dx) <= max(1e-6, .08*abs(dy)):
            target=0.0
            weight=2.0
        else:
            # Geometry determines edge length in pixel-space. The other axis
            # is immutable, so only the residual is assigned to this axis.
            total=length*density
            remaining=max(0.0,total*total-dy*dy)
            target=math.copysign(math.sqrt(remaining),dx)
            # Do not force nearly perpendicular diagonal edges into a long
            # horizontal projection; prioritise edges predominantly along U.
            alignment=abs(dx)/uvlen
            weight=.15+3.0*alignment*alignment
            if abs(dx)<abs(dy)*.15:
                weight*=.25
        targets.append((a,b,target,weight))
        if abs(dx)>max(1e-5,abs(dy)*.2):
            # Compare 1D edge projection to the mesh-derived target.
            # Log error detects both under- and over-stretched intervals.
            actual=max(abs(dx),1e-6)
            desired=max(abs(target),1e-6)
            score=min(4.0,abs(math.log(actual/desired)))
            edge_errors.append(((pa[axis]+pb[axis])*.5,score))
    if not targets:
        return {}, 'No usable UV-to-mesh edge constraints.'

    # Selection has two distinct meanings: partial selection marks the region
    # the artist WANTS TO MOVE, whereas full island selection relaxes the whole
    # island. Neither case turns all selected points into hard anchors.
    selected_keys=set(selected)
    selection_fraction=len(selected_keys)/max(1,len(initial))
    is_full=selection_fraction>=.90
    axis_values=[v[axis] for v in initial.values()]
    lo,hi=min(axis_values),max(axis_values)
    span=max(hi-lo,1e-8)
    tol=max(1e-5,span*1e-5)
    # Partial selection identifies the moving region; a full selection has
    # no positional preference, so its direction MUST be diagnosed instead
    # of automatically anchoring the low-axis boundary (v0.8.3 bug).
    if not selected_keys:
        return {}, 'Select UV vertices or edges to unfold.'
    selected_coord=median(initial[k][axis] for k in selected_keys)
    if is_full:
        selected_coord=(lo+hi)*0.5
    # Direction is chosen below, once both density and angle errors are known.
    # Angle stretch from triangles is used as a secondary local distortion
    # cue, not Blender's visual overlay, whose colors are display-only.
    angle_errors=[]
    for face in group:
        if face.hide or len(face.loops)<3: continue
        # Fan triangles are adequate as a directional diagnostic. The main
        # edge graph still handles n-gon topology, independent of this metric.
        corners=list(face.loops)
        for j in range(1,len(corners)-1):
            triangle=(corners[0],corners[j],corners[j+1])
            world=[];pixel=[]
            for lp in triangle:
                co=obj.matrix_world @ lp.vert.co
                world.append((float(co.x),float(co.y),float(co.z)))
                uv=initial[_key(lp,layer)]
                pixel.append((uv[0],uv[1],0.0))
            score=_tri_angle_error(world,pixel)
            avg=sum(initial[_key(lp,layer)][axis] for lp in triangle)/3.0
            angle_errors.append((avg,score))

    # Full island: compare error on both sides. This is invariant to a 180
    # degree rotation: swapping left/right also swaps the chosen anchor.
    # Partial selection: honor the artist's chosen side; only truly central
    # selections fall back to distortion diagnostics.
    if side_preference == 'NEGATIVE':
        direction=-1
    elif side_preference == 'POSITIVE':
        direction=1
    elif is_full:
        direction=_choose_side(edge_errors,angle_errors,selected_coord,lo,hi)
    elif selected_coord < (lo+hi)*0.5 - 0.05*span:
        direction=-1
    elif selected_coord > (lo+hi)*0.5 + 0.05*span:
        direction=1
    else:
        direction=_choose_side(edge_errors,angle_errors,selected_coord,lo,hi)

    # Pin only the boundary OPPOSITE the direction that should unfold.
    # Never pin the user's selected region as a side effect of selection.
    anchors={k for k,v in initial.items()
             if (v[axis]>=hi-tol if direction<0 else v[axis]<=lo+tol)}
    # Preserve the straight columns/rows that the artist already created.
    # These strong *relative* constraints are not pins: each full column may
    # travel freely, but its members must remain aligned on the active axis.
    buckets=defaultdict(list)
    for key,val in initial.items():
        q=round((val[axis]-lo)/tol)
        buckets[q].append(key)
    for keys in buckets.values():
        if len(keys)<2:continue
        rep=keys[0]
        for k in keys[1:]:
            targets.append((rep,k,initial[k][axis]-initial[rep][axis],500.0))
    # For partial selection, preserve the untouched side using weak absolute
    # constraints relative to a virtual anchor key. Selected points have NO
    # positional penalty. This limits global drift without pinning the target.
    if not is_full:
        stable=[k for k,v in initial.items()
                if (v[axis]>selected_coord+tol if direction<0
                    else v[axis]<selected_coord-tol)]
        if anchors:
            reference=min(anchors,key=lambda k:abs(initial[k][axis]-selected_coord))
            for k in stable:
                if k==reference:continue
                targets.append((reference,k,
                                initial[k][axis]-initial[reference][axis],15.0))
    old={k:v[axis] for k,v in initial.items()}
    solved=solve_axis_edge_graph(old,targets,anchors,strength,max_iter=2400)
    if max(abs(solved[k]-old[k]) for k in old)<1e-4:
        return {}, 'No meaningful mesh-edge relaxation for this island.'
    return {lp:solved[k]/dims[axis] for k,lps in loops_by_key.items() for lp in lps},None


def _face_area_at(face,layer,axis,old,new,blend):
    coords=[]
    for lp in face.loops:
        original=old[lp]
        changed=new.get(lp,original[axis])
        value=original[axis]+blend*(changed-original[axis])
        if axis==0:
            coords.append((value,original[1]))
        else:
            coords.append((original[0],value))
    return _shoelace(coords)


def _safeguard(group,layer,axis,old,proposals):
    # A global line search preserves the connected mesh-edge solution and
    # avoids folding UV faces. Unlike previous mapping, individual vertices
    # are not forced to share a single 1D remapping.
    baseline={f:_face_area_at(f,layer,axis,old,{},0.0)
              for f in group if not f.hide}
    for blend in (1.0,.75,.5,.25,.125,.0625,.03125,.015625):
        good=True
        for f,area0 in baseline.items():
            if abs(area0)<1e-13: continue
            a=_face_area_at(f,layer,axis,old,proposals,blend)
            if a*area0<=0 or abs(a)<.02*abs(area0):
                good=False;break
        if good:
            return {lp:old[lp][axis]+blend*(x-old[lp][axis]) for lp,x in proposals.items()},blend
    return {},0.0


class _BaseUnfold(bpy.types.Operator):
    bl_options={'REGISTER','UNDO'}
    axis=0
    strength:FloatProperty(name='Unfold Strength',description='Geometry-edge relaxation strength',default=1.0,min=0.0,max=1.0)
    side:EnumProperty(name='Relax Side',description='Auto detects the distorted side for full islands; partial selection follows the selected side',
        items=[('AUTO','Auto (Distortion / Selection)','Full island: most distorted side; partial: selected side'),
               ('NEGATIVE','Negative Axis','Relax toward smaller U or V'),
               ('POSITIVE','Positive Axis','Relax toward larger U or V')],default='AUTO')

    @classmethod
    def poll(cls,context):
        return (context.area and context.area.type=='IMAGE_EDITOR'
                and context.edit_object and context.edit_object.type=='MESH'
                and context.edit_object.mode=='EDIT')

    def execute(self,context):
        from . import _collect_pixel_selection
        obj=None; old=None; layer=None
        try:
            settings=context.scene.smart_uv_density
            obj,bm,layer,groups,w,h,_=_collect_pixel_selection(context,settings)
            old={lp:lp[layer].uv.copy() for face in bm.faces for lp in face.loops}
            accepted={};notes=[];changed_groups=0
            unit_scale=float(context.scene.unit_settings.scale_length) or 1.0
            for group in groups:
                proposed,reason=_island_solution(group,layer,self.axis,(w,h),obj,
                                                  context.scene.tool_settings,self.strength,unit_scale,self.side)
                if not proposed:
                    if reason: notes.append(reason)
                    continue
                safe,blend=_safeguard(group,layer,self.axis,old,proposed)
                if safe:
                    accepted.update(safe);changed_groups+=1
                    if blend<1:notes.append('safety blend %.3f'%blend)
                else:
                    notes.append('island skipped to prevent a folded UV face')
            if not accepted:
                raise ValueError(notes[0] if notes else 'No safe one-axis movement found.')
            count=0
            for lp,x in accepted.items():
                if abs(float(old[lp][self.axis])-x)>1e-8: count+=1
                lp[layer].uv[self.axis]=x
            if count==0:
                raise ValueError('No UV vertices moved.')
            bmesh.update_edit_mesh(obj.data,loop_triangles=False,destructive=False)
            self.report({'INFO'},'Selection-driven Unfold %s: %s islands, %s loop coordinates%s' %
                        ('U' if self.axis==0 else 'V',changed_groups,count,
                         '; '+notes[0] if notes else ''))
            return {'FINISHED'}
        except (ValueError,RuntimeError,AttributeError,IndexError,ZeroDivisionError) as exc:
            if obj is not None and old is not None and layer is not None:
                for lp,uv in old.items():lp[layer].uv=uv
                bmesh.update_edit_mesh(obj.data,loop_triangles=False,destructive=False)
            self.report({'WARNING'},str(exc))
            return {'CANCELLED'}

class SMARTUV_OT_unfold_u(_BaseUnfold):
    bl_idname='smart_uv.unfold_u'
    bl_label='Unfold U'
    bl_description='Relax selected mesh-edge region along U only; V stays unchanged'
    axis=0

class SMARTUV_OT_unfold_v(_BaseUnfold):
    bl_idname='smart_uv.unfold_v'
    bl_label='Unfold V'
    bl_description='Relax selected mesh-edge region along V only; U stays unchanged'
    axis=1
