"""Mesh-edge-based UV topology for Smart UV Canvas v0.9.4.

UV corner identity is a BMLoop, not a rounded (mesh vertex, UV) tuple.
Coincident but disconnected islands remain separate, even at 100% overlap.
This module never changes selection or UV coordinates.
"""
from collections import defaultdict


def _close_uv(a, b, layer, tolerance):
    uv_a = a[layer].uv
    uv_b = b[layer].uv
    return (uv_a - uv_b).length <= tolerance


class _UnionFind:
    def __init__(self, items):
        self.parent = {x: x for x in items}
        self.rank = {x: 0 for x in items}

    def find(self, x):
        parent = self.parent
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a == b:
            return
        if self.rank[a] < self.rank[b]:
            a, b = b, a
        self.parent[b] = a
        if self.rank[a] == self.rank[b]:
            self.rank[a] += 1


def build_uv_topology(bm, layer, tolerance=1e-6):
    """Return face islands and per-island UV vertex groups.

    Faces connect only through the SAME BMesh edge with matching UVs at
    both mesh endpoints. At those same endpoints, corner loops are joined
    into a UV vertex group. UV overlap alone is never a connection.
    Non-manifold edges are compared pairwise.

    Returns dict with 'islands', 'vertices', 'loop_to_island',
    'loop_to_vertex'. All identifiers are valid only for this BMesh state.
    """
    faces = [f for f in bm.faces if not f.hide]
    loops = [lp for f in faces for lp in f.loops]
    face_union = _UnionFind(faces)
    corner_union = _UnionFind(loops)
    by_mesh_edge = defaultdict(list)
    for lp in loops:
        by_mesh_edge[lp.edge].append(lp)

    for edge_loops in by_mesh_edge.values():
        for idx, a in enumerate(edge_loops):
            # map mesh endpoint identity to the UV corner on each side
            a_ends = {a.vert: a, a.link_loop_next.vert: a.link_loop_next}
            for b in edge_loops[idx+1:]:
                b_ends = {b.vert: b, b.link_loop_next.vert: b.link_loop_next}
                if a_ends.keys() != b_ends.keys():
                    continue
                if not all(_close_uv(a_ends[v], b_ends[v], layer, tolerance)
                           for v in a_ends):
                    continue
                face_union.union(a.face, b.face)
                for vert in a_ends:
                    corner_union.union(a_ends[vert], b_ends[vert])

    face_components = defaultdict(list)
    for f in faces:
        face_components[face_union.find(f)].append(f)
    islands = list(face_components.values())
    face_to_island = {f: idx for idx, group in enumerate(islands) for f in group}
    loop_to_island = {lp: face_to_island[lp.face] for lp in loops}

    # Group keys are (island, loop connectivity root). They never depend
    # on UV position, so moving the selection does not merge UV nodes.
    corner_components = defaultdict(list)
    for lp in loops:
        corner_components[(loop_to_island[lp], corner_union.find(lp))].append(lp)
    vertices = list(corner_components.values())
    loop_to_vertex = {lp: idx for idx, group in enumerate(vertices) for lp in group}
    return {'islands': islands, 'vertices': vertices,
            'loop_to_island': loop_to_island, 'loop_to_vertex': loop_to_vertex}


def selected_groups(topology, layer, tools, is_selected):
    """Return selected corners in separate topology groups.

    Never grow the selection to another island (or even an unselected
    corner in the same island). In Sync mode, Blender may mark several
    corners of one selected mesh vertex: all are intentional inputs to
    Absolute Align. We cannot infer a hidden cursor target from Sync flags.
    """
    result = []
    for group in topology['vertices']:
        chosen = [lp for lp in group if is_selected(lp, layer, tools)]
        if chosen:
            result.append(chosen)
    return result
