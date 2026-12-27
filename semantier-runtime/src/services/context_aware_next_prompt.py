"""Advisory Next-Prompt packet boundary over existing native and graph owners.

The caller must independently authorize the exact current conversation and admitted graph.
Selection never creates a graph, reads global memory or confers execution authority.
"""
from __future__ import annotations

import json
import unicodedata

from contracts.semantic_kernel import ContextEdge

# Load exactly the checked-in first-party plugin implementation. Do not
# depend on a profile's sys.path or on a Runtime module inside native Hermes.
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
_native_path=Path(__file__).resolve().parents[2]/"semantier-skills/plugins/context_aware_next_prompt/native.py"
_spec=spec_from_file_location("_semantier_next_prompt_native",_native_path)
if _spec is None or _spec.loader is None:
    raise ImportError("Next-Prompt native package unavailable")
native=module_from_spec(_spec)
_spec.loader.exec_module(native)

MAX_GRAPH_ASSERTIONS = 256
MAX_GRAPH_DEPTH = 2
MAX_RELATED_ASSERTIONS = 3
MAX_QUOTE_CHARS = 600
MAX_EVIDENCE = 4
bounded_dialogue=native.bounded_dialogue
is_machine_row=native.is_machine_row
parse_suggestion=native.parse_suggestion
classify_completion=native.classify_completion

def related_assertions(graph, *, anchor_ids, eligible_assertion_ids):
    """Traverse only source-assertion-backed exact edges from owner-selected task anchors.

    Semantica PathFinder returns actual paths on the existing admitted topology.
    No matching related text, global rank, guessed edges or unsupported derivations.
    Exclude parallel edges and targets with multiple shortest two-hop paths.
    """
    from networkx import DiGraph
    from semantier.knowledge_feature_packs.semantica_adapter import _ensure_vendored_semantica_importable
    _ensure_vendored_semantica_importable()
    from semantica.kg.path_finder import PathFinder

    if (len(graph.assertions) > MAX_GRAPH_ASSERTIONS or len(graph.nodes) > 2 * MAX_GRAPH_ASSERTIONS
            or len(graph.edges) > MAX_GRAPH_ASSERTIONS):
        return ()
    nodes = {node.node_id for node in graph.nodes}
    scope = set(eligible_assertion_ids)
    anchor_ids = tuple(sorted(set(anchor_ids) & nodes))[:3]
    if not anchor_ids:
        return ()
    exact_edges = {edge.edge_id: edge for edge in graph.edges}
    evidence = set(graph.evidence)
    topology = DiGraph()
    topology.add_nodes_from(nodes)
    pairs = {}
    for assertion in sorted(graph.assertions, key=lambda item: item.assertion_id):
        if assertion.assertion_id not in scope or assertion.origin != "SOURCE" or not set(assertion.evidence) <= evidence:
            continue
        edge = ContextEdge.from_assertion(assertion)
        if exact_edges.get(edge.edge_id) != edge or not {edge.source_id, edge.target_id} <= nodes:
            continue
        pair = edge.source_id, edge.target_id
        pairs.setdefault(pair, []).append(assertion.assertion_id)
    for (left, right), ids in pairs.items():
        if len(ids) == 1:
            topology.add_edge(left, right, assertion=ids[0])
    finder = PathFinder(default_algorithm="bfs")
    paths = []
    for anchor in anchor_ids:
        # Bound traversal expansion before invoking existing PathFinder.
        direct = set(topology.successors(anchor))
        candidates = direct.copy()
        for neighbor in sorted(direct):
            candidates.update(topology.successors(neighbor))
        for target in sorted(candidates)[:MAX_GRAPH_ASSERTIONS]:
            if target == anchor:
                continue
            if target not in direct and len(direct.intersection(topology.predecessors(target))) != 1:
                continue
            path = finder.bfs_shortest_path(topology, anchor, target)
            if 2 <= len(path) <= MAX_GRAPH_DEPTH + 1:
                paths.append((len(path), tuple(path)))
    selected = []
    for _, path in sorted(paths):
        step_ids = [topology[left][right]["assertion"] for left, right in zip(path, path[1:])]
        new = [item for item in step_ids if item not in selected]
        if len(selected) + len(new) <= MAX_RELATED_ASSERTIONS:
            selected.extend(new)
    return tuple(selected)


def exact_anchor_ids(graph, task_text, *, eligible_node_ids):
    """Resolve an explicit, unique admitted task label; ambiguity yields no recall."""
    scope = set(eligible_node_ids)
    query = unicodedata.normalize("NFKC", task_text).casefold()
    matches = [(len(label), node.node_id) for node in graph.nodes
               if node.node_id in scope
               and len(label := unicodedata.normalize("NFKC", node.label).casefold().strip()) >= 3
               and label in query]
    if not matches:
        return ()
    max_len = max(length for length, _ in matches)
    ids = tuple(node for length, node in matches if length == max_len)
    return ids if len(ids) == 1 else ()
