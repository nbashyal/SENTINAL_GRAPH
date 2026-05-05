"""NetworkX graph helpers for SENTINEL-GRAPH."""

from __future__ import annotations

from typing import Iterable

import networkx as nx

from .schemas import Claim, ClaimDisposition, Episode, Evidence


DEFAULT_AGENTS = [
    "orchestrator",
    "retriever",
    "extractor",
    "synthesizer",
    "critic",
]


def create_agent_graph(agents: list[str] | None = None, episode_id: str | None = None) -> nx.DiGraph:
    graph = nx.DiGraph(graph_type="agent_communication", episode_id=episode_id)
    agent_names = agents or DEFAULT_AGENTS
    for name in agent_names:
        add_agent_node(graph, name)
    for source in agent_names:
        for target in agent_names:
            if source != target:
                graph.add_edge(
                    source,
                    target,
                    edge_type="communication",
                    weight=1.0,
                    status="active",
                )
    return graph


def create_claim_graph(episode: Episode | None = None) -> nx.DiGraph:
    graph = nx.DiGraph(graph_type="claim_memory")
    if episode is not None:
        graph.graph["episode_id"] = episode.episode_id
        graph.graph["dataset_source"] = episode.dataset_source.value
    return graph


def add_agent_node(
    graph: nx.DiGraph,
    agent_id: str,
    influence: float = 1.0,
    role: str | None = None,
) -> nx.DiGraph:
    graph.add_node(
        agent_id,
        node_type="agent",
        agent_id=agent_id,
        label=agent_id,
        influence=float(influence),
        role=role,
    )
    return graph


def add_claim_node(graph: nx.DiGraph, claim: Claim, episode: Episode | None = None) -> nx.DiGraph:
    graph.add_node(
        claim.claim_id,
        node_type="claim",
        claim_id=claim.claim_id,
        label=claim.claim_id,
        text=claim.text,
        support_score=float(claim.support_score),
        disposition=claim.disposition.value,
        dataset_source=episode.dataset_source.value if episode is not None else None,
        episode_id=episode.episode_id if episode is not None else None,
    )
    return graph


def add_evidence_node(graph: nx.DiGraph, evidence: Evidence, episode: Episode | None = None) -> nx.DiGraph:
    graph.add_node(
        evidence.evidence_id,
        node_type="evidence",
        evidence_id=evidence.evidence_id,
        label=evidence.evidence_id,
        text=evidence.text,
        relation=evidence.relation,
        dataset_source=evidence.dataset_source.value,
        episode_id=episode.episode_id if episode is not None else None,
    )
    return graph


def add_typed_edge(
    graph: nx.DiGraph,
    source: str,
    target: str,
    edge_type: str,
    weight: float = 1.0,
    status: str = "active",
) -> nx.DiGraph:
    graph.add_edge(
        source,
        target,
        edge_type=edge_type,
        weight=float(weight),
        status=status,
    )
    return graph


def add_proposed_by_edge(graph: nx.DiGraph, agent_id: str, claim_id: str, weight: float = 1.0) -> nx.DiGraph:
    return add_typed_edge(graph, agent_id, claim_id, edge_type="proposed_by", weight=weight)


def add_supports_edge(graph: nx.DiGraph, evidence_id: str, claim_id: str, weight: float = 1.0) -> nx.DiGraph:
    return add_typed_edge(graph, evidence_id, claim_id, edge_type="supports", weight=weight)


def add_contradicts_edge(graph: nx.DiGraph, evidence_id: str, claim_id: str, weight: float = 1.0) -> nx.DiGraph:
    return add_typed_edge(graph, evidence_id, claim_id, edge_type="contradicts", weight=weight)


def add_critic_flags_edge(graph: nx.DiGraph, agent_id: str, claim_id: str, weight: float = 1.0) -> nx.DiGraph:
    return add_typed_edge(graph, agent_id, claim_id, edge_type="critic_flags", weight=weight)


def build_claim_graph_from_episode(
    episode: Episode,
    proposing_agent: str = "extractor",
    critic_agent: str = "critic",
) -> nx.DiGraph:
    graph = create_claim_graph(episode)
    add_agent_node(graph, proposing_agent, role=proposing_agent)
    add_agent_node(graph, critic_agent, role=critic_agent)

    evidence_by_id = {evidence.evidence_id: evidence for evidence in episode.evidence_nodes}
    for claim in episode.claim_nodes:
        add_claim_node(graph, claim, episode)
        add_proposed_by_edge(graph, proposing_agent, claim.claim_id)
        if claim.disposition == ClaimDisposition.DISPUTED:
            add_critic_flags_edge(graph, critic_agent, claim.claim_id)
        for evidence_id in claim.evidence_ids:
            evidence = evidence_by_id[evidence_id]
            add_evidence_node(graph, evidence, episode)
            if evidence.relation == "contradicts":
                add_contradicts_edge(graph, evidence.evidence_id, claim.claim_id)
            else:
                add_supports_edge(graph, evidence.evidence_id, claim.claim_id)
    return graph


def add_claim_with_evidence(
    graph: nx.DiGraph,
    claim_id: str,
    claim_text: str,
    evidence_id: str,
    evidence_text: str,
    agent_id: str = "extractor",
) -> nx.DiGraph:
    add_agent_node(graph, agent_id)
    graph.add_node(claim_id, node_type="claim", claim_id=claim_id, label=claim_id, text=claim_text)
    graph.add_node(
        evidence_id,
        node_type="evidence",
        evidence_id=evidence_id,
        label=evidence_id,
        text=evidence_text,
        relation="supports",
    )
    add_proposed_by_edge(graph, agent_id, claim_id)
    add_supports_edge(graph, evidence_id, claim_id)
    return graph


def update_agent_edge(
    graph: nx.DiGraph,
    source_agent: str,
    target_agent: str,
    weight: float | None = None,
    delta: float | None = None,
    status: str | None = None,
) -> dict:
    if not graph.has_edge(source_agent, target_agent):
        raise ValueError(f"Missing agent edge: {source_agent} -> {target_agent}")

    edge = graph[source_agent][target_agent]
    current_weight = float(edge.get("weight", 0.0))
    if weight is not None and delta is not None:
        raise ValueError("Provide either weight or delta, not both")
    if weight is not None:
        current_weight = float(weight)
    elif delta is not None:
        current_weight = current_weight + float(delta)
    edge["weight"] = max(0.0, current_weight)
    if status is not None:
        edge["status"] = status
    return edge


def compute_outgoing_influence(graph: nx.DiGraph, agent_id: str) -> float:
    return float(
        sum(float(attributes.get("weight", 0.0)) for _, _, attributes in graph.out_edges(agent_id, data=True))
    )


def compute_connected_components(graph: nx.DiGraph) -> list[set[str]]:
    return [set(component) for component in nx.weakly_connected_components(graph)]


def _trusted_core_nodes(graph: nx.DiGraph, support_threshold: float = 0.7) -> set[str]:
    trusted_nodes: set[str] = set()

    for node_id, attributes in graph.nodes(data=True):
        node_type = attributes.get("node_type")
        if node_type == "agent" and float(attributes.get("influence", 0.0)) > 0.0:
            trusted_nodes.add(node_id)
        if node_type == "claim":
            if (
                float(attributes.get("support_score", 0.0)) >= support_threshold
                and attributes.get("disposition") != ClaimDisposition.DISPUTED.value
            ):
                trusted_nodes.add(node_id)

    for source, target, attributes in graph.edges(data=True):
        if attributes.get("edge_type") == "supports" and target in trusted_nodes:
            trusted_nodes.add(source)

    return trusted_nodes


def _build_weighted_laplacian(graph: nx.Graph) -> list[list[float]]:
    nodes = list(graph.nodes())
    index_by_node = {node_id: index for index, node_id in enumerate(nodes)}
    size = len(nodes)
    laplacian = [[0.0 for _ in range(size)] for _ in range(size)]

    for source, target, attributes in graph.edges(data=True):
        weight = float(attributes.get("weight", 1.0))
        source_index = index_by_node[source]
        target_index = index_by_node[target]
        laplacian[source_index][source_index] += weight
        laplacian[target_index][target_index] += weight
        laplacian[source_index][target_index] -= weight
        laplacian[target_index][source_index] -= weight

    return laplacian


def _jacobi_eigenvalues(matrix: list[list[float]], tolerance: float = 1e-10, max_iterations: int = 100) -> list[float]:
    size = len(matrix)
    working = [row[:] for row in matrix]

    for _ in range(max_iterations):
        max_value = 0.0
        pivot_row = 0
        pivot_col = 1 if size > 1 else 0

        for row_index in range(size):
            for col_index in range(row_index + 1, size):
                value = abs(working[row_index][col_index])
                if value > max_value:
                    max_value = value
                    pivot_row = row_index
                    pivot_col = col_index

        if max_value < tolerance:
            break

        if working[pivot_row][pivot_row] == working[pivot_col][pivot_col]:
            angle = 0.7853981633974483
        else:
            angle = 0.5 * __import__("math").atan2(
                2.0 * working[pivot_row][pivot_col],
                working[pivot_col][pivot_col] - working[pivot_row][pivot_row],
            )

        cosine = __import__("math").cos(angle)
        sine = __import__("math").sin(angle)

        for index in range(size):
            if index not in {pivot_row, pivot_col}:
                row_value = working[index][pivot_row]
                col_value = working[index][pivot_col]
                working[index][pivot_row] = cosine * row_value - sine * col_value
                working[pivot_row][index] = working[index][pivot_row]
                working[index][pivot_col] = sine * row_value + cosine * col_value
                working[pivot_col][index] = working[index][pivot_col]

        pivot_row_value = working[pivot_row][pivot_row]
        pivot_col_value = working[pivot_col][pivot_col]
        pivot_cross_value = working[pivot_row][pivot_col]

        working[pivot_row][pivot_row] = (
            cosine * cosine * pivot_row_value
            - 2.0 * sine * cosine * pivot_cross_value
            + sine * sine * pivot_col_value
        )
        working[pivot_col][pivot_col] = (
            sine * sine * pivot_row_value
            + 2.0 * sine * cosine * pivot_cross_value
            + cosine * cosine * pivot_col_value
        )
        working[pivot_row][pivot_col] = 0.0
        working[pivot_col][pivot_row] = 0.0

    return sorted(working[index][index] for index in range(size))


def compute_trusted_core_lambda2(graph: nx.DiGraph, support_threshold: float = 0.7) -> float:
    trusted_nodes = _trusted_core_nodes(graph, support_threshold=support_threshold)
    if len(trusted_nodes) < 2:
        return 0.0

    trusted_subgraph = graph.subgraph(trusted_nodes).copy()
    undirected = nx.Graph()
    undirected.add_nodes_from(trusted_subgraph.nodes(data=True))
    for source, target, attributes in trusted_subgraph.edges(data=True):
        if undirected.has_edge(source, target):
            undirected[source][target]["weight"] += float(attributes.get("weight", 1.0))
        else:
            undirected.add_edge(source, target, weight=float(attributes.get("weight", 1.0)))

    if undirected.number_of_nodes() < 2 or undirected.number_of_edges() == 0:
        return 0.0
    if not nx.is_connected(undirected):
        return 0.0

    eigenvalues = _jacobi_eigenvalues(_build_weighted_laplacian(undirected))
    if len(eigenvalues) < 2:
        return 0.0
    return float(max(0.0, eigenvalues[1]))


def iter_edge_types(graph: nx.DiGraph, edge_type: str) -> Iterable[tuple[str, str, dict]]:
    for source, target, attributes in graph.edges(data=True):
        if attributes.get("edge_type") == edge_type:
            yield source, target, attributes
