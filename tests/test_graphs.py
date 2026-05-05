import networkx as nx

from sentinel_graph.datasets import load_fixture_episodes
from sentinel_graph.graphs import (
    add_agent_node,
    add_claim_node,
    add_contradicts_edge,
    add_critic_flags_edge,
    add_evidence_node,
    add_proposed_by_edge,
    add_supports_edge,
    build_claim_graph_from_episode,
    compute_connected_components,
    compute_outgoing_influence,
    compute_trusted_core_lambda2,
    create_agent_graph,
    create_claim_graph,
    update_agent_edge,
)
from sentinel_graph.schemas import Claim, ClaimDisposition, DatasetSource, Episode, Evidence


def test_agent_graph_creation():
    agent_graph = create_agent_graph(episode_id="ep-graph")

    assert agent_graph.graph["graph_type"] == "agent_communication"
    assert agent_graph.graph["episode_id"] == "ep-graph"
    assert "orchestrator" in agent_graph.nodes
    assert agent_graph.nodes["critic"]["node_type"] == "agent"
    assert agent_graph["orchestrator"]["retriever"]["edge_type"] == "communication"
    assert agent_graph["orchestrator"]["retriever"]["weight"] == 1.0


def test_claim_graph_creation_from_episode():
    episode = load_fixture_episodes("scifact")[0]
    claim_graph = build_claim_graph_from_episode(episode)

    assert claim_graph.graph["graph_type"] == "claim_memory"
    assert claim_graph.graph["episode_id"] == episode.episode_id
    assert episode.claim_nodes[0].claim_id in claim_graph.nodes
    assert episode.evidence_nodes[0].evidence_id in claim_graph.nodes
    assert claim_graph["extractor"][episode.claim_nodes[0].claim_id]["edge_type"] == "proposed_by"
    assert claim_graph[episode.evidence_nodes[0].evidence_id][episode.claim_nodes[0].claim_id]["edge_type"] == "supports"


def test_claim_and_evidence_node_helpers_preserve_attributes():
    episode = load_fixture_episodes("scifact")[0]
    claim_graph = create_claim_graph(episode)
    add_claim_node(claim_graph, episode.claim_nodes[0], episode)
    add_evidence_node(claim_graph, episode.evidence_nodes[0], episode)

    claim_data = claim_graph.nodes[episode.claim_nodes[0].claim_id]
    evidence_data = claim_graph.nodes[episode.evidence_nodes[0].evidence_id]

    assert claim_data["support_score"] == 0.91
    assert claim_data["disposition"] == "supported"
    assert evidence_data["dataset_source"] == "scifact"
    assert evidence_data["relation"] == "supports"


def test_edge_helpers_add_proposed_supports_contradicts_and_critic_flags():
    claim_graph = create_claim_graph()
    add_agent_node(claim_graph, "critic")
    add_agent_node(claim_graph, "extractor")
    claim = Claim(
        claim_id="claim-1",
        text="Example claim",
        support_score=0.3,
        disposition=ClaimDisposition.DISPUTED,
    )
    evidence = Evidence(
        evidence_id="evidence-1",
        text="Counter evidence",
        dataset_source=DatasetSource.SCIFACT,
        relation="contradicts",
    )
    add_claim_node(claim_graph, claim)
    add_evidence_node(claim_graph, evidence)
    add_proposed_by_edge(claim_graph, "extractor", "claim-1")
    add_contradicts_edge(claim_graph, "evidence-1", "claim-1", weight=0.7)
    add_critic_flags_edge(claim_graph, "critic", "claim-1", weight=0.5)
    add_supports_edge(claim_graph, "evidence-1", "claim-1", weight=0.2)

    assert claim_graph["extractor"]["claim-1"]["edge_type"] == "proposed_by"
    assert claim_graph["evidence-1"]["claim-1"]["edge_type"] == "supports"
    assert claim_graph["evidence-1"]["claim-1"]["weight"] == 0.2
    assert claim_graph["critic"]["claim-1"]["edge_type"] == "critic_flags"
    assert claim_graph["critic"]["claim-1"]["weight"] == 0.5


def test_edge_weight_updates_and_outgoing_influence():
    agent_graph = create_agent_graph(agents=["a", "b", "c"])
    update_agent_edge(agent_graph, "a", "b", weight=2.5, status="boosted")
    update_agent_edge(agent_graph, "a", "c", delta=-0.25)

    assert agent_graph["a"]["b"]["weight"] == 2.5
    assert agent_graph["a"]["b"]["status"] == "boosted"
    assert agent_graph["a"]["c"]["weight"] == 0.75
    assert compute_outgoing_influence(agent_graph, "a") == 3.25


def test_connected_components_for_claim_graph():
    claim_graph = nx.DiGraph(graph_type="claim_memory")
    add_agent_node(claim_graph, "critic")
    add_claim_node(
        claim_graph,
        Claim(
            claim_id="claim-1",
            text="Claim one",
            support_score=0.9,
            disposition=ClaimDisposition.SUPPORTED,
        ),
    )
    add_evidence_node(
        claim_graph,
        Evidence(
            evidence_id="evidence-1",
            text="Evidence one",
            dataset_source=DatasetSource.SCIFACT,
        ),
    )
    add_supports_edge(claim_graph, "evidence-1", "claim-1")
    claim_graph.add_node("isolated-claim", node_type="claim")

    components = compute_connected_components(claim_graph)

    assert {"evidence-1", "claim-1"} in components
    assert {"isolated-claim"} in components
    assert {"critic"} in components


def test_trusted_core_lambda2_small_connected_and_disconnected_graphs():
    small_graph = nx.DiGraph(graph_type="claim_memory")
    add_claim_node(
        small_graph,
        Claim(
            claim_id="claim-small",
            text="Tiny graph claim",
            support_score=0.9,
            disposition=ClaimDisposition.SUPPORTED,
        ),
    )
    assert compute_trusted_core_lambda2(small_graph) == 0.0

    connected_graph = nx.DiGraph(graph_type="claim_memory")
    add_agent_node(connected_graph, "extractor")
    add_claim_node(
        connected_graph,
        Claim(
            claim_id="claim-connected",
            text="Connected claim",
            support_score=0.95,
            disposition=ClaimDisposition.SUPPORTED,
        ),
    )
    add_evidence_node(
        connected_graph,
        Evidence(
            evidence_id="evidence-connected",
            text="Connected evidence",
            dataset_source=DatasetSource.SCIFACT,
        ),
    )
    add_proposed_by_edge(connected_graph, "extractor", "claim-connected")
    add_supports_edge(connected_graph, "evidence-connected", "claim-connected")

    disconnected_graph = nx.DiGraph(graph_type="claim_memory")
    add_claim_node(
        disconnected_graph,
        Claim(
            claim_id="claim-a",
            text="Claim A",
            support_score=0.95,
            disposition=ClaimDisposition.SUPPORTED,
        ),
    )
    add_claim_node(
        disconnected_graph,
        Claim(
            claim_id="claim-b",
            text="Claim B",
            support_score=0.96,
            disposition=ClaimDisposition.SUPPORTED,
        ),
    )

    assert compute_trusted_core_lambda2(connected_graph) > 0.0
    assert compute_trusted_core_lambda2(disconnected_graph) == 0.0


def test_build_claim_graph_adds_critic_flag_for_disputed_episode():
    episode = load_fixture_episodes("pubmedqa")[1]
    claim_graph = build_claim_graph_from_episode(episode)
    claim_id = episode.claim_nodes[0].claim_id

    assert claim_graph.nodes[claim_id]["disposition"] == "disputed"
    assert claim_graph["critic"][claim_id]["edge_type"] == "critic_flags"
