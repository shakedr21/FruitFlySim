import time
import numpy as np
import polars as pl
import rustworkx as rx

from src.common.consts import connectome_file, subnetwork_csv_path, min_synapse_threshold
from src.scripts.input_output_ids_helper import get_inupt_ids, get_output_ids


def extract_subnetwork(
    connections_file: str,
    input_ids: list[int],
    output_ids: list[int],
    min_syn_count: int = min_synapse_threshold,
) -> pl.DataFrame:
    """
    Reads the FlyWire connection list, builds a directed graph, and extracts
    the subnetwork containing ALL shortest pathways between each input and output neuron.
    """
    print("1. Loading edge list into memory (Polars)...")
    start_time = time.time()

    edges_df = pl.read_csv(
        connections_file,
        columns=["pre_root_id", "post_root_id", "syn_count"],
        schema_overrides={
            "pre_root_id": pl.Int64,
            "post_root_id": pl.Int64,
            "syn_count": pl.Float64,
        },
    )
    edges_df = edges_df.filter(edges_df["syn_count"] > min_syn_count)

    print(f"   Loaded {len(edges_df)} edges in {time.time() - start_time:.2f} seconds.")

    print("\n2. Preparing node mapping (64-bit Root ID -> Sequential Integer)...")
    sources = edges_df["pre_root_id"].to_numpy()
    targets = edges_df["post_root_id"].to_numpy()
    weights = edges_df["syn_count"].to_numpy()

    unique_nodes = np.unique(np.concatenate([sources, targets]))
    root_to_idx = {int(root_id): i for i, root_id in enumerate(unique_nodes)}

    print("\n3. Building the Rustworkx Directed Graph...")
    start_time = time.time()
    G = rx.PyDiGraph()
    G.add_nodes_from(unique_nodes.tolist())

    mapped_sources = np.vectorize(root_to_idx.get)(sources)
    mapped_targets = np.vectorize(root_to_idx.get)(targets)
    mapped_edges = list(zip(mapped_sources, mapped_targets, weights))

    G.extend_from_weighted_edge_list(mapped_edges)
    print(f"   Graph built in {time.time() - start_time:.2f} seconds.")
    print(f"   Total Nodes: {G.num_nodes()} | Total Edges: {G.num_edges()}")

    print("\n4. Tracing ALL shortest pathways between all Input and Output pairs...")
    input_indices = [root_to_idx[int(uid)] for uid in input_ids if int(uid) in root_to_idx]
    output_indices = [root_to_idx[int(uid)] for uid in output_ids if int(uid) in root_to_idx]

    if not input_indices or not output_indices:
        raise ValueError("Missing input or output IDs in the graph! Check your ID lists.")

    subgraph_nodes = set(input_indices).union(set(output_indices))

    for source_idx in input_indices:
        for target_idx in output_indices:
            all_paths = rx.digraph_all_shortest_paths(
                G,
                source=source_idx,
                target=target_idx,
                weight_fn=lambda x: 1.0,
            )
            for path in all_paths:
                subgraph_nodes.update(path)

    print(f"   Subnetwork identified with {len(subgraph_nodes)} nodes.")

    print("\n5. Extracting final edge list...")
    sub_G = G.subgraph(list(subgraph_nodes))

    final_edge_list = []
    for edge in sub_G.edge_list():
        source_idx, target_idx = edge
        weight = sub_G.get_edge_data(source_idx, target_idx)

        final_edge_list.append({
            "pre_id": int(sub_G[source_idx]),
            "post_id": int(sub_G[target_idx]),
            "weight": float(weight),
        })

    final_df = pl.DataFrame(
        final_edge_list,
        schema={"pre_id": pl.Int64, "post_id": pl.Int64, "weight": pl.Float64},
    )
    print(f"Extraction Complete! Subnetwork has {sub_G.num_nodes()} nodes and {len(final_edge_list)} edges.")
    return final_df


if __name__ == "__main__":
    input_ids = get_inupt_ids()
    output_ids = get_output_ids()

    final_subnetwork_df = extract_subnetwork(
        connections_file=connectome_file,
        input_ids=input_ids,
        output_ids=output_ids,
        min_syn_count=min_synapse_threshold,
    )

    final_subnetwork_df.write_csv(subnetwork_csv_path)
    print(final_subnetwork_df.head())
