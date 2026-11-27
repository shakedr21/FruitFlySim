import numpy as np
import pandas as pd
import polars as pl
import rustworkx as rx

from src.common.consts import (
    input_neuron_group_names as output_group_names,
    search_result_file_paths as input_file_paths,
    input_output_neuron_data_dir_path,
    csv_column_name,
    neurons_per_group,
    connectome_file,
    min_synapse_threshold,
)
from src.scripts.input_output_ids_helper import get_output_ids


def get_reachable_nodes_to_outputs(min_syn_threshold: int = min_synapse_threshold) -> set[int]:
    edges_df = pl.read_csv(
        connectome_file,
        columns=["pre_root_id", "post_root_id", "syn_count"],
        schema_overrides={
            "pre_root_id": pl.Int64,
            "post_root_id": pl.Int64,
            "syn_count": pl.Float64,
        },
    )
    edges_df = edges_df.filter(edges_df["syn_count"] > min_syn_threshold)

    sources = edges_df["pre_root_id"].to_numpy()
    targets = edges_df["post_root_id"].to_numpy()
    weights = edges_df["syn_count"].to_numpy()

    unique_nodes = np.unique(np.concatenate([sources, targets]))
    root_to_idx = {int(root_id): i for i, root_id in enumerate(unique_nodes)}

    G = rx.PyDiGraph()
    G.add_nodes_from(unique_nodes.tolist())
    mapped_sources = np.vectorize(root_to_idx.get)(sources)
    mapped_targets = np.vectorize(root_to_idx.get)(targets)
    mapped_edges = list(zip(mapped_sources, mapped_targets, weights))
    G.extend_from_weighted_edge_list(mapped_edges)

    out_ids = [int(x) for x in get_output_ids()]
    out_indices = set(root_to_idx[uid] for uid in out_ids if uid in root_to_idx)

    # Search backward from Giant Fiber outputs
    G.reverse()
    reachable_from_out = set()
    for o in out_indices:
        paths = rx.digraph_dijkstra_shortest_paths(G, source=o, weight_fn=lambda x: 1.0)
        reachable_from_out.update(paths.keys())

    return set(int(unique_nodes[idx]) for idx in reachable_from_out)


def extract_neuron_data(file_path: str, reachable_ids: set[int]) -> pd.DataFrame:
    df = pd.read_csv(file_path)
    df["root_id"] = df["root_id"].astype(np.int64)

    # Keep only excitatory (ACH) neurons that have downstream pathways to Giant Fiber outputs
    df = df[df.nt_type == "ACH"]
    df = df[df["root_id"].isin(reachable_ids)]

    return df[["root_id", "side", "output_synapses", "nt_type"]].copy()


def extract_ids_with_most_output_synapses(neuron_data: pd.DataFrame, count: int) -> list[int]:
    assert count > 0, "Illegal count!"
    sorted_neuron_data = neuron_data.sort_values(by="output_synapses", ascending=False)
    return [int(x) for x in sorted_neuron_data.iloc[:count]["root_id"]]


def distribute_neurons_fairly(
    input_file_paths: list[str],
    output_group_count: int,
    neurons_per_group: int,
    reachable_ids: set[int],
) -> list[list[int]]:
    total_needed = output_group_count * neurons_per_group
    neurons_per_input_file = total_needed // len(input_file_paths)

    output_groups = [[0] * neurons_per_group for _ in range(output_group_count)]

    # Collect extracted IDs from each hemisphere file
    all_extracted = [
        extract_ids_with_most_output_synapses(
            extract_neuron_data(fp, reachable_ids),
            min(neurons_per_input_file, len(extract_neuron_data(fp, reachable_ids))),
        )
        for fp in input_file_paths
    ]

    # If an input file has slightly fewer than neurons_per_input_file, top up from the other file
    for file_idx, input_file in enumerate(input_file_paths):
        needed = neurons_per_input_file - len(all_extracted[file_idx])
        if needed > 0:
            other_idx = 1 - file_idx
            other_data = extract_neuron_data(input_file_paths[other_idx], reachable_ids)
            extra = extract_ids_with_most_output_synapses(other_data, len(all_extracted[other_idx]) + needed)
            all_extracted[file_idx].extend(extra[len(all_extracted[other_idx]):])

    for input_file_idx in range(len(input_file_paths)):
        extracted_neuron_ids = all_extracted[input_file_idx]
        for idx in range(neurons_per_input_file):
            group_index = idx % output_group_count
            neuron_index = input_file_idx + (idx // output_group_count) * len(input_file_paths)
            output_groups[group_index][neuron_index] = extracted_neuron_ids[idx]

    return output_groups


def save_output_group_to_csv(output_group: list[int], output_file_path: str) -> None:
    df = pd.DataFrame(output_group, columns=[csv_column_name])
    df[csv_column_name] = df[csv_column_name].astype(np.int64)
    df.to_csv(output_file_path, index=False)


if __name__ == "__main__":
    reachable_ids = get_reachable_nodes_to_outputs(min_synapse_threshold)
    output_groups = distribute_neurons_fairly(
        input_file_paths,
        len(output_group_names),
        neurons_per_group,
        reachable_ids,
    )
    assert len(output_group_names) == len(output_groups)

    for group_id in range(len(output_groups)):
        save_output_group_to_csv(
            output_groups[group_id],
            f"{input_output_neuron_data_dir_path}/{output_group_names[group_id]}.csv",
        )
