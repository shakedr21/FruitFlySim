import numpy as np
import pandas as pd
import torch


def load_connectome_to_tensors(
    csv_path: str,
    input_root_ids: list[int],
    output_root_ids: list[int],
    gain: float = 2.0,
):
    df = pd.read_csv(csv_path)

    pre_ids = df["pre_id"].to_numpy(dtype=np.int64)
    post_ids = df["post_id"].to_numpy(dtype=np.int64)
    weights = df["weight"].to_numpy(dtype=np.float32)

    in_ids = [int(x) for x in input_root_ids]
    out_ids = [int(x) for x in output_root_ids]

    # 1. Collect all unique nodes in the subnetwork
    all_nodes = sorted(
        list(set(pre_ids).union(set(post_ids)).union(set(in_ids)).union(set(out_ids)))
    )
    node_to_idx = {node_id: i for i, node_id in enumerate(all_nodes)}
    N = len(all_nodes)

    # 2. Build initial weight matrix W and structural mask M
    W = np.zeros((N, N), dtype=np.float32)
    M = np.zeros((N, N), dtype=np.float32)

    max_weight = weights.max() if len(weights) > 0 else 1.0

    for u_id, v_id, w_val in zip(pre_ids, post_ids, weights):
        u = node_to_idx[int(u_id)]  # presynaptic
        v = node_to_idx[int(v_id)]  # postsynaptic
        w = float(w_val) / max_weight

        W[v, u] = w
        M[v, u] = 1.0

    # Scale initial weights so incoming synaptic drive can reach the LIF threshold across layers
    fan_in = W.sum(axis=1, keepdims=True)
    fan_in[fan_in == 0] = 1.0
    W_scaled = (W / fan_in) * gain

    # 3. Map input and output Root IDs to their subnetwork tensor indices
    input_indices = torch.tensor([node_to_idx[uid] for uid in in_ids if uid in node_to_idx], dtype=torch.long)
    output_indices = torch.tensor([node_to_idx[uid] for uid in out_ids if uid in node_to_idx], dtype=torch.long)

    return torch.tensor(W_scaled, dtype=torch.float32), torch.tensor(M, dtype=torch.float32), input_indices, output_indices, N
