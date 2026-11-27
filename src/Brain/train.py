import os
import numpy as np
import torch
import torch.optim as optim
from torch.utils.checkpoint import checkpoint

from src.common.consts import (
    subnetwork_csv_path,
    trained_model_output_path,
    model_beta_value,
    reward_discount_factor,
)
from src.scripts.input_output_ids_helper import get_inupt_ids, get_output_ids

from src.Brain.FlyBrainSNN import FlyBrainSNN
from src.Brain.game_wrapper import (
    SynchronizedBatchedGames,
    BRAIN_STEPS_PER_FRAME,
    encode_distances_to_current,
    gf_spikes_to_jump_distribution,
    neutral_jump_probability,
    neutral_accepted_flaps_per_frame,
)
from src.Brain.connectome_to_tensor import load_connectome_to_tensors

if __name__ == "__main__":
    # Safety mechanism: ensure an existing model on disk is not accidentally overwritten
    if os.path.exists(trained_model_output_path):
        raise FileExistsError(
            f"Trained model already exists at '{trained_model_output_path}'. "
            "Aborting training to avoid overwriting the existing model. "
            "Please back up, rename, or remove the file before starting a new training run."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load data and instantiate model
    W, M, input_idx, output_idx, N = load_connectome_to_tensors(
        subnetwork_csv_path,
        get_inupt_ids(),
        get_output_ids(),
    )
    print(f"Loaded Fly Brain SNN: {N} neurons, {len(input_idx)} inputs, {len(output_idx)} outputs.")
    baseline_jump_rate = neutral_jump_probability()
    print(
        f"Neutral-altitude baseline: {baseline_jump_rate:.3f} sampled jumps/frame, "
        f"{neutral_accepted_flaps_per_frame():.3f} cooldown-accepted flaps/frame."
    )

    batch_size = 16
    steps_per_frame = BRAIN_STEPS_PER_FRAME
    max_steps_per_episode = 3000
    backprop_chunk_size = 25
    env = SynchronizedBatchedGames(batch_size=batch_size)

    brain = FlyBrainSNN(W, M, input_idx, output_idx, beta=model_beta_value).to(device)
    optimizer = optim.Adam(brain.parameters(), lr=1e-3)
    max_grad_norm = 1.0

    # 2. Vectorized Training Loop
    best_checkpoint_key = (-float("inf"), -float("inf"))
    num_episodes = 5000

    for episode in range(num_episodes):
        states = env.reset()
        all_dead = False
        brain_state = None

        batch_input_currents = []
        batch_rewards = []
        batch_masks = []
        batch_decision_masks = []
        batch_action_probs = []
        batch_actions = []
        batch_gf_spikes = []

        step_count = 0
        while not all_dead and step_count < max_steps_per_episode:
            step_count += 1
            active_mask = torch.tensor(env.active, dtype=torch.bool)
            batch_masks.append(active_mask)
            decision_mask = torch.tensor(env.jump_ready, dtype=torch.bool)
            batch_decision_masks.append(decision_mask)

            input_currents = encode_distances_to_current(states).to(device)
            batch_input_currents.append(input_currents.cpu())

            # Collect trajectories without retaining the recurrent autograd graph.
            with torch.no_grad():
                total_gf_spikes, brain_state = brain(
                    input_currents, steps=steps_per_frame, state=brain_state
                )
                dist = gf_spikes_to_jump_distribution(total_gf_spikes, steps_per_frame)
                actions = dist.sample()

            batch_action_probs.append(dist.probs.cpu())
            batch_actions.append(actions.cpu())
            batch_gf_spikes.append(total_gf_spikes.cpu())

            states, rewards, all_dead = env.step(actions.cpu().numpy().astype(int))
            batch_rewards.append(rewards)

        # --- BATCHED REINFORCE UPDATE ---
        masks_tensor = torch.stack(batch_masks)  # Shape: [T, B]
        decision_masks_tensor = torch.stack(batch_decision_masks)
        actions_tensor = torch.stack(batch_actions)
        rewards_matrix = np.array(batch_rewards)  # Shape: [T, B]

        discounted_returns = np.zeros_like(rewards_matrix)
        R = np.zeros(batch_size)
        gamma = reward_discount_factor

        for t in reversed(range(len(batch_rewards))):
            R = rewards_matrix[t] + gamma * R
            discounted_returns[t] = R

        returns_tensor = torch.tensor(discounted_returns, dtype=torch.float32)

        # Normalize returns across active steps only
        active_returns = returns_tensor[masks_tensor]
        if active_returns.numel() > 1:
            mean = active_returns.mean()
            std = active_returns.std()
            normalized_returns = (returns_tensor - mean) / (std + 1e-8)
        else:
            normalized_returns = returns_tensor

        valid_decisions = max(float(decision_masks_tensor.sum().item()), 1.0)

        # Replay the trajectory with checkpointed chunks. Checkpointing discards
        # chunk activations and recomputes them during backward, preserving the
        # full recurrent gradient while bounding peak memory by chunk size.
        brain_state = None
        optimizer.zero_grad()
        recurrent_spikes = torch.zeros(batch_size, brain.N, device=device)
        recurrent_membrane = torch.zeros(batch_size, brain.N, device=device)
        log_prob_chunks = []

        def replay_chunk(input_chunk, action_chunk, spikes, membrane):
            state = (spikes, membrane)
            chunk_log_probs = []
            for frame_inputs, frame_actions in zip(input_chunk, action_chunk):
                total_spikes, state = brain(
                    frame_inputs, steps=steps_per_frame, state=state
                )
                distribution = gf_spikes_to_jump_distribution(
                    total_spikes, steps_per_frame
                )
                chunk_log_probs.append(distribution.log_prob(frame_actions))
            return torch.stack(chunk_log_probs), state[0], state[1]

        for chunk_start in range(0, step_count, backprop_chunk_size):
            chunk_end = min(chunk_start + backprop_chunk_size, step_count)
            input_chunk = torch.stack(batch_input_currents[chunk_start:chunk_end]).to(device)
            action_chunk = actions_tensor[chunk_start:chunk_end].to(device)
            chunk_log_probs, recurrent_spikes, recurrent_membrane = checkpoint(
                replay_chunk,
                input_chunk,
                action_chunk,
                recurrent_spikes,
                recurrent_membrane,
                use_reentrant=False,
            )
            log_prob_chunks.append(chunk_log_probs)

        log_probs_tensor = torch.cat(log_prob_chunks, dim=0)
        normalized_returns = normalized_returns.to(device)
        decision_masks_device = decision_masks_tensor.to(device).float()
        policy_loss = (
            -(log_probs_tensor * normalized_returns * decision_masks_device).sum()
            / valid_decisions
        )

        policy_loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(brain.parameters(), max_grad_norm)
        optimizer.step()

        # Metrics for this episode
        batch_returns = rewards_matrix.sum(axis=0)
        avg_return = float(batch_returns.mean())
        max_return = float(batch_returns.max())
        pipe_scores = env.scores
        avg_pipes = float(np.mean(pipe_scores))
        max_pipes = max(pipe_scores)
        action_probs_tensor = torch.stack(batch_action_probs)
        gf_spikes_tensor = torch.stack(batch_gf_spikes)
        mean_jump_prob = float(action_probs_tensor[masks_tensor].mean().item())
        sampled_jump_rate = float(actions_tensor[masks_tensor].mean().item())
        decision_jump_rate = float(actions_tensor[decision_masks_tensor].mean().item())
        active_gf_spikes = gf_spikes_tensor[masks_tensor]
        mean_gf_spikes = float(active_gf_spikes.mean().item())
        min_gf_spikes = float(active_gf_spikes.min().item())
        median_gf_spikes = float(active_gf_spikes.median().item())
        max_gf_spikes = float(active_gf_spikes.max().item())

        print(
            f"Episode {episode:3d} | Steps: {step_count:3d} | "
            f"Return: avg={avg_return:5.2f}, max={max_return:5.1f} | "
            f"Pipes: avg={avg_pipes:4.2f}, max={max_pipes:2d} | "
            f"Jump p/action/effective={mean_jump_prob:.3f}/{sampled_jump_rate:.3f}/{decision_jump_rate:.3f} | "
            f"Loss={policy_loss.item():.4f}, grad={float(grad_norm):.3f} | "
            f"GF spikes/frame={mean_gf_spikes:.2f} "
            f"[min/med/max={min_gf_spikes:.0f}/{median_gf_spikes:.0f}/{max_gf_spikes:.0f}]"
        )

        # Pipe clears define the objective; return breaks ties between equal scores.
        checkpoint_key = (avg_pipes, avg_return)
        if checkpoint_key > best_checkpoint_key:
            best_checkpoint_key = checkpoint_key
            os.makedirs(os.path.dirname(trained_model_output_path), exist_ok=True)
            torch.save(
                {
                    "state_dict": brain.state_dict(),
                    "baseline_gf_spikes": mean_gf_spikes,
                },
                trained_model_output_path,
            )
            print(
                f"   -> New best checkpoint (avg pipes={avg_pipes:.2f}, "
                f"avg return={avg_return:.2f})! Brain saved to disk."
            )
