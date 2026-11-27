import pygame
import torch

from src.Brain.FlyBrainSNN import FlyBrainSNN
from src.Brain.connectome_to_tensor import load_connectome_to_tensors
from src.Brain.game_wrapper import (
    BRAIN_STEPS_PER_FRAME,
    GameWrapperObject,
    gf_spikes_to_jump_distribution,
)
from src.Game.play import PygameView
from src.common.consts import trained_model_output_path, subnetwork_csv_path, model_beta_value
from src.scripts.input_output_ids_helper import get_output_ids, get_inupt_ids


def play():
    # Loading a trained brain
    W, M, input_idx, output_idx, N = load_connectome_to_tensors(
        subnetwork_csv_path,
        get_inupt_ids(),
        get_output_ids()
    )
    brain = FlyBrainSNN(W, M, input_idx, output_idx, beta=model_beta_value)
    checkpoint = torch.load(trained_model_output_path, map_location="cpu", weights_only=True)
    if "state_dict" in checkpoint:
        brain.load_state_dict(checkpoint["state_dict"])
    else:
        # Backward compatibility for the original plain state-dict checkpoint.
        brain.load_state_dict(checkpoint)
    brain.eval()  # Sets the module to evaluation mode

    game_wrapper = GameWrapperObject()
    game = game_wrapper.game
    brain_state = None
    view = PygameView()
    running = True

    try:
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_SPACE and not game.alive:
                        game_wrapper.reset()
                        brain_state = None
                elif event.type == pygame.VIDEORESIZE:
                    view._screen = pygame.display.set_mode((event.w, event.h), pygame.RESIZABLE)

            if game.alive:
                input_currents = game_wrapper.get_input_currents()
                with torch.no_grad():
                    total_gf_spikes, brain_state = brain(
                        input_currents, steps=BRAIN_STEPS_PER_FRAME, state=brain_state
                    )
                    jump_distribution = gf_spikes_to_jump_distribution(total_gf_spikes)
                    jump = bool(jump_distribution.sample().item())

                game_wrapper.step(jump)

            view.draw(game)
            view.tick()
    finally:
        view.close()


if __name__ == "__main__":
    play()
