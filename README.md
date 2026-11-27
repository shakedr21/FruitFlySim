# FruitFlySim
So a mapping of an entire fruit fly's brain was released, and I am naturally going to teach it to play video games.

## Theory
The FlyWire dataset contains all gathered information about the structure of a fruit fly's brain. This includes the physical locations of all ~140K neurons, the connection between them (~50M synapses) and their physical locations in the brain.
Each neuron receives electrochemical inputs from thousands of synaptic junctions, integrating electrical charge across its cell membrane and firing action potentials (spikes) when reaching an activation threshold.

The standard mathematical model for the simulation of natural neural networks is called LIF (leaky integrate-and-fire).
Each neuron is treated as an electrical machine, being charged by some of its neighbors until it reaches a voltage threshold and becomes "activated", sending an electric charge to its neighbors via its axons. Another mechanism that comes into play is leaking: each neuron "leaks" some of its voltage into its surroundings at any given moment. This mechanism competes with the charging mechanism, and could prevent a neuron from firing.

Each neuron can be characterised by a few parameters:
- The resting voltage
- The threshold voltage
- The leaking rate
- The reset voltage
- The weights of its inputs (physically related to the strength of a chemical process).

Another parameter we can add to make it more physically accurate would be the activation delay due to the distance between two neighboring neurons.
The physical locations can be used to calculate the length of the axons. Divide this length by the average speed of a mechanical signal in the brain of a fruit fly (between 0.1-1 m/s) to estimate the activation delay.

### How to wire the fly's brain
A fly's brain is a complex system with many inputs and outputs.
However, many relevant areas of it have already been mapped. For instance, it is known which input neurons act as photoreceptors, and each of their affect on the image seen by either of the fly's eyes (giving us ~800 pixels per eye to work with). It is also known which output neurons are related to movement, and more specifically which groups of neurons light up when the fly wants to move in any particular direction.

While it is possible to use this information alone to train the fly, the feature extraction alone will take more computing resources than I have, so instead I am going to extract and parse some of the input from the game myself before feeding it to the fly.

I had several options to choose from regarding where to wire the inputs. I could use a combination of the fly's already calibrated areas of the brain for threat avoidance (Optical Glomeruli) and target navigation (Central Complex). However, those areas are mainly suited to physical aspects of the fly's movement and vision: they receive their input coded in a very specific way (the Central Complex's neurons are arranged in highly specific rings and columns), and their effect is mainly instinctual, 3-dimensional movements.
Another option is to use an area of the fly's brain suitable for reinforcement learning: the Mushroom body. Its entire purpose is to connect arbitrary input forms learned throughout the fly's life to Dopamine receptors. In other words - I could map any input I want into specific neurons in the Mushroom body of the fly, and the fly will be able to learn to read them and respond to them.

The MB is fed input from an area of the brain called the Calyx, divided into the Main Calyx which handles smell input and the Accessory Calyx which handles visual and thermal inputs. To feed it, I must wire my input into Visual Projection Neurons that terminate in the Accessory Calyx.

To feed the input into the fly's brain, I chose to divide it into several scalar fields: the distance from the floor, distances in the Y axis from the floor, ceiling and next pipe opening, and the distance in the X axis from the next pipe.
Transmitting a scalar field into a neuron, a simple on-off toggle, can be done by controlling its frequency (physically can be done by controlling the current feeding it). However, querying the firing frequency of a single neuron is a process that takes time, meaning it cannot be used reliably for high speed decisions such as obstacle avoidance. To get around this issue, the brain uses a method called Gaussian Current Injecting: instead of relying on one singular neuron, the brain divides the spectrum of possible scalar values into several, each responsible for a specific range. The closer the input is to the center of one of those ranges, the more current is injected into the neuron representing it. The difference with this method over the use of a singular neuron comes down to the average time it takes to observe a change in input - it is much faster and easier to detect a change over many neurons. It is also much more resilient to noise.

The output neurons for the sake of this POC will be the Giant Fiber neurons - a pair of neurons responsible for sudden jump responses.

### How to actually train a fly
Since the total number of weights is ~50M, I will first have to shrink the network a bit before being able to train it.
To do so whilst preserving the structure of the brain, I will have to create a structural sub-network: starting from the input neurons of interest, I will traverse the graph and seek all of the output neurons of interest that can be reached in under K steps. Only the neurons that are in one of the short paths between an input neuron of interest to an output neuron of interest will be present in the sub-network.
If the resulting sub-network is still too large, I could filter based on the number of synapses present in each connection.

I chose to allocate 20 neurons per input scalar (80 in total across the 4 game variables), connecting into the Calyx, and filter out any synaptic connections with less than 12 physical synapses.


# Practice
## Finding the actual input and output neurons
Finding the input and output neurons is easy using the FlyWire codex.
The two output neurons can be found using the query `cell_type == Giant_Fiber`.
The input neurons are a little more complicated. Due to a limitation for 100 results, I used a separate query for the left and right hemispheres: `output_neuropils {contains} CA {and} super_class == visual_projection {and} side ==  right` (replace `right` with `left` for the second hemisphere).
The downloaded CSVs of the search results are stored in [data/search_results_output_neuropils_contains_CA_and_super_class_visual_projection_and_side_left.csv] and [data/search_results_output_neuropils_contains_CA_and_super_class_visual_projection_and_side_right.csv].

The next step is to use a python script to filter for downstream-connected excitatory (acetylcholine / ACH) neurons, sort by the number of output synapses, and choose 40 neurons from each hemisphere (80 in total). These 80 visual projection neurons are evenly distributed across the 4 game input variables (20 neurons per variable). The script can be found in [src/scripts/select_input_neurons.py].
The output neuron groups are stored in [data/input_output_neurons/].

## Creating the structural sub-network
To extract the subnetwork connecting our 80 Calyx inputs to the 2 Giant Fiber outputs, we build a directed graph from the Princeton connectome (`connections_princeton.csv`), filtering for strong connections with synaptic count $> 12$.

### The Path-Length Challenge: K-hop Intersections vs. Shortest Paths
A naive approach is to compute the intersection of a forward $K$-hop Dijkstra search from the inputs and a backward search (forward Dijkstra on the reversed graph) from the Giant Fibers:
$$V_{\text{sub}} = \{ v \mid \text{dist}(\text{in}, v) \le K \} \cap \{ v \mid \text{dist}(v, \text{out}) \le K \}$$
However, this imposes a strict condition: every included neuron must be within $K$ hops of **both** endpoints simultaneously. On a path of length $L \le 2K$ (for instance, $L = 5$ with $K = 3$), a neuron at step 1 is only 1 hop from the input, but 4 hops from the output ($4 > 3$), causing it to be dropped and fracturing the pathway.

Why not simply keep all paths of total length $\le 6$ ($\text{dist}(\text{in}, v) + \text{dist}(v, \text{out}) \le 6$)?
Analyzing the connectome graph reveals that shortest paths between the Calyx inputs and Giant Fibers span between 2 and 6 hops:
- Length 2: 4 pairs
- Length 3: 39 pairs
- Length 4: 78 pairs
- Length 5: 28 pairs
- Length 6: 11 pairs

Due to the dense recurrent connectivity and branching factor of the neuropils, keeping all neurons on paths of total length $\le L$ scales exponentially:
- $L \le 3$: 272 nodes, 1,435 edges
- $L \le 4$: 2,254 nodes, 30,004 edges
- $L \le 5$: 8,793 nodes, 145,261 edges
- $L \le 6$: 25,891 nodes, 343,980 edges

Retaining all paths of length $\le 6$ yields ~26,000 neurons and over 340,000 synapses, creating excessive memory overhead and slowing down recurrent simulation.

Instead, we trace **all shortest pathways** between each of the 160 input-output pairs using `rx.digraph_all_shortest_paths` in [src/scripts/create_subnetwork.py]. This captures all optimal parallel signaling pathways without combinatorial explosion, yielding a clean subnetwork of **~1,091 neurons and ~8,652 synapses**.
The resulting edge list is stored in [data/flappy_bird_subnetwork.csv].

### Trade-offs: What "All Shortest Paths" Preserves vs. What It Loses
Extracting the subnetwork via all shortest paths introduces important biological and computational trade-offs:

1. **Internal Feedback Loops ARE Preserved:**
   Because we extract the **induced subgraph** (`G.subgraph(list(subgraph_nodes))`), the resulting subnetwork is **not** a feedforward DAG. Every directed edge in the connectome that connects two selected neurons is preserved. In fact, out of the 1,091 neurons, **1,032 belong to a single giant strongly connected component (SCC)** containing **669 reciprocal synaptic pairs ($u \rightleftarrows v$)**. Multi-step recurrent loops and reverberating circuits within this core population are fully retained.

2. **What Is Lost: Pure Feedback Interneurons & Delayed Pathways:**
   - **Pure Feedback Interneurons:** Local interneurons (such as the APL inhibitory neuron in the Mushroom Body) receive signals from downstream layers and project strictly backward or laterally. Because they do not form direct downstream links toward the Giant Fibers, they do not lie on shortest paths and are excluded.
   - **Alternative Delayed Routes:** In insect vision, motion detection circuits (e.g. T4/T5 neurons) rely on correlating an immediate signal with a **delayed signal from a parallel, slower pathway**. Shortest-path filtering selects only the fastest route, discarding multi-hop delay lines.

3. **The Subnetwork Explosion Trade-Off:**
   If we attempt to capture delayed pathways by allowing a slack $\Delta$ on path length ($\text{path length} \le \text{shortest path} + \Delta$):
   - **$\Delta = 0$ (All Shortest Paths):** 1,091 nodes, 8,652 edges
   - **$\Delta = 1$ extra hop:** 6,945 nodes, 98,905 edges ($6.4\times$ nodes, $>11\times$ edges)
   - **$\Delta = 2$ extra hops:** 17,412 nodes, 231,040 edges
   - **All paths $\le 6$ hops:** 25,891 nodes, 343,980 edges

   Adding even 1 hop of slack expands the network to ~7,000 neurons, making recurrent simulation and backpropagation through time (BPTT) significantly slower and prone to vanishing or exploding surrogate gradients. Sticking to the 1,091-neuron core strikes the best balance between computational speed, trainable stability, and rich internal recurrent dynamics.

## Mapping neural output to jumps
The naive solution would be to map any firing of either of the two GF neurons to a jump in the game. However, this does not translate well to machine learning because of two reasons:
- The gradient of the step function $P_\text{jump} = \mathbb{I}(\#\text{GF firings} > 0)$ is globally 0. This makes it difficult to train using backpropagation.
- The GF neurons are difficult to trigger naturally, meaning in early stages of the training the bird will rarely jump before crashing into the floor.

Both reasons make the training inefficient. Training and playback now use the same `GameWrapperObject` environment and the same spike-to-Bernoulli jump policy. The policy maps aggregated Giant Fiber (GF) spike counts linearly to jump probabilities, with a mean rate calibrated from the game's movement rules. Playback samples actions from this distribution on every frame, just like training. Training episodes run for up to 3,000 frames so a bird can encounter several pipes. Rollouts are collected without autograd graphs, then replayed in checkpointed 25-frame chunks for the policy update; this recomputes activations during backward to reduce peak memory while retaining gradients through the full recurrent sequence. Training rewards survival and opening alignment on every frame. Alignment reward is Gaussian around the opening center, with its width derived from the bird and gap dimensions. Sampled actions during the jump cooldown are excluded from the policy loss.
## Simulating the Brain with snnTorch (LIF Model)
The recurrent neural network is implemented in [src/Brain/FlyBrainSNN.py] using [snnTorch](https://snntorch.readthedocs.io/):

1. **Topological Masking ($W \odot M$):**
   The connectome subnetwork is loaded into an $N \times N$ weight matrix $W$ and a binary adjacency mask $M \in \{0, 1\}^{N \times N}$ ([src/Brain/connectome_to_tensor.py]). During forward passes and training updates, the effective weights are masked:
   $$W_{\text{effective}} = (W \odot M)^T$$
   This strictly constrains synaptic plasticity to the biological connectome: existing synapses can strengthen or weaken, but non-existent physical connections remain strictly zero.

2. **Synaptic Scaling:**
   Initial weights are normalized by each postsynaptic neuron's fan-in and scaled by a biological gain factor ($2.0$) so incoming synaptic currents reach membrane threshold across multi-layer pathways.

3. **Leaky Integrate-and-Fire Dynamics:**
   Membrane potentials evolve according to the LIF equation with leak decay $\beta = 0.8$:
   $$U[t+1] = \beta U[t] + I_{\text{syn}}[t] - S[t] \cdot U_{\text{threshold}}$$
   where synaptic current $I_{\text{syn}}[t] = S[t-1] W_{\text{effective}} + I_{\text{ext}}[t]$.

4. **Time Discretization (1ms Simulation Steps):**
   The Flappy Bird game operates at 60 FPS (~16.6ms per frame). Each video game frame is simulated as 16 discrete 1ms time steps of neural activity.
   The membrane and spike states are carried between game frames and reset at the start of each episode, allowing activity from earlier frames to affect later decisions.

5. **Surrogate Gradients:**
   Because the biological step function $\Theta(U - U_{\text{thr}})$ is non-differentiable, backpropagation through time uses a fast-sigmoid surrogate gradient (`surrogate.fast_sigmoid(slope=25)`), allowing PyTorch's autograd to compute gradients through discrete spike trains.

## Encoding Game State via Gaussian Current Injection
Physical game observations are converted to electrical currents in [src/Brain/game_wrapper.py] using Gaussian receptive field population coding.

The 4 observation features extracted from the game are:
1. `floor_distance`: normalized distance to the floor $[0.0, 1.0]$
2. `ceiling_distance`: normalized distance to the ceiling $[0.0, 1.0]$
3. `next_pipe_distance`: normalized horizontal distance to the upcoming obstacle $[0.0, 1.0]$
4. `pipe_opening_height_difference`: vertical offset between bird and pipe gap center $[-1.0, 1.0]$

Each feature is mapped to 20 Calyx input neurons with receptive field centers $c_i$ linearly spaced across the feature range:
$$I_i(x) = \exp\left(-\frac{(x - c_i)^2}{2\sigma^2}\right)$$
This yields 80 continuous input currents injected into the Calyx visual projection neurons at each 1ms time step.

## Training via Reinforcement Learning (Batched REINFORCE)
Training is performed in [src/Brain/train.py] using batched policy gradients:

- **Vectorized Environments:** `SynchronizedBatchedGames` runs 16 parallel Flappy Bird environments simultaneously on the CPU, batching neural forward passes together on the GPU/CPU.
- **Outcome Rewards with Potential Shaping:** Clearing a pipe gives $+10$ and a collision costs $-5$; ordinary survival gives no reward. A linear gap-alignment potential adds dense transition rewards using $F(s,s')=\gamma\Phi(s')-\Phi(s)$, with terminal potential set to zero. This gives feedback for moving toward or away from the gap without accumulating reward simply for staying alive. The shaping discount matches the training discount ($\gamma=0.99$).
- **Active Step Masking:** When a bird crashes, its simulation stops and its actions are masked out so dead-state transitions do not pollute the policy gradients.
- **Normalized Returns:** Discounted episodic returns ($\gamma = 0.99$) are normalized across active steps to stabilize policy gradient variance:
  $$J(\theta) = -\frac{1}{\sum M_t} \sum_{t} \sum_{b} \log \pi_\theta(a_t^b \mid s_t^b) \cdot \hat{R}_t^b \cdot M_t^b$$
- Checkpoints are selected by average pipes cleared across the batch; average return breaks ties. The best checkpoint is saved to [data/trained_models/flappy_bird_fly_brain.pth].

## Differences from a Real Fruit Fly's Brain
While this project preserves real connectome architecture, several biological simplifications were made:

### 1. Axon Conduction Delays & Physical Distance
In a living fruit fly, signal transmission is not instantaneous. Unmyelinated axons propagate action potentials at mechanical conduction velocities between **0.1 m/s and 1.0 m/s**.
- Across the fly brain (~500–1000 $\mu$m in diameter, with winding axonal arborizations spanning up to several millimeters), signals take between **1ms and 15ms** to physically travel between distant neuropils.
- In nature, this physical latency is precisely how the brain implements temporal delays (such as coincidence detection and elementary motion detection in Hassenstein-Reichardt correlators) **without needing extra synaptic hops**.
- In our SNN simulation, all synaptic connections transmit synchronously at a uniform 1ms clock step ($t \to t+1$). Signal latency is dictated entirely by network hops rather than 3D spatial distances.

### 2. Neurotransmitter Diversity & Dale's Principle
- Biological synapses release specific chemical neurotransmitters: excitatory acetylcholine (ACH), inhibitory GABA and glutamate, and modulatory monoamines (dopamine, serotonin, octopamine).
- Neurons follow **Dale's Principle**: a given neuron generally releases the same primary neurotransmitter at all of its outgoing terminals (either all excitatory or all inhibitory).
- In our artificial SNN, synaptic weights are represented as unconstrained continuous real numbers. Under gradient descent, weights can strengthen, weaken, or cross zero, abstracting away individual receptor kinetics and neurotransmitter segregation.

### 3. Learning Mechanisms: Surrogate BPTT vs. Local Neuromodulated Plasticity
- Fruit flies learn through local, three-factor plasticity rules: dopaminergic neurons (PAM and PPL1 clusters) project to specific compartments of the Mushroom Body, releasing dopamine upon rewards (sugar) or punishments (electric shock) to locally depress Kenyon Cell $\to$ MBON synapses.
- Our model approximates this behavior with global reinforcement learning (REINFORCE) and Backpropagation Through Time (BPTT) using surrogate gradients across all recurrent layers simultaneously.

### 4. Sensory & Motor Abstraction
- A real fly sees using ~800 ommatidia per compound eye (~1,600 total visual units) that detect localized optical flow and polarized light, and controls movement by modulating wing beat amplitude, haltere balance organs, and abdominal tilt.
- We bypass raw optical processing by extracting 4 engineered scalar game variables (Gaussian-injected into 80 Calyx projection neurons) and collapse complex flight motor control into binary jump triggers from the Giant Fiber neurons.

### 5. Glia and Biochemical Modulation
- Biological brains are embedded in an active biochemical milieu regulated by glial cells (buffering ions and neurotransmitters), volume-transmitted neuropeptides, and circadian oscillations, which are not modeled in our discrete integrate-and-fire simulation.

## Running the Project

### 1. Manual Human Play
To play the game manually using keyboard controls (`SPACE` to jump, `ESC` to quit):
```bash
python main.py
```

### 2. Connectome Extraction & Neuron Selection
To re-run the neuron selection and subnetwork extraction scripts:
```bash
python -m src.scripts.select_input_neurons
python -m src.scripts.create_subnetwork
```

### 3. Training the Brain
To train the fruit fly connectome SNN using policy gradient RL:
```bash
python -m src.Brain.train
```

### 4. Watching the Trained Fly Play Live
To watch the trained fly brain play Flappy Bird with real-time rendering:
```bash
python -m src.Brain.play
```

# TODO
- [x] Find the actual input neurons (Visual Projection Neurons terminating in the Calyx)
- [x] Find the actual output neurons (Giant Fiber neurons)
- [x] Create the structural sub-network using shortest-path connectome traversal
- [x] Use snnTorch and build the recurrent network with the LIF model
- [x] Set $\Delta t$ for the LIF simulation at 1ms (16 steps per 60 FPS frame)
- [x] Implement Gaussian current injection for multi-variable sensory coding
- [x] Implement batched policy gradient reinforcement learning (REINFORCE)
- [ ] Implement an evolutionary algorithm (genetic algorithm for weight optimization)
- [ ] Visualize real-time spike raster plots across brain layers using snnTorch / matplotlib
- [ ] Model physical axon signal propagation delays based on 3D FlyWire spatial coordinates
