from __future__ import annotations
import numpy as np
import copy
import itertools
import networkx as nx
import random as rand

from typing import Tuple, List
from numpy.typing import NDArray
from numpy import array, zeros, arange
from typing import TYPE_CHECKING

import solve

if TYPE_CHECKING:
    from Network_Structure import Network_Structure
    from Big_Class import Big_Class


# ===================================================
# functions that operate on matrices
# ===================================================


def build_input_output_and_ground(Nin: int, Nout: int, in_nodes: NDArray[np.int_] = array([]),
                                  out_nodes: NDArray[np.int_] = array([]), add_ground=True, net_type="FC", seed=42,
                                  net_height: int = 0, net_len: int = 0, extraNin: int = 0, Ninter: int = 0,
                                  extraNout: int = 0, input_output_type: str = "corners") -> Tuple[NDArray[np.int_], NDArray[np.int_], NDArray[np.int_],
                                                               NDArray[np.int_], NDArray[np.int_], NDArray[np.int_]]:
    """
    build_input_output_and_ground builds the input and output pairs and ground node values as arrays

    inputs:
    Nin        - int, # input nodes
    Ninter     - int, # intermediate nodes between input and output
    Nout       - int, # output nodes
    out_nodes  - optional NDArray of indices of input nodes, otherwise decided here
    out_nodes  - optional NDArray of indices of output nodes, otherwise decided here
    add_ground - optional boolean of whether to add ground node as last one
    net_type   - optional string, type of network structure:
                 "FC" - Fully Connected, each input connected to each output (and ground)
                 "square" - 2D square network, each node connected to additional 4
                 "beads" - crosses where resistances are binary low/high
    seed       - int, random seed choosing node index of input output etc. for square network
    net_height - int, number of rows square network
    net_len    - int, number of columns square network
    extranNin  - int, number of extra input nodes (of which loss is not calculated)
    Ninter     - int, number of nodes that are between input and output, floating
    extraNout  - int, number of extra output nodes (of which loss is not calculated)
    input_output_type - beads terminal placement: "corners" (inset corners for Nin+Nout <= 3, otherwise inputs left, outputs middle, ground right) or seeded "random" cell centers

    outputs:
    input_nodes_arr  - array of all input nodes in task
    inter_nodes_arr  - array of all intermediate nodes in task between input and output
    ground_nodes_arr - array of all output nodes in task
    output_nodes     - array of nodes with fixed values, for 'XOR' task. default=0
    """
    if net_type == "square":
        if add_ground:
            Nground: int = 1
        else:
            Nground = 0
        rand.seed(seed)
        if net_height * net_len == 2:  # pathologically small net
            rand_nodes: list[int] = [0, 1]
        elif net_height * net_len == 3:
            rand_nodes = [0, 2, 1]
        elif net_height * net_len == 4:
            rand_nodes = [0, 2]
        else:  # normal net
            rand_nodes = rand.sample(range(0, net_height * net_len),
                                     Nin + extraNin + Ninter + Nout + extraNout + Nground)
        # input nodes
        if in_nodes.size > 0:  # input nodes assigned by user
            input_nodes_arr: NDArray[np.int_] = in_nodes
        else:
            input_nodes_arr = array([rand_nodes[i] for i in range(Nin)], dtype=np.int_)
        # extra inputs not accounted in loss
        extraInputs_nodes_arr: NDArray[np.int_] = array([rand_nodes[Nin + i] for i in range(extraNin)], dtype=np.int_)
        # intermediate nodes
        inter_nodes_arr: NDArray[np.int_] = array([rand_nodes[Nin + extraNin + i] for i in range(Ninter)],
                                                  dtype=np.int_)
        # output nodes
        if out_nodes.size > 0:  # output nodes assigned by user
            output_nodes_arr: NDArray[np.int_] = out_nodes
        else:
            output_nodes_arr = array([rand_nodes[Nin+i] for i in range(Nout)], dtype=np.int_)
        # extra outputs
        extraOutput_nodes_arr: NDArray[np.int_] = array([rand_nodes[Nin + extraNin + Ninter + Nout + i]
                                                        for i in range(extraNout)], dtype=np.int_)
        if add_ground:
            # last node is ground
            ground_nodes_arr: NDArray[np.int_] = array([rand_nodes[Nin + Nout]], dtype=np.int_)
        else:  # don't add a ground node where p=0
            ground_nodes_arr = array([], dtype=np.int_)
    elif net_type == "beads":
        if input_output_type == "corners" and Nin + Nout > 3:
            col = min(1, (net_len - 3) // 2)
            middle_col = (net_len - 1) // 2
            excluded = np.concatenate((in_nodes, out_nodes))
            layers = []
            for count, column in ((extraNin + (0 if in_nodes.size else Nin), col), (Ninter, (col + middle_col) // 2),
                                  (extraNout + (0 if out_nodes.size else Nout), middle_col), (int(add_ground), net_len - col - 1)):
                candidates = 5 * (np.arange(net_height) * net_len + column) + 4
                candidates = candidates[~np.isin(candidates, excluded)]
                if count > candidates.size:
                    raise ValueError(f'Bead terminal column {column} has {candidates.size} available cells for {count} terminals; increase the grid height.')
                inset_candidates = candidates[(candidates // 5 // net_len > 0) & (candidates // 5 // net_len < net_height - 1)]
                if count <= inset_candidates.size:
                    candidates = inset_candidates
                indices = np.array([(candidates.size - 1) // 2]) if count == 1 else np.linspace(0, candidates.size - 1, count).round().astype(int)
                layer = candidates[indices]
                layers.append(layer)
                excluded = np.concatenate((excluded, layer))
            pool = np.concatenate(layers)
        elif input_output_type == "corners":
            if Nin + extraNin + Ninter + Nout + extraNout + int(add_ground) > 4:
                raise ValueError('Bead corners support at most four terminals; use input_output_type="random" for more.')
            row, col = min(1, (net_height - 1) // 2), min(1, (net_len - 1) // 2)
            cells = array([row * net_len + col, row * net_len + net_len - col - 1,
                           (net_height - row - 1) * net_len + col, (net_height - row - 1) * net_len + net_len - col - 1])
            pool = 5 * cells + 4
        elif input_output_type == "random":
            pool = np.random.default_rng(seed).permutation(5 * np.arange(net_height * net_len) + 4)
        else:
            raise ValueError(f"Unknown bead input/output placement: {input_output_type}")
        pool = pool[~np.isin(pool, np.concatenate((in_nodes, out_nodes)))]
        ground_nodes_arr = pool[-1:].copy() if add_ground else array([], dtype=int)
        available = iter(pool[:-1] if add_ground else pool)
        input_nodes_arr = in_nodes.astype(int).copy() if in_nodes.size else array([next(available) for _ in range(Nin)], dtype=int)
        extraInputs_nodes_arr = array([next(available) for _ in range(extraNin)], dtype=int)
        inter_nodes_arr = array([next(available) for _ in range(Ninter)], dtype=int)
        output_nodes_arr = out_nodes.astype(int).copy() if out_nodes.size else array([next(available) for _ in range(Nout)], dtype=int)
        extraOutput_nodes_arr = array([next(available) for _ in range(extraNout)], dtype=int)
    else:  # network is Fully Connected ("FC")
        # input nodes
        input_nodes_arr = array([i for i in range(Nin)])  # input nodes are first ones named
        # extra inputs not accounted in loss
        extraInputs_nodes_arr = array([Nin + i for i in range(extraNin)], dtype=np.int_)
        # intermediate nodes
        inter_nodes_arr = array([Nin + extraNin + i for i in range(Ninter)], dtype=np.int_)
        # output nodes
        output_nodes_arr = array([Nin + extraNin + Ninter + i for i in range(Nout)])
        # extra outputs not accounted in loss
        extraOutput_nodes_arr = array([Nin + extraNin + Ninter + Nout + i for i in range(extraNout)], dtype=np.int_)
        if add_ground:
            # last node is ground
            ground_nodes_arr = array([Nin + extraNin + Ninter + Nout + extraNout])
        else:  # don't add a ground node where p=0
            ground_nodes_arr = array([], dtype=np.int_)
    # put all in tuple
    inInterOutGround_tuple = (input_nodes_arr, extraInputs_nodes_arr, inter_nodes_arr, output_nodes_arr,
                              extraOutput_nodes_arr, ground_nodes_arr)
    return inInterOutGround_tuple


def build_incidence(Strctr: "Network_Structure", in_to_g: bool = False) -> Tuple[NDArray[np.int_], NDArray[np.int_], 
                                                                                 List[tuple[int, int]], NDArray[np.int_],
                                                                                 int, int]:
    """
    Builds incidence matrix DM as np.array [NEdges, NNodes] for 1 single FC network, w/out ground
    its meaning is 1 at input node and -1 at outpus for every row which resembles one edge.

    input (extracted from Variabs input):
    Strctr  - "Network_Structure" class instance with the input, intermediate and output nodes
    in_to_g - boolean stating whether to connect inputs to ground, if a ground node exists

    output:
    EI, EJ     - 1D np.arrays sized NEdges such that EI[i] is node connected to EJ[i] at certain edge
    EIEJ_plots - EI, EJ divided to pairs for ease of use
    DM         - Incidence matrix as np.array [NEdges, NNodes]
    NE         - NEdges, int
    NN         - NNodes, int
    """

    NN: int = len(Strctr.input_nodes_arr) + len(Strctr.extraInput_nodes_arr) + len(Strctr.inter_nodes_arr) + \
              len(Strctr.output_nodes_arr) + len(Strctr.extraOutput_nodes_arr) + len(Strctr.ground_nodes_arr)
    ground_node = int(Strctr.ground_nodes_arr[-1]) if len(Strctr.ground_nodes_arr) else -1
    EIlst: List[int] = []
    EJlst: List[int] = []

    # connect inputs to outputs ONLY IF no intermediate nodes exist
    if len(Strctr.inter_nodes_arr) == 0:
        for inNode in Strctr.input_nodes_arr:
            for outNode in Strctr.output_nodes_arr:
                EIlst.append(inNode)
                EJlst.append(outNode)

    # connect inputs to extraOutputs
    for i, inNode in enumerate(Strctr.input_nodes_arr):
        for j, outNode in enumerate(Strctr.extraOutput_nodes_arr):
            EIlst.append(inNode)
            EJlst.append(outNode)

    # connect input to inter
    for i, inNode in enumerate(Strctr.input_nodes_arr):
        for j, interNode in enumerate(Strctr.inter_nodes_arr):
            EIlst.append(inNode)
            EJlst.append(interNode)

    # connect extraInputs to outputs
    for i, inNode in enumerate(Strctr.extraInput_nodes_arr):
        for j, outNode in enumerate(Strctr.output_nodes_arr):
            EIlst.append(inNode)
            EJlst.append(outNode)

    # connect extraInputs to extraOutputs
    for i, inNode in enumerate(Strctr.extraInput_nodes_arr):
        for j, outNode in enumerate(Strctr.extraOutput_nodes_arr):
            EIlst.append(inNode)
            EJlst.append(outNode)

    # connect extraInputs to inter
    for i, inNode in enumerate(Strctr.extraInput_nodes_arr):
        for j, interNode in enumerate(Strctr.inter_nodes_arr):
            EIlst.append(inNode)
            EJlst.append(interNode)

    # connect inter to output
    for i, interNode in enumerate(Strctr.inter_nodes_arr):
        for j, outNode in enumerate(Strctr.output_nodes_arr):
            EIlst.append(interNode)
            EJlst.append(outNode)

    # connect inter to extraOutput
    for i, interNode in enumerate(Strctr.inter_nodes_arr):
        for j, outNode in enumerate(Strctr.extraOutput_nodes_arr):
            EIlst.append(interNode)
            EJlst.append(outNode)

    if in_to_g and len(Strctr.ground_nodes_arr) != 0:  # connect input to ground, usually False
        for i, inNode in enumerate(Strctr.input_nodes_arr):
            EIlst.append(inNode)
            EJlst.append(ground_node)

    if len(Strctr.ground_nodes_arr) != 0:
        # connect extraInput to ground
        for i, inNode in enumerate(Strctr.extraInput_nodes_arr):
            EIlst.append(inNode)
            EJlst.append(ground_node)

        # connect output to ground
        for i, outNode in enumerate(Strctr.output_nodes_arr):
            EIlst.append(outNode)
            EJlst.append(ground_node)

        # connect extraOutput to ground
        for i, outNode in enumerate(Strctr.extraOutput_nodes_arr):
            EIlst.append(outNode)
            EJlst.append(ground_node)

    if Strctr.net_type == 'FC_connected_outputs':  # connect all outputs between themselves
        # Generate unique pairs and store them in separate lists
        for i, j in itertools.combinations(Strctr.output_nodes_arr, 2):
            EIlst.append(i)
            EJlst.append(j)

    EI: NDArray[np.int_] = array(EIlst)
    EJ: NDArray[np.int_] = array(EJlst)
    NE: int = len(EI)

    # for plots
    EIEJ_plots = [(int(EI[i]), int(EJ[i])) for i in range(len(EI))]

    DM: NDArray[np.int_] = zeros([NE, NN], dtype=np.int_)  # Incidence matrix
    for i in range(NE):
        DM[i, int(EI[i])] = +1.
        DM[i, int(EJ[i])] = -1.

    return EI, EJ, EIEJ_plots, DM, NE, NN


def build_incidence_PC(Strctr: "Network_Structure") -> Tuple[NDArray[np.int_], NDArray[np.int_],
                                                              List[tuple[int, int]], NDArray[np.int_],
                                                              int, int]:
    """Build a balanced partially connected input-intermediate-output network.

    Every input is connected to all intermediate nodes except one, and every
    intermediate node is connected to all outputs except one.  The omitted
    target is cycled in reverse order so the missing connections are spread
    across each layer.  Thus, for three nodes per layer, the source-to-target
    connections are ``(1, 2)``, ``(1, 3)``, and ``(2, 3)``.

    Every output is connected to the single ground node.
    """
    if len(Strctr.inter_nodes_arr) < 2:
        raise ValueError("PC networks require at least two intermediate nodes")
    if len(Strctr.output_nodes_arr) < 2:
        raise ValueError("PC networks require at least two output nodes")
    if len(Strctr.ground_nodes_arr) != 1:
        raise ValueError("PC networks require add_ground=True and exactly one ground node")

    node_groups = (Strctr.input_nodes_arr, Strctr.extraInput_nodes_arr, Strctr.inter_nodes_arr, Strctr.output_nodes_arr,
                   Strctr.extraOutput_nodes_arr, Strctr.ground_nodes_arr)
    NN = sum(len(nodes) for nodes in node_groups)
    ground_node = int(Strctr.ground_nodes_arr[0])
    EIlst: List[int] = []
    EJlst: List[int] = []

    def connect_all_but_one(sources: NDArray[np.int_], targets: NDArray[np.int_]) -> None:
        """Connect each source to every target except a balanced cyclic omission."""
        for source_index, source in enumerate(sources):
            omitted_target = (-source_index - 1) % len(targets)
            for target_index, target in enumerate(targets):
                if target_index != omitted_target:
                    EIlst.append(int(source))
                    EJlst.append(int(target))

    connect_all_but_one(Strctr.input_nodes_arr, Strctr.inter_nodes_arr)
    connect_all_but_one(Strctr.extraInput_nodes_arr, Strctr.inter_nodes_arr)
    connect_all_but_one(Strctr.inter_nodes_arr, Strctr.output_nodes_arr)

    # Extra outputs retain the ordinary layered connections, when present.
    for inter_node in Strctr.inter_nodes_arr:
        for output_node in Strctr.extraOutput_nodes_arr:
            EIlst.append(int(inter_node))
            EJlst.append(int(output_node))

    for output_node in np.concatenate((Strctr.output_nodes_arr, Strctr.extraOutput_nodes_arr)):
        EIlst.append(int(output_node))
        EJlst.append(ground_node)

    EI: NDArray[np.int_] = array(EIlst, dtype=np.int_)
    EJ: NDArray[np.int_] = array(EJlst, dtype=np.int_)
    NE = len(EI)
    EIEJ_plots = [(int(source), int(target)) for source, target in zip(EI, EJ)]
    DM: NDArray[np.int_] = zeros((NE, NN), dtype=np.int_)
    for edge_index, (source, target) in enumerate(zip(EI, EJ)):
        DM[edge_index, int(source)] = 1
        DM[edge_index, int(target)] = -1

    return EI, EJ, EIEJ_plots, DM, NE, NN


def build_incidence_partialInter(Strctr: "Network_Structure") -> Tuple[NDArray[np.int_], NDArray[np.int_],
                                                                       List[tuple[int, int]], NDArray[np.int_],
                                                                       int, int]:
    """
    Builds incidence matrix DM as np.array [NEdges, NNodes]
    its meaning is 1 at input node and -1 at outpus for every row which resembles one edge.

    input (extracted from Variabs input):
    Strctr: "Network_Structure" class instance with the input, intermediate and output nodes

    output:
    EI, EJ     - 1D np.arrays sized NEdges such that EI[i] is node connected to EJ[i] at certain edge
    EIEJ_plots - EI, EJ divided to pairs for ease of use
    DM         - Incidence matrix as np.array [NEdges, NNodes]
    NE         - NEdges, int
    NN         - NNodes, int
    """

    NN: int = len(Strctr.input_nodes_arr) + len(Strctr.extraInput_nodes_arr) + len(Strctr.inter_nodes_arr) + \
        len(Strctr.output_nodes_arr) + len(Strctr.extraOutput_nodes_arr) + 1
    ground_node: int = copy.copy(NN) - 1  # ground nodes is last one.
    EIlst: List[int] = []
    EJlst: List[int] = []

    # connect input to inter
    k = 0
    for i, inNode in enumerate(Strctr.input_nodes_arr):
        for j, outputNode in enumerate(Strctr.output_nodes_arr):
            interNode = Strctr.inter_nodes_arr[k]
            EIlst.append(inNode)
            EJlst.append(interNode)
            EIlst.append(interNode)
            EJlst.append(outputNode)
            k += 1

    # connect input to ground
    for i, inNode in enumerate(Strctr.input_nodes_arr):
        EIlst.append(inNode)
        EJlst.append(ground_node)

    # connect output to ground
    for i, outNode in enumerate(Strctr.output_nodes_arr):
        EIlst.append(outNode)
        EJlst.append(ground_node)

    EI: NDArray[np.int_] = array(EIlst)
    EJ: NDArray[np.int_] = array(EJlst)
    NE: int = len(EI)

    # for plots
    EIEJ_plots = [(int(EI[i]), int(EJ[i])) for i in range(len(EI))]

    DM: NDArray[np.int_] = zeros([NE, NN], dtype=np.int_)  # Incidence matrix
    for i in range(NE):
        DM[i, int(EI[i])] = +1.
        DM[i, int(EJ[i])] = -1.

    return EI, EJ, EIEJ_plots, DM, NE, NN


def build_incidence_square(Strctr: "Network_Structure") -> Tuple[NDArray[np.int_], NDArray[np.int_],
                                                                 List[tuple[int, int]], NDArray[np.int_], int, int]:
    """
    Builds incidence matrix DM as np.array [NEdges, NNodes] for a square network
    its meaning is 1 at input node and -1 at outpus for every row which resembles one edge.

    input (extracted from Variabs input):
    Strctr: "Network_Structure" class instance with the input, intermediate and output nodes

    output:
    EI, EJ     - 1D np.arrays sized NEdges such that EI[i] is node connected to EJ[i] at certain edge
    EIEJ_plots - EI, EJ divided to pairs for ease of use
    DM         - Incidence matrix as np.array [NEdges, NNodes]
    NE         - NEdges, int
    NN         - NNodes, int
    """

    NN: int = Strctr.net_height*Strctr.net_len
    SQRENET = nx.grid_2d_graph(Strctr.net_height, Strctr.net_len, periodic=False, create_using=None)
    EIlst: List[int] = []
    EJlst: List[int] = []

    for (x1, y1), (x2, y2) in SQRENET.edges:
        EIlst.append(y1 * Strctr.net_height + x1)
        EJlst.append(y2 * Strctr.net_height + x2)

    EI: NDArray[np.int_] = array(EIlst)
    EJ: NDArray[np.int_] = array(EJlst)
    NE: int = len(EI)

    # for plots
    EIEJ_plots = [(int(EI[i]), int(EJ[i])) for i in range(len(EI))]

    DM: NDArray[np.int_] = zeros([NE, NN], dtype=np.int_)  # Incidence matrix
    for i in range(NE):
        DM[i, int(EI[i])] = +1.
        DM[i, int(EJ[i])] = -1.

    return EI, EJ, EIEJ_plots, DM, NE, NN


def build_incidence_beads(Strctr: "Network_Structure") -> Tuple[NDArray[np.int_], NDArray[np.int_],
                                                                List[tuple[int, int]], NDArray[np.int_], int, int]:
    """
    Builds incidence matrix DM as np.array [NEdges, NNodes] for a square network
    its meaning is 1 at input node and -1 at outpus for every row which resembles one edge.

    input (extracted from Variabs input):
    Strctr: "Network_Structure" class instance with the input, intermediate and output nodes

    output:
    EI, EJ     - 1D np.arrays sized NEdges such that EI[i] is node connected to EJ[i] at certain edge
    EIEJ_plots - EI, EJ divided to pairs for ease of use
    DM         - Incidence matrix as np.array [NEdges, NNodes]
    NE         - NEdges, int
    NN         - NNodes, int
    """

    # 5 nodes in each cross in 2D array
    NN: int = 5*Strctr.net_height*Strctr.net_len

    EIlst: List[int] = []
    EJlst: List[int] = []


    # # CODEX STYLE
    # # The cells individually
    # for i in range(Strctr.net_height*Strctr.net_len):
    #     for j in range(4):
    #         EIlst.append(5*i+j)
    #         EJlst.append(5*i+4)

    # # Connecting them
    # for i in range(Strctr.net_height-1):
    #     for j in range(Strctr.net_height-1):
    #         EIlst.append(5*i*Strctr.net_height + 5*j + 2)
    #         EJlst.append(5*i*Strctr.net_height + 5*j + 5)
    #         EIlst.append(5*i*Strctr.net_height + 5*j + 3)
    #         EJlst.append(5*(i+1)*Strctr.net_height + 5*j + 1)
    #     EIlst.append(5*(i+1)*Strctr.net_height - 2)
    #     EJlst.append(5*(i+2)*Strctr.net_height - 4)
    # for j in range(Strctr.net_height-1):
    #     EIlst.append(5*(Strctr.net_height-1)*Strctr.net_len + 5*j + 2)
    #     EJlst.append(5*(Strctr.net_height-1)*Strctr.net_len + 5*j + 5)

    # ROIE STYLE
    # The cells individually
    a = Strctr.net_height
    for i in range(a*a):
        for j in range(4):
            EIlst.append(5*i+j)
            EJlst.append(5*i+4)

    # Connecting them
    for i in range(a-1):
        for j in range(a-1):
            EIlst.append(5*i*a + 5*j + 2)
            EJlst.append(5*i*a + 5*j + 5)
            EIlst.append(5*i*a + 5*j + 3)
            EJlst.append(5*(i+1)*a + 5*j + 1)
        EIlst.append(5*(i+1)*a - 2)
        EJlst.append(5*(i+2)*a - 4)
    for j in range(a-1):
        EIlst.append(5*(a-1)*a + 5*j + 2)
        EJlst.append(5*(a-1)*a + 5*j + 5)

    # # continue from here

    EI: NDArray[np.int_] = array(EIlst)
    EJ: NDArray[np.int_] = array(EJlst)
    NE: int = len(EI)

    # for plots
    EIEJ_plots = [(int(EI[i]), int(EJ[i])) for i in range(len(EI))]

    print('EI', EI)
    print('EJ', EJ)

    DM: NDArray[np.int_] = zeros([NE, NN], dtype=int)  # Incidence matrix
    for i in range(NE):
        DM[i, int(EI[i])] = +1.
        DM[i, int(EJ[i])] = -1.

    return EI, EJ, EIEJ_plots, DM, NE, NN


def inverse_incidence(DM: NDArray[np.int_]) -> NDArray[np.float_]:
    """
    inverts incidence matrix, should be done once for GD-like scheme

    input:
    DM - Incidence matrix np.array [NE, NN]

    output:
    DM_dagger - Shortened Lagrangian np.array cubic array sized [NNodes]
    """
    return np.linalg.pinv(DM)


def buildL(DM: NDArray[np.int_], K_mat: NDArray[np.float_], Cstr: NDArray[np.float_],
           NN: int) -> Tuple[NDArray[np.float_], NDArray[np.float_]]:
    """
    Builds expanded Lagrangian with constraints
    as in the Methods section of Rocks and Katifori 2018 (https://www.pnas.org/cgi/doi/10.1073/pnas.1806790116)
    np.array cubic array sized [NNodes + Constraints]

    input:
    BigClass - class instance including the user variables (Variabs), network structure (Strctr) and networkx (NET)
               and network state (State) class instances
               I will not go into everything used from there to save space here.
    DM       - Incidence matrix np.array [NE, NN]
    K_mat    - cubic np.array sized NE with flow conductivities on diagonal
    Cstr     - np.array sized [Constraints, NN + 1] of constraints
    NN       - NNodes, ind

    output:
    L     - Shortened Lagrangian np.array cubic array sized [NNodes]
    L_bar - Full  augmented Lagrangian, np.array cubic array sized [NNodes + Constraints]
    """
    L: NDArray[np.float_] = solve.dot_triple(DM.T, K_mat, DM)
    L_bar: NDArray[np.float_] = zeros([NN + len(Cstr), NN + len(Cstr)])
    L_bar[NN:, :NN] = Cstr  # the bottom most rows of augmented L are the constraints
    L_bar[:NN, NN:] = Cstr.T  # the rightmost columns of augmented L are the constraints
    L_bar[:NN, :NN] = L  # The topmost and leftmost part of augmented L are the basic L
    return L, L_bar


def K_from_R(R_vec: NDArray[np.float_]) -> NDArray[np.float_]:
    """
    Given resistances, calculate conductances

    inputs:
    R_vec - resistances as array sized [NE,]

    outputs:
    K_vec - conductances as array sized [NE,]
    """
    K_vec: NDArray[np.float_] = 1/R_vec
    # Replace -inf with a large negative value (or directly clip it)
    K_vec = np.nan_to_num(K_vec, nan=0.0, posinf=1e+06, neginf=-1e+06)
    return K_vec


def edge_flow_from_pressure_drop(delta_p: NDArray[np.float_], K_vec: NDArray[np.float_], law: str = 'linear',
                                 exponent: float = 1.0) -> NDArray[np.float_]:
    """
    Evaluate the edge constitutive law u(delta_p).

    Parameters
    ----------
    delta_p : NDArray[np.float_]
        Edge pressure/voltage drops.
    K_vec : NDArray[np.float_]
        Linear conductances for ``law='linear'`` and prefactors for nonlinear laws.
    law : str, optional
        Constitutive law. Supported values:
        - ``'linear'``: ``u = K * delta_p``
        - ``'power_law'``: ``u = K * sign(delta_p) * |delta_p|**exponent``
    exponent : float, optional
        Power-law exponent. ``exponent=1`` reduces to the linear case.

    Returns
    -------
    NDArray[np.float_]
        Edge flows/currents.
    """
    if law == 'linear':
        return K_vec * delta_p
    if law == 'power_law':
        return K_vec * np.sign(delta_p) * np.abs(delta_p)**exponent
    raise ValueError(f"Unknown nonlinear law '{law}'")


def effective_conductance_from_pressure_drop(delta_p: NDArray[np.float_], K_vec: NDArray[np.float_],
                                             law: str = 'linear', exponent: float = 1.0,
                                             regularization: float = 1e-12,
                                             max_conductance: float = 1e12) -> NDArray[np.float_]:
    """
    Build a secant conductance ``K_eff = u(delta_p) / delta_p`` for iteratively reweighted solves.

    For the power-law case this yields ``K_eff = K * |delta_p|**(exponent - 1)`` with a small
    regularization near zero pressure drop.
    """
    safe_delta_p = np.where(np.abs(delta_p) < regularization,
                            np.sign(delta_p) * regularization + (delta_p == 0) * regularization,
                            delta_p)
    u_vec = edge_flow_from_pressure_drop(safe_delta_p, K_vec, law=law, exponent=exponent)
    K_eff = u_vec / safe_delta_p
    K_eff = np.nan_to_num(K_eff, nan=0.0, posinf=max_conductance, neginf=-max_conductance)
    K_eff = np.clip(K_eff, -max_conductance, max_conductance)
    return K_eff


# ========================
# Grads
# ========================
def grad_loss_FC(NE: int, p: NDArray[np.float_], DM: NDArray[np.int_], output_nodes_arr: NDArray[np.int_],
                 ground_nodes_arr: NDArray[np.int_], loss: NDArray[np.float_]) -> NDArray[np.float_]:

    """
    Compute the gradient of the loss function with respect to the edge pressures in a fully connected network.
    As in appendix "Comparison to gradient descent" in the paper.

    Parameters:
    - NE: int
        Number of edges in the network.
    - p: NDArray[np.float_]
        Array of node pressures.
    - DM: NDArray[np.int_]
        Directional incidence matrix with shape (NE, N_nodes), where each row contains -1 for source,
        1 for target, and 0 elsewhere.
    - output_nodes_arr: NDArray[np.int_]
        Indices of output nodes where loss is applied.
    - loss: NDArray[np.float_]
        Array containing loss values for each output node.

    Returns:
    - grad_loss_vec: NDArray[np.float_]
        Gradient of the loss with respect to each edge pressure.
    """

    grad_loss_vec: NDArray[np.float_] = np.zeros([NE])
    for idx in range(NE):
        # index of output node, if -1 node is indeed output. empty else
        output_idx = np.where(output_nodes_arr == np.where(DM[idx] == -1)[0][0])[0]
        ground_idx = np.where(ground_nodes_arr == np.where(DM[idx] == -1)[0][0])[0]
        if len(ground_idx):  # edge connecting output to ground
            output_idx = np.where(output_nodes_arr == np.where(DM[idx] == 1)[0][0])[0]  # output is at DM=1
            x_j = array([0])
            y_i = p[np.where(DM[idx] == 1)]
            loss_i = loss[0][output_idx[0]]
        elif len(output_idx) == 0:  # edge not leading to output
            x_j = p[np.where(DM[idx] == 1)]
            y_i = p[np.where(DM[idx] == -1)]
            loss_i = 0
        else:
            x_j = p[np.where(DM[idx] == 1)]
            y_i = p[np.where(DM[idx] == -1)]
            loss_i = loss[0][output_idx[0]]
        grad_loss_ij = -(y_i-x_j)*loss_i  # loss w.r.t Resistances has a minus sign.
        grad_loss_vec[idx] = np.asarray(grad_loss_ij).item()
    return grad_loss_vec


def grad_loss_current(p: NDArray[np.float_], DM: NDArray[np.int_], output_nodes_arr: NDArray[np.int_],
                      ground_nodes_arr: NDArray[np.int_], loss: NDArray[np.float_], conductances: NDArray[np.float_],
                      parameter: str = "R", type: str = "full") -> NDArray[np.float_]:
    """Compute the edge-parameter loss gradient for a current-controlled linear network.

    With the project convention ``loss = desired-output``, ``type='full'`` returns the mean squared loss gradient.
    ``type='partial'`` instead maps only ``dL/dV`` to edges, omitting network sensitivity and forward voltage drops.
    Pass ``parameter='K'`` for conductance or ``parameter='R'`` for resistance scaling. Supply fixed reference
    conductances for BEASTAL or instantaneous conductances when the evolving resistances are known.
    """
    node_pressures = np.asarray(p, dtype=float).reshape(-1)[:DM.shape[1]]
    output_nodes = np.asarray(output_nodes_arr, dtype=int).reshape(-1)
    Nout = output_nodes.size
    ground_nodes = np.asarray(ground_nodes_arr, dtype=int).reshape(-1)
    loss_array = np.asarray(loss, dtype=float)
    output_loss = (loss_array[0] if loss_array.ndim > 1 else loss_array).reshape(-1)

    free_nodes = np.ones(DM.shape[1], dtype=bool)
    free_nodes[ground_nodes] = False
    DM_free = DM[:, free_nodes]
    partial_loss = np.zeros(DM.shape[1], dtype=float)
    partial_loss[output_nodes] = output_loss
    if type == "full":
        laplacian = DM_free.T @ (conductances[:, None] * DM_free)
        # Mathematically equivalent to np.linalg.inv(laplacian) @ partial_loss[free_nodes].
        adjoint = np.linalg.solve(laplacian, partial_loss[free_nodes])
        # grad_conductance = 2 * (DM_free @ adjoint) * (DM @ node_pressures) / Nout  # works good but cheating, this was used until 2026Nov29
        grad_conductance = 2 * (DM_free @ adjoint) * (DM @ node_pressures) / Nout  # works good but cheating, this was used until 2026Nov29
    elif type == "partial":
        grad_conductance = 2 * (DM_free @ partial_loss[free_nodes]) / Nout
    if parameter == "K":
        return grad_conductance
    if parameter == "R":
        return -(conductances**2) * grad_conductance
    raise ValueError(f"Unknown gradient parameter: {parameter}")

# ========================
# CM, DM
# ========================
def current_injection(DM: NDArray[np.int_], conductances: NDArray[np.float_]) -> Tuple[NDArray[np.float_], NDArray[np.float_]]:
    laplacian_dagger = np.linalg.pinv(DM.T @ (conductances[:, None] * DM))
    CM: NDArray[np.float_] = conductances[:, None] * DM @ laplacian_dagger
    CM_dagger: NDArray[np.float_] = np.linalg.pinv(CM)
    CM_dagger[np.abs(CM_dagger) < 1e-9] = 0
    return CM, CM_dagger

# ========================
# Laplacian
# ========================

def inverse_laplacian(DM: NDArray[np.int_], conductances: NDArray[np.float_],
                      ground_nodes: NDArray[np.int_] | None = None) -> NDArray[np.float_]:
    """Return the Laplacian pseudoinverse, or its grounded inverse embedded in node coordinates when grounds are supplied.

    The pseudoinverse uses a zero-mean voltage gauge. Supply ground_nodes for the physical current-to-voltage map with
    those node voltages fixed at zero; rows and columns at grounded nodes then vanish.
    """
    conductances = np.asarray(conductances, dtype=float).reshape(-1)
    laplacian = DM.T @ (conductances[:, None] * DM)
    if ground_nodes is None:
        return np.linalg.pinv(laplacian)
    grounds = np.asarray(ground_nodes, dtype=int).reshape(-1)
    free_nodes = np.setdiff1d(np.arange(DM.shape[1]), grounds)
    inverse_L = np.zeros_like(laplacian)
    inverse_L[np.ix_(free_nodes, free_nodes)] = np.linalg.solve(laplacian[np.ix_(free_nodes, free_nodes)], np.eye(free_nodes.size))
    return inverse_L


# ==================
# Mathematical Extractions
# =================
def M_from_inverse_L(inverse_L: NDArray[np.float_], input_nodes: NDArray[np.int_], output_nodes: NDArray[np.int_]) -> NDArray[np.float_]:
    """Extract the current-input to voltage-output task matrix from a grounded inverse Laplacian."""
    return inverse_L[np.ix_(output_nodes, input_nodes)].copy()


# ==================
# Beads
# ==================
def move_beads(u: NDArray[np.float_], R: NDArray[np.float_], p_thresh: float | NDArray[np.float_], R_max: float,
               R_min: float, Ncells: int, R_change_scheme: str = 'beads_pressure', allowed_cells: List[int] | Tuple[int, ...] | NDArray[np.int_] = (),
               beta: float = 0.0, R_backg: NDArray[np.float_] | None = None) -> NDArray[np.float_]:
    """Block the strongest outgoing arm when an occupied arm, or a centered bead, is driven above threshold.

    Preserve the former pressure/current threshold modes, restricted cells, random outgoing ties, sink-cell
    reset, optional background resistances, and current-squared rule. Connector edges never receive beads.
    """
    if R_change_scheme == 'propto_current_squared':
        return R + beta * u**2 / np.mean(u**2) * (R_max - R) / R_max
    result = R.copy()
    background = np.full_like(R, R_min) if R_backg is None else R_backg
    thresholds = np.broadcast_to(p_thresh, R.shape)
    for cell in range(Ncells):
        if R_change_scheme in {'beads_p_lower_l_half', 'beads_p_upper_l_half'} and cell not in allowed_cells:
            continue
        arms = slice(4*cell, 4*(cell+1))
        current, resistance, threshold = u[arms], R[arms], thresholds[arms]
        if R_change_scheme in {'beads_pressure', 'beads_p_lower_l_half', 'beads_p_upper_l_half'}:
            incoming = current * np.where(current > 0, R_min, resistance) > threshold
        elif R_change_scheme == 'beads_u':
            incoming = current > threshold / R_min
        else:
            raise ValueError(f"Unknown bead resistance-change scheme: {R_change_scheme}")
        outgoing = np.flatnonzero(current == np.min(current))
        if np.min(current) > 0:  # all flow enters a sink: bead remains in the center
            result[arms] = background[arms]
        elif np.min(current) < 0:
            receiving = rand.choice(outgoing)
            if np.any(incoming) and (np.all(resistance < R_max) or np.any((resistance == R_max) & incoming)):
                result[arms] = background[arms]
                result[4*cell + receiving] = R_max
    return result


def ChangeKFromFlow(u, thresh, K, K_backg, K_change_scheme='marbles_u', K_max=1, K_min=0.5, beta=0.0):
    """
    Change conductivities of full network given velocities
    This is done by dividing the network into cells
    and changing the K's cell by cell

    input:
    u               - [NEdges, 1] array of flow through edges
    thresh          - threshold of velocity that moves the marble and changes K, float
    K               - [NEdges] 2D cubic np.array of conductivities
    K_backg         - [NEdges] 2D cubic np.array of background conductivities, as if no marbles
    NGrid           - number of cells at each side of the network
    K_change_scheme - str, scheme for how to change conductivities due to u or p. default='marbles'
    K_max           - float, value of maximal conductivity, default=1
    K_min           - float, value of minimal conductivity, default=0.5
    beta            - float, vaule for conductivity change proportional to velocity squared, default=0.0
    
    output:
    K_nxt - [NEdges] 2D cubic np.array of conductivities for next iteration
    """
    K_nxt = copy.copy(K)

    # NCells = NGrid*NGrid  # total number of cells in network
    NCells = int(len(K_nxt)/4)  # total number of cells in network
    for i in range(NCells):  # change K's in every cell separately
        u_sub = u[4*i:4*(i+1)]  # velocities at particular cell
        K_sub = K[4*i:4*(i+1)]  # conductivities at particular cell
        if type(thresh) == np.ndarray:
            thresh_sub = thresh[4*i:4*(i+1)]
        else:
            thresh_sub = copy.copy(thresh)
        K_backg_sub = K_backg[4*i:4*(i+1)]  # background conductivities at particular cell
        # change K's at particular cell
        K_sub_nxt = ChangeKFromFlow_singleCell(u_sub, thresh_sub, K_sub, K_backg_sub, K_max, K_min, K_change_scheme)
        K_nxt[4*i:4*(i+1)] = K_sub_nxt  # put them in the right place at K_nxt
    return K_nxt


def ChangeKFromFlow_singleCell(u, thresh, K, K_backg, K_max, K_min, K_change_scheme):
    """
    Change conductivities of cell as a 2D cubic np.array sized 4
    u and K are sub vectors and matrices w/4 elements representing 4 edges of single cell

    input:
    u               - 1D np.array of flow through cell edges, 4 elements
    thresh          - threshold of velocity that moves the marble and changes K, float
    K               - [2, 2] 2D cubic np.array of conductivities
    K_backg         - [2, 2] 2D cubic np.array of background conductivities, as if no marbles
    K_max           - value of maximal conductivity
    K_min           - value of minimal conductivity
    K_change_scheme - str, scheme for how to change conductivities due to u or p. default='marbles_pressure'

    output:
    K_nxt - 2D cubic array of conductivities with 4 elements on diag for next iteration
    """

    if K_change_scheme == 'marbles_pressure':  # marbles move due to pressure difference delta_p
        delta_p = u / K  # pressure difference at edge
        p_thresh = thresh / K_max  # pressure difference threshold to move marble
        u_in_ind = np.where(delta_p>p_thresh)[0]  # all indices where u enters the cell at velocity 
                                                  # greater than threshold to move marble
        u_out_ind = np.where(u==min(u.T))[0]  # indices if minimal flow, possibly exiting the cell
    elif K_change_scheme == 'marbles_u':  # marbles move due to flow u
        u_in_ind = np.where(u>thresh)[0]  # all indices where u enters the cell at velocity 
                                          # greater than threshold to move marble
        u_out_ind = np.where(u==min(u.T))[0]  # indices if minimal flow, possibly exiting the cell

    K_nxt = copy.copy(K)
    # no flow exits the cell, it is a ground, don't put marble inside, else
    if np.min(u) < 0:  # an arm must carry outward flow to receive the bead
    #     continue
    # else:  # normal cell, not ground
        pick_u_out = [rand.choice(u_out_ind)]  # if two edges have exactly the same output flow,
                                                                   # choose random one
        # check if there is flow inwards in edge where marble is at. then it has to move
        cond1 = len(list(set(np.where(K==K_min)[0]) & set(u_in_ind)))>0  
        # cond2 = all(K == K_max)  # marble is in middle of cell (happens only at first simulation iteration)
        cond2 = all(K > K_min)  # marble is in middle of cell (happens only at first simulation iteration)
        cond3 = len(u_in_ind) != 0  # inflow too weak to move marble
        if (cond1 or cond2) and cond3:  # if flow moves marble from edge (1st cond) or middle (2nd cond), put lowest K there
        # if np.where(K==K_min)[0] == u_in or all(K == K_max):
            K_nxt = copy.copy(K_backg)
            K_nxt[pick_u_out] = K_min 
    return K_nxt


def ConstraintMatrix(NodeData, Nodes, GroundNodes, NN, EI, EJ,
                     node_sources: NDArray[np.float_] | None = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Builds constraint matrix,
    For constraints on node voltages: 1 at constrained node index, voltage at NN+1 index, for every row
    For ground nodes: 1 at ground node index, 0 else.

    Inputs:
    NodeData    = 1D array at length as "Nodes" corresponding to pressures at each node from "Nodes"
    Nodes       = 1D array of nodes that have a constraint
    GroundNodes = 1D array of nodes that have a constraint of ground (outlet)
    NN          = int, number of nodes in network
    EI          = 1D array of nodes at each edge beginning
    EJ          = 1D array of nodes at each edge ending corresponding to EI
    node_sources = optional source/force/current at every node, placed in the equilibrium part of f

    outputs:
    Cstr_full = 2D array sized [Constraints, NN + 1] representing constraints on nodes and edges.
                last column is value of constraint
                (p value of row contains just +1. pressure drop if row contains +1 and -1)
    Cstr      = 2D array without last column
                (which is f from Rocks and Katifori 2018 https://www.pnas.org/cgi/doi/10.1073/pnas.1806790116)
    f         = constraint vector (from Rocks and Katifori 2018)
    """
    # ground nodes
    csg = len(GroundNodes)
    idg = arange(csg)
    CStr = zeros([csg, NN+1])
    CStr[idg, GroundNodes] = +1.
    CStr[:, NN] = 0

    # constrained node pressures
    if len(Nodes):
        csn = len(Nodes)
        idn = arange(csn)
        SN = zeros([csn, NN+1])
        SN[idn, Nodes] = +1.
        SN[:, NN] = NodeData
        CStr = np.r_[CStr, SN]

    # to not lose functionality in the future if I want to add pressure constraint directly on Edges
    Edges = array([])
    EdgeData = array([])

    # constrained edge pressure drops
    if len(Edges):
        cse = len(Edges)
        ide = arange(cse)
        SE = zeros([cse, NN+1])
        SE[ide, EI[Edges]] = +1.
        SE[ide, EJ[Edges]] = -1.
        SE[:, NN] = EdgeData
        CStr = np.r_[CStr, SE]

    # last column of CStr is vector f
    f = zeros([NN + len(CStr), 1])
    if node_sources is not None:
        sources = np.asarray(node_sources, dtype=float).reshape(-1)
        if sources.size != NN:
            raise ValueError(f"node_sources has {sources.size} entries; expected NN={NN}")
        f[:NN, 0] = sources
    f[NN:, 0] = CStr[:, -1]

    return CStr, CStr[:, :-1], f


# # NOT IN USE


# def K_sum_vec(NE: int, EI: NDArray[np.int_], EJ: NDArray[np.int_], R: NDArray[np.float_]) -> NDArray[np.float_]:

#     """
#     Compute the sum of conductances (1/R) connected to each output node.
#     Needed for denomenator in the proper Adaline algorithm.

#     Parameters:
#     - NE: int
#         Number of edges in the network.
#     - EI: NDArray[np.int_]
#         Array of start node indices for each edge.
#     - EJ: NDArray[np.int_]
#         Array of end node indices for each edge.
#     - R: NDArray[np.float_]
#         Array of resistances for each edge.

#     Returns:
#     - K_sum_ij: NDArray[np.float_]
#         Array where each element contains the sum of conductances connected to the corresponding output node.
#     """

#     K_sum_ij = np.zeros(NE)
#     for i, node in enumerate(EJ):
#         K_sum_ij[i] = np.sum(1/R[EJ == node]) + np.sum(1/R[EI == node])
#     return K_sum_ij
