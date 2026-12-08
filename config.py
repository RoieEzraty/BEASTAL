"""Configuration for a resistor-network training experiment."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray


# -----------------------------
# Relevant to all
# -----------------------------

# R_UPDATE = "deltaR_NTC"
# R_UPDATE = "deltaR_propto_dp_nonlin"
# R_UPDATE = "deltaR_propto_dp"
R_UPDATE = "beads"
# R_UPDATE = "grad_desc"

GRAD_DESC_USE: str = 'K'  # caluclate GD through conductances K
# GRAD_DESC_USE: str = 'R'  # caluclate GD through resistances R

# -----------------------------
# Networ Structure
# -----------------------------

@dataclass(frozen=True)
class StructureConfig:
    """Network topology and boundary-node configuration."""

    # net_type: str = "FC"
    net_type: str = "beads"
    # net_type: str = "PC"
    net_height: int = 12
    net_length: int = 12
    Nin: int = 2
    Nout: int = 3
    Ninter: int = 0
    in_nodes: NDArray[np.int_] = field(default_factory=lambda: np.array([], dtype=np.int_))
    out_nodes: NDArray[np.int_] = field(default_factory=lambda: np.array([], dtype=np.int_))
    add_ground: bool = True
    frozen_ground: bool = False
    rand_seed: int = 35
    input_output_type: str = "corners"  # beads: inset corners for Nin+Nout <= 3, otherwise inputs left, outputs middle, ground right; or "random"

# -----------------------------
# User Variables
# -----------------------------

@dataclass(frozen=True)
class VariablesConfig:
    """Physical update-rule parameters."""

    R_update: str = R_UPDATE
    gamma: NDArray[np.float_] = field(default_factory=lambda: np.array([1.0]))
    R_max: float = 2.0
    R_min: float = 0.02
    hysteresis: float = 0.0
    decay_R: float = 2e-3
    normalize_step: bool = False
    eta: float = 0.1  # nudge_outputs: fraction of the measured-to-target output voltage difference

    # NTC variables
    k_B: float = 1.380649e-23  # Boltzmann constant [J/K] for Johnson-Nyquist thermal noise
    # f_cutoff: float = 300e6  # [Hz] cutoff frequency due to parasitic capacitance, for Johnson-Nyquist thermal noise
    # f_cutoff: float = 0  # [Hz] cutoff frequency due to parasitic capacitance, for Johnson-Nyquist thermal noise
    add_thermal_noise: bool = True  # add Johnson-Nyquist thermal noise to the edge currents
    C: float = 1e-18  # [F] parasitic capacitance, for Johnson-Nyquist thermal noise
    # B: float = 4100  # [K]
    # R_25: float = 1000.0 # [Ohm] Resistance at 25°C
    # # ROIE GET BACK To B57421V2102H062
    # NTC_type: str = "104BH102HT1"  # NTC resistor type
    # NTC_type: str = "103EH101HT1"  # NTC resistor type
    # NTC_type: str = "NTCG103JF103FT1A"  # NTC resistor type
    NTC_type: str = "B57421V2102H062"  # NTC resistor type
    # NTC_g_type: str = "104BH102HT1"  # NTC resistor type for ground resistor
    # NTC_g_type: str = "103EH101HT1"  # NTC resistor type for ground resistor
    # NTC_g_type: str = "NTCG103JF103FT1A"  # NTC resistor type for ground resistor
    NTC_g_type: str = "B57421V2102H062"  # NTC resistor type for ground resistor
    T_room: float = 298.15  # [K]
    # noise_to_B: float = 20.0  # [K]
    noise_to_B: float = 0.0  # [K]
    noise_to_R_25: float = 0.0  # [Ohm]
    # dt_upper: float = 0.04  # [s] waiting time at the beginning of training
    dt_upper: float = 0.01 # [s] waiting time at the beginning of training
    dt_lower: float = 0.01  # [s] waiting time at the end of training
    # dt_upper: float = 100.0
    # dt_lower: float = 10  # [s] waiting time at the end of training
    euler_steps: int = 40  # steps during euler ODE solver.
    maximal_current: float = 1e-3  # [A]

    # For numerically calculating GD
    grad_desc_use: str = GRAD_DESC_USE
    dK_step: float = 1e-8
    dR_step: float = 1e-4

# -----------------------------
# Networkx python instance
# -----------------------------

@dataclass(frozen=True)
class NetworkxNetConfig:
    """Network plot geometry."""

    scale: float = 50.0
    squish: float = 0.01

# -----------------------------
# External Supervisor parameters
# -----------------------------

@dataclass(frozen=True)
class SupervisorConfig:
    """Dataset and training-loop configuration."""

    # control: str = "current"  # "pressure" or "current" controlled
    control: str = "pressure"  # "pressure" or "current" controlled
    task_type: str = "Regression"
    dataset_type: str = "alternating ones"
    # dataset_type: str = "random uniform"
    if R_UPDATE == "deltaR_NTC":
        if control == "pressure":
            # training_scheme: str = "BEASTAL_NTC"
            training_scheme: str = "BEASTAL"
        elif control == "current":
            training_scheme: str = "BEASTAL_NTC"
            # training_scheme: str = "DFA"
            # training_scheme: str = "clamp_outputs"
            # training_scheme: str = "nudge_outputs"
            # training_scheme: str = "partial_loss_NTC"
            # training_scheme: str = "grad_desc"
            # training_scheme: str = "PIECETAL_NTC"
    elif R_UPDATE == "grad_desc":
        training_scheme: str = "grad_desc"
    else:
        training_scheme: str = "BEASTAL"
    # training_scheme: str = "Adjoint_pressure_noIn"
    # training_scheme: str = "Adjoint_current_noIn"
    # training_scheme: str = "Adjoint_pressure"
    batch_size: int = 1
    iterations: int = 20  # training steps

    # CHEATINGS
    cheat_know_R_in_evolution: bool = False  # FALSE for BEASTAL, TRUE for grad_desc
    cheat_know_R_in_grad_loss: bool = False  # FALSE for BEASTAL, TRUE for grad_desc
    cheat_access_all_edges: bool = False  # FALSE for BEASTAL, TRUE for grad_desc

    # NTC specific
    cap_Q: bool = True
    # # ROIE GET BACK TO 100C
    T_max: float = 373.15  # 100C
    
    if R_UPDATE in ["deltaR_NTC", "grad_desc"]:
        if control == "pressure":
            alpha = 8.0  # deltaR_NTC
            # alpha = 0.5  # deltaR_NTC
        else:
            if training_scheme == 'grad_desc':
                if GRAD_DESC_USE == "R":
                    alpha = 1.0 * 1000.0**2
                else:  # GRAD_DESC_USE == "K"
                    # alpha = 2.0 / 1000
                    alpha = 0.02 / 1000
            else:
                # alpha = 0.02 # deltaR_NTC
                if GRAD_DESC_USE == "R":
                    alpha = 1.0 * 1000.0**2
                else:  # GRAD_DESC_USE == "K"
                    # # ROIE GET BACK TO 0.8/1000
                    alpha = 1.0 / 1000
                    # alpha = 0.1 / 1000
                    # alpha = 20.0 / 1000
                    # alpha = 0.02  # deltaR_NTC
        beta = 0  # added inside the update rule for constant shift
        # initial_T = 1.00 * VariablesConfig.T_room + 50
        # initial_T = 1.00 * VariablesConfig.T_room + 0
        initial_T = 1.01 * VariablesConfig.T_room + 0
    elif training_scheme == "BEASTAL":
        if control == "current":
            alpha: float = 1.0  # deltaR_propto_deltap
        else:
            alpha: float = 0.65  # deltaR_propto_deltap
    elif training_scheme == "Adjoint_current_noIn":
        alpha: float = 0.08   # Adjoint
    
    alpha_scale_nonlin: float = 20.0 * batch_size**(1/2.7)
    # alpha_scale_nonlin: float = 62.0
    # alpha_scale_nonlin: float = 7.15 * batch_size**(1/3)
    use_p_tag: bool = False
    # stay_sample: int = int(iterations/16)
    stay_sample_max: int = 1
    stay_sample_min: int = 1    
    # normalize_loss: bool = R_UPDATE in {
    #     "deltaR_propto_dp_nonlin",
    #     "deltaR_propto_dp_nonlin_decay",
    # }
    # normalize_loss = True
    normalize_loss = False
    supress_prints: bool = True
    measure_accuracy_every: int = 15
    # anneal_alpha: bool = True
    anneal_alpha: bool = False
    anneal_dt: bool = False
    # anneal_dt: bool = True
    # anneal_stay_sample: bool = True
    anneal_stay_sample: bool = False
    # T_annealing: float = 0.75
    T_annealing: float = 0.095
    include_Power: bool = False
    access_interNodes: bool = False
    noise_to_extra: bool = False
    loss_type: str = "MSE"
    print_every: int = iterations
    calculate_cosine_sim: bool = R_UPDATE != "beads"
    calculate_every: int = int(iterations/10) if iterations > 10 else 1
    plot_every: int = calculate_every

    # M_values: NDArray[np.float_] = field(default_factory=lambda: np.array([2 / 4, 1 / 4, 0.1, 0.35, 0.75, 0.04]))
    M_type: str = "random"  # "random" or "teacher_net"; explicit M_values override this choice
    # # ROIE GET BACK TO TEACHER
    # M_type: str = "teacher_net"  # "random" or "teacher_net"; explicit M_values override this choice
    M_values: NDArray[np.float_] | None = None
    # M_values: NDArray[np.float_] | None = field(default_factory=lambda: np.array([0.1, 0.5]))
    # normalize_M: bool = False
    normalize_M: bool = True
    normalize: float = 0.75
    # normalize: float = 1-1/6
    random_state_M: int = 45
    random_state: int = 53
    DFA_seed: int = 42

# -----------------------------
# State parameters
# -----------------------------

@dataclass(frozen=True)
class StateConfig:
    """Initial network-state configuration."""

    R_vec_i: NDArray[np.float_] = field(default_factory=lambda: np.ones(6))
    # R_noise: float = 0.1
    R_noise: float = 0.0

# -----------------------------
# One config class to rule them all
# -----------------------------

@dataclass(frozen=True)
class ExperimentConfig:
    """Top-level grouping of all experiment configuration sections."""

    Variabs: VariablesConfig = field(default_factory=VariablesConfig)
    Strctr: StructureConfig = field(default_factory=StructureConfig)
    NET: NetworkxNetConfig = field(default_factory=NetworkxNetConfig)
    Sprvsr: SupervisorConfig = field(default_factory=SupervisorConfig)
    State: StateConfig = field(default_factory=StateConfig)


CFG = ExperimentConfig()
