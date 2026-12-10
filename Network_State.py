from __future__ import annotations
import numpy as np
import copy
from dataclasses import replace

from typing import Tuple, List
from numpy import array, zeros
from numpy.typing import NDArray
from typing import TYPE_CHECKING, Callable, Union, Optional

import functions, solve, matrix_functions
import statistical_analysis as statistics
from config import ExperimentConfig

if TYPE_CHECKING:
    from User_Variables import User_Variables
    from Supervisor_Class import Supervisor
    from Big_Class import Big_Class
    from Network_Structure import Network_Structure


# ===================================================
# Class - network state variables
# ===================================================


class Network_State:
    """
    Class with variables that hold information of state of network.
    what ends with _in_t holds all time instances of the variable, each list index is different t
    what ends w/out _in_t is at current time instance self.t
    """
    def __init__(self, config: ExperimentConfig, BigClass: "Big_Class") -> None:
        super().__init__()
        Strctr = BigClass.Strctr
        self.initial_R: NDArray[np.float_] = np.asarray(config.State.R_vec_i, dtype=float).copy()
        self.t: int = 0  # number of calculated training updates
        self.p: NDArray[np.float_] = array([])  # pressure
        self.u: NDArray[np.float_] = array([])  # flow rate
        self.f_cutoff: NDArray[np.float_] = np.zeros(Strctr.NE, dtype=float)
        self.thermal_current_noise: NDArray[np.float_] = np.zeros(Strctr.NE, dtype=float)
        self.thermal_voltage_noise: NDArray[np.float_] = np.zeros(Strctr.NE, dtype=float)
        self.delta_p: NDArray[np.float_] = np.zeros(Strctr.NE, dtype=float)

        # "measurement" modality
        self.inter_in_t: List[NDArray[np.float_]] = []  # pressure at intermediate nodes (not input/output) in time
        self.output_in_t: List[NDArray[np.float_]] = []  # pressure at outputs in time
        self.p_in_t: List[NDArray[np.float_]] = []  # measured pressures on all physical nodes in time during measurement modality
        self.p_update_in_t: List[NDArray[np.float_]] = []  # "" during update modality
        self.extraOutput_in_t: List[NDArray[np.float_]] = []  # pressure at additional outputs, loss not calculated
        self.T_in_t: List[NDArray[np.float_]] = []  # NTC edge temperatures in time

        if BigClass.Sprvsr.training_scheme in {'Adjoint_current_noIn', 'Adjoint_pressure_noIn', 'Adjoint_pressure'}:
            self.p_adjoint: NDArray[np.float_] = array([])  # latest pressures during adjoint pass
            self.u_adjoint: NDArray[np.float_] = array([])  # latest edge flows during adjoint pass
            self.p_adjoint_in_t: List[NDArray[np.float_]] = []  # measured pressures on all physical nodes in time during adjoint pass
        elif BigClass.Sprvsr.training_scheme in {"DFA"}:
            rng_DFA = np.random.default_rng(seed=config.Sprvsr.DFA_seed)
            if BigClass.Variabs.R_update == "deltaR_NTC":
                initial_temperature = BigClass.Sprvsr.initial_T
                maximal_temperature = BigClass.Sprvsr.T_max
                half_range = (maximal_temperature - initial_temperature)/2
                self.random_T = rng_DFA.normal(loc=initial_temperature + half_range, scale=half_range, size=(BigClass.Strctr.NE))
                self.random_T = np.clip(self.random_T, initial_temperature, maximal_temperature)
                self.random_R = self.R_from_T(BigClass, self.random_T)
            else:  # user speficied initial resistances
                self.random_R = rng_DFA.normal(loc=1.0, scale=1.0, size=(BigClass.Strctr.NE))
                self.random_R = np.clip(self.random_R, 0, 100)

        if Strctr.net_type == 'beads' and BigClass.Sprvsr.control == 'pressure':
            from Network_Structure import Network_Structure
            fict_config = replace(config, Strctr=replace(config.Strctr, net_type='FC', Ninter=0))
            fict_structure = Network_Structure(fict_config)
            fict_structure.build_incidence()
            fict_structure.build_inverse_incidence()
            BigClass.add_Strctr_fict(fict_structure)
        Strctr_FC = BigClass.Strctr_fict if Strctr.net_type == 'beads' and BigClass.Sprvsr.control == 'pressure' else Strctr
        BigClass.Sprvsr.reset_training_history(Strctr, Strctr_FC=Strctr_FC)
        self.hysteresis: NDArray[np.float_] = np.zeros(Strctr.NE, dtype=float)
        self.Power_norm: float = 0.0
        self.Power_norm_in_t: List[float] = []  # Power dissipation in whole network, normalized by inputs
        # Other sizes that make problems sometimes
        self.extraInput: NDArray[np.float_] = copy.copy(BigClass.Sprvsr.extraInput_update_in_t[-1])

    def initiate_resistances(self, BigClass: "Big_Class", R_vec_i: Optional[NDArray[np.float_]] = None,
                             add_noise: Optional[float] = 0.0) -> None:
        """
        After using build_incidence, initiate resistances

        inputs:
        BigClass - class instance including User_Variables, Network_Structure instances, etc.
        R_vec_i  - optional initial resistances, array of size [NE,]

        For the NTC rule, all edges start at the resistance corresponding to
        ``initial_temperature`` below; supplied resistance and noise are ignored.
        Beads start at the cell centers, with R_min on every edge; supplied resistance and noise are ignored.
        """
        if BigClass.Variabs.R_update == "deltaR_NTC":
            BigClass.Variabs.dt = BigClass.Variabs.dt_upper
            BigClass.Sprvsr.dt_in_t.fill(BigClass.Variabs.dt_upper)
            initial_temperature = BigClass.Sprvsr.initial_T
            initial_resistance = self.R_from_T(BigClass, initial_temperature)
            self.R_in_t = [np.broadcast_to(initial_resistance, BigClass.Strctr.NE).astype(float).copy()]
        elif BigClass.Variabs.R_update == 'beads':
            self.R_in_t = [np.full(BigClass.Strctr.NE, BigClass.Variabs.R_min, dtype=float)]
        elif R_vec_i is not None:  # user speficied initial resistances
            if np.size(R_vec_i) != BigClass.Strctr.NE:
                print('R_vec_i has wrong size, initializing all ones')
                self.R_in_t: List[NDArray[np.float_]] = [np.ones((BigClass.Strctr.NE), dtype=float)]
            else:
                self.R_in_t = [R_vec_i]
        else:
            if np.size(self.initial_R) == BigClass.Strctr.NE:
                self.R_in_t = [self.initial_R.copy()]
            else:
                self.R_in_t = [np.ones(BigClass.Strctr.NE, dtype=float)]

        if add_noise and BigClass.Variabs.R_update not in {"deltaR_NTC", "beads"}:
            self.R_in_t[0] += np.random.normal(loc=0.0, scale=add_noise, size=BigClass.Strctr.NE)

        if BigClass.Variabs.R_update == 'beads':
            BigClass.Strctr.R_25 = self.R_in_t[0].copy()  # fixed initial-resistance reference for current-controlled BEASTAL

        if BigClass.Variabs.R_update == "deltaR_NTC":
            self.T_in_t = [np.asarray(self.T_from_R(BigClass, self.R_in_t[0]), dtype=float).copy()]
        else:
            self.T_in_t = []

        # self.R_in_t[0] = 10*self.R_in_t[0]
        # resistances for bead net as if w/out beads
        self.R_backg: NDArray[np.float_] = BigClass.Variabs.R_min * np.ones(BigClass.Strctr.NE)

    def initiate_accuracy_vec(self, BigClass: "Big_Class") -> None:
        """
        For classification task, initiate array for accuracy with length=iteration/measure_accuracy_every

        inputs:
        BigClass               - class instance including User_Variables, Network_Structure instances, etc.
        measure_accuracy_every - measure accuracy every # steps, user input
        """
        measure_accuracy_every = BigClass.Sprvsr.measure_accuracy_every
        accuracy_size = int(np.floor(BigClass.Sprvsr.iterations/measure_accuracy_every))
        self.accuracy_in_t: NDArray[np.float_] = zeros(accuracy_size)
        self.t_for_accuracy: NDArray[np.int_] = zeros(accuracy_size, dtype=np.int_)

    def draw_input_and_desired(self, Sprvsr: "Supervisor", i: int, noise_to_extra: Optional[bool] = False,
                              modality: Optional[str] = "measure") -> None:
        """
        Every time step, draw random input pressures and calculate the desired output given input

        inputs:
        Variabs        - User_Variables class
        i              - int, iteration #
        noise_to_extra - bool, whether to add noise to p on extra nodes
        modality       - str, "measure" for measurement modality where outputs are measured
                              "update" for update modality where outputs are constained
                              and after which resistances change

        outputs
        input_drawn: np.ndarray sized [Nin,], input pressures
        desired: np.ndarray sized [Nout,], desired output defined by the task M*p_input
        """
        # draw  input from train or test sets
        if modality in {'measure_for_accuracy', 'measure_test'}:
            self.input_drawn: NDArray[np.float_] = copy.copy(Sprvsr.X_test[i % np.shape(Sprvsr.X_test)[0]])
        else:
            self.input_drawn = copy.copy(Sprvsr.X_train[i % np.shape(Sprvsr.X_train)[0]])

        # draw noise if needed
        if noise_to_extra:
            self.extraInput += Sprvsr.noise_in[i % np.shape(Sprvsr.noise_in)[0]]
            self.extraOutput: NDArray[np.float_] = copy.copy(self.extraOutput_in_t[-1])
            self.extraOutput += Sprvsr.noise_out[i % np.shape(Sprvsr.noise_out)[0]]
            self.inter: NDArray[np.float_] = copy.copy(self.inter) + \
                Sprvsr.noise_inter[i % np.shape(Sprvsr.noise_inter)[0]]

        # calculate desired output from train or test sets
        if Sprvsr.task_type == 'Iris_classification':
            if modality in {'measure_for_accuracy', 'measure_test'}:
                self.desired: NDArray[np.float_] = \
                    np.matmul(Sprvsr.y_test[i % np.shape(Sprvsr.X_test)[0]], self.targets_mat)
            else:
                self.desired = \
                    np.matmul(Sprvsr.y_train[i % np.shape(Sprvsr.X_train)[0]], self.targets_mat)
        else:
            self.desired = Sprvsr.y_test[i % len(Sprvsr.X_test)] if modality in {'measure_for_accuracy', 'measure_test'} else Sprvsr.y_train[i % len(Sprvsr.X_train)]

        # append to arrays in time
        if modality in {'measure_for_accuracy', 'measure_test'}:  # don't add test measurements to training histories
            pass
        else:
            Sprvsr.input_drawn_in_t.append(self.input_drawn)
            Sprvsr.extraInput_in_t.append(self.extraInput)
            Sprvsr.desired_in_t.append(self.desired)

        # optionally print to user
        if not Sprvsr.supress_prints:
            print('input_drawn', self.input_drawn)
            # print('extraInput', self.extraInput)
            print('desired output=', self.desired)

    def draw_p_means_Iris(self, Sprvsr: "Supervisor", i: int) -> None:
        """
        Draw input pressure as mean value of every class of Iris dataset.

        inputs:
        Variabs - User_Variables class
        i       - int, iteration # rangin {0-2}

        outputs
        input_drawn: np.ndarray sized [Nin,], input pressures
        """
        self.input_drawn = Sprvsr.means[i]

    def assign_targets_Iris(self, BigClass: "Big_Class") -> None:
        """
        Compute and assign class-specific output targets for the Iris classification task.

        For each of the 3 Iris classes:
        - Computes the mean of the input data belonging to that class.
        - Simulates the network flow for that class-specific input mean.
        - Stores the resulting output as the target for that class.

        Parameters
        ----------
        BigClass - class instance including User_Variables, Network_Structure instances, etc.
        """
        targets_mat: NDArray[np.float_] = zeros([3, 3], dtype=np.float_)
        for j in range(3):  # go over all 3 Iris classes
            self.draw_p_means_Iris(BigClass.Sprvsr, j)  # compute class-mean input for class j
            self.solve_flow_given_modality(BigClass, "measure_for_mean")  # simulate without changing resistances
            targets_mat[j] = self.output  # The new target is the outputs of the mean input
        self.targets_mat: NDArray[np.float_] = targets_mat  # save into targets_mat array

        # optionally print to user
        if not BigClass.Sprvsr.supress_prints:
            print('targets_mat', self.targets_mat)

    def solve_flow_given_modality(self, BigClass: "Big_Class", modality: str, control: Optional[str] = None,
                                  noise_to_extra: Optional[bool] = False, access_inters: Optional[bool] = False) -> None:
        """
        Calculates the constraint matrix Cstr, then solves the flow,
        using functions from functions.py and solve.py,
        given the modality variable.

        inputs:
        BigClass - class instance including User_Variables, Network_Structure instances, etc.
        modality - string stating the modality type: "measure" for no constraint on outputs
                                                     "measure_for_mean" for outputs of mean of Iris class
                                                     "measure_for_accuracy" for outputs of mean of Iris class
                                                     "measure_test" for deterministic evaluation without noise or training-history writes
                                                     "adjoint" for the current-driven intermediate state
                                                     "update" for the resistance-evolving boundary conditions
                                                     "same_BCs" to re-solve with the latest constraint matrix
        control        - optional boundary-control override; defaults to BigClass.Sprvsr.control
        noise_to_extra - optional bool, whether to add noise to p on extra nodes
        access_inters  - optional bool, whether to change pressure in inter nodes

        outputs:
        p - pressure at every node under the specific BC, after convergence while allowing conductivities to change
        u - flow at every edge under the specific BC, after convergence while allowing conductivities to change
        """
        control = BigClass.Sprvsr.control if control is None else control
        if modality == "update" and BigClass.Sprvsr.training_scheme in {"clamp_outputs", "nudge_outputs"}:
            control = "pressure"  # Clamp voltages during update, including after current-controlled measurements.
        if modality == "same_BCs":
            if not hasattr(self, "CstrTuple"):
                raise ValueError("Cannot re-solve the flow before boundary conditions have been set")

        def source_vector(*node_value_pairs: tuple[NDArray[np.int_], NDArray[np.float_]]) -> NDArray[np.float_]:
            """Assemble prescribed node currents in a vector aligned with the physical nodes."""
            sources = np.zeros(BigClass.Strctr.NN, dtype=float)
            for nodes, values in node_value_pairs:
                node_indices = np.asarray(nodes, dtype=int).reshape(-1)
                source_values = np.asarray(values, dtype=float).reshape(-1)
                if node_indices.size != source_values.size:
                    raise ValueError(f"Current data has {source_values.size} values for {node_indices.size} nodes")
                sources[node_indices] = source_values
            return sources

        empty_nodes = np.array([], dtype=int)
        empty_values = np.array([], dtype=float)

        # Calculate pressure p and flow u
        # Select nodes and pressure data based on modality
        nodes_tuple: functions.NodeArrays
        nodeData_tuple: functions.NodeDataArrays
        node_sources: Optional[NDArray[np.float_]] = None
        if modality in {'measure', 'measure_for_mean', 'measure_for_accuracy', 'measure_test'}:
            if control == "pressure" and noise_to_extra:
                nodes_tuple = (BigClass.Strctr.input_nodes_arr, BigClass.Strctr.extraInput_nodes_arr,
                               BigClass.Strctr.ground_nodes_arr, BigClass.Strctr.inter_nodes_arr)
                nodeData_tuple = (self.input_drawn, self.extraInput, self.inter)
            elif control == "pressure":
                nodes_tuple = (BigClass.Strctr.input_nodes_arr, BigClass.Strctr.extraInput_nodes_arr,
                               BigClass.Strctr.ground_nodes_arr)
                nodeData_tuple = (self.input_drawn, self.extraInput)
            else:
                nodes_tuple = (empty_nodes, empty_nodes, BigClass.Strctr.ground_nodes_arr)
                nodeData_tuple = (empty_values, empty_values)
                node_sources = source_vector((BigClass.Strctr.input_nodes_arr, self.input_drawn),
                                             (BigClass.Strctr.extraInput_nodes_arr, self.extraInput))
                if noise_to_extra:
                    nodes_tuple += (BigClass.Strctr.inter_nodes_arr,)
                    nodeData_tuple += (self.inter,)
        elif modality == 'adjoint':
            nodes_tuple = (np.array([], dtype=int),
                           np.array([], dtype=int),
                           BigClass.Strctr.ground_nodes_arr,
                           BigClass.Strctr.output_nodes_arr,
                           np.array([], dtype=int))
            if control == "pressure":
                nodeData_tuple = (np.array([], dtype=float),
                                  np.array([], dtype=float),
                                  np.asarray(BigClass.Sprvsr.adjoint_injection, dtype=float),
                                  np.array([], dtype=float))
            else:
                nodeData_tuple = (empty_values, empty_values)
                nodes_tuple = (empty_nodes, empty_nodes, BigClass.Strctr.ground_nodes_arr)
                node_sources = source_vector((BigClass.Strctr.output_nodes_arr,
                                              np.asarray(BigClass.Sprvsr.adjoint_injection, dtype=float)))
        elif modality == 'update':
            training_scheme = BigClass.Sprvsr.training_scheme
            no_input_schemes = {'Adjoint_current_noIn', 'Adjoint_pressure_noIn'}
            inters = ((BigClass.Sprvsr.access_interNodes or access_inters) and training_scheme not in no_input_schemes
                      and training_scheme not in {'Adjoint_pressure', 'clamp_outputs', 'nudge_outputs'})

            if training_scheme in no_input_schemes:
                latest_update_values = (np.asarray(BigClass.Sprvsr.update_vec, dtype=float),)
            elif training_scheme == 'Adjoint_pressure':
                update_vec = np.asarray(BigClass.Sprvsr.update_vec, dtype=float).reshape(-1)
                if update_vec.size != BigClass.Strctr.NN:
                    raise ValueError("Adjoint_pressure calc_update_vals_vec must produce an update_vec sized NN")
                latest_update_values = (update_vec,)
            else:  # BEASTAL etc
                latest_update_values = (BigClass.Sprvsr.input_update_in_t[-1], BigClass.Sprvsr.extraInput_update_in_t[-1],
                                        BigClass.Sprvsr.output_update_in_t[-1], BigClass.Sprvsr.extraOutput_update_in_t[-1],
                                        BigClass.Sprvsr.inter_update_in_t[-1])
            update_values = latest_update_values

            if training_scheme == 'Adjoint_current_noIn':
                nodes_tuple = (np.array([], dtype=int), np.array([], dtype=int), BigClass.Strctr.ground_nodes_arr)
                nodeData_tuple = (np.array([], dtype=float), np.array([], dtype=float))
                node_sources = update_values[0]
            elif training_scheme == 'Adjoint_pressure_noIn':
                nodes_tuple = (np.array([], dtype=int), np.array([], dtype=int), BigClass.Strctr.ground_nodes_arr,
                               BigClass.Strctr.output_nodes_arr, np.array([], dtype=int))
                nodeData_tuple = (np.array([], dtype=float), np.array([], dtype=float),
                                  update_values[0][BigClass.Strctr.output_nodes_arr], np.array([], dtype=float))
            elif training_scheme == 'Adjoint_pressure':
                nodes_tuple = (BigClass.Strctr.input_nodes_arr, np.array([], dtype=int), BigClass.Strctr.ground_nodes_arr,
                               BigClass.Strctr.output_nodes_arr, np.array([], dtype=int))
                nodeData_tuple = (update_values[0][BigClass.Strctr.input_nodes_arr], np.array([], dtype=float),
                                  update_values[0][BigClass.Strctr.output_nodes_arr], np.array([], dtype=float))
            else:  # BEASTAL etc
                if control == "pressure":
                    nodes_tuple = (BigClass.Strctr.input_nodes_arr, BigClass.Strctr.extraInput_nodes_arr,
                                   BigClass.Strctr.ground_nodes_arr, BigClass.Strctr.output_nodes_arr,
                                   BigClass.Strctr.extraOutput_nodes_arr)
                    nodeData_tuple = update_values[:4]  # inputs, extrainputs, outputs, extraoutputs, without inters
                else:
                    # In current control all accessible update nodes are sources; only ground fixes the voltage gauge.
                    nodes_tuple = (empty_nodes, empty_nodes, BigClass.Strctr.ground_nodes_arr)
                    nodeData_tuple = (empty_values, empty_values)
                    node_sources = source_vector((BigClass.Strctr.input_nodes_arr, update_values[0]),
                                                 (BigClass.Strctr.extraInput_nodes_arr, update_values[1]),
                                                 (BigClass.Strctr.output_nodes_arr, update_values[2]),
                                                 (BigClass.Strctr.extraOutput_nodes_arr, update_values[3]))

            if inters:
                if control == "current":
                    node_sources += source_vector((BigClass.Strctr.inter_nodes_arr, update_values[4]))
                else:
                    nodes_tuple += (BigClass.Strctr.inter_nodes_arr,)
                    nodeData_tuple += (update_values[4],)  # update_values[4] is just the inters
        elif modality != 'same_BCs':
            raise ValueError(f"Unknown modality: {modality}")

        # Constraint matrix given constrained nodes and values
        self.CstrTuple: Tuple[NDArray[np.float_], NDArray[np.float_], NDArray[np.float_]]
        if modality != 'same_BCs':
            self.CstrTuple = functions.setup_constraints_given_pin(nodes_tuple, nodeData_tuple, BigClass.Strctr.NN,
                                                                   BigClass.Strctr.EI, BigClass.Strctr.EJ,
                                                                   node_sources=node_sources)

        # R to K
        self.K_vec: NDArray[np.float_]  # type hint conductivities
        self.K_vec = matrix_functions.K_from_R(self.R_in_t[-1])  # calculate conductivities

        self.p, self.u = solve.solve_flow(BigClass.Strctr, self.CstrTuple, self.K_vec)
        if BigClass.Variabs.R_update == 'beads':
            # # CODEX STYLE
            # Narms = 4 * BigClass.Strctr.net_height * BigClass.Strctr.net_len
            # u_new = copy.copy(self.u)
            # for _ in range(8):
            #     K_vec_effective = copy.copy(self.K_vec)
            #     K_vec_effective[:Narms] = np.where(u_new[:Narms] > 0, 1/BigClass.Variabs.R_min, self.K_vec[:Narms])
            #     p_new, u_new = solve.solve_flow(BigClass.Strctr, self.CstrTuple, K_vec_effective)
            #     K_vec_effective_new = copy.copy(self.K_vec)
            #     K_vec_effective_new[:Narms] = np.where(u_new[:Narms] > 0, 1/BigClass.Variabs.R_min, self.K_vec[:Narms])
            #     if np.sum(np.abs(K_vec_effective-K_vec_effective_new)) < 1e-4:
            #         break
            # else:
            #     raise RuntimeError('Bead flow directions did not converge.')
            
            # ROIE STYLE
            u = copy.copy(self.u)
            for _ in range(8):	 # beads don't move, but effective K depends on flow direction. flow changes due to effective K, so iterate.
                # create effective conductivities if they are flow dependent
                K_eff = copy.copy(self.K_vec)
                K_eff[u>0] = 1/BigClass.Variabs.R_min
                p_nxt, u_nxt = solve.solve_flow(BigClass.Strctr, self.CstrTuple, K_eff)  # pressure and flow

                # break the loop since no changes will be measured in flow and K at end of next cycle
                if np.all((u_nxt>0) == (u>0)):
                    u = copy.copy(u_nxt)
                    break
                else:
                    u = copy.copy(u_nxt)

            # # continue from here
            self.p, self.u = p_nxt, u_nxt

        else:
            # self.p, self.u = solve.solve_flow(BigClass.Strctr, self.CstrTuple, self.K_vec)
            pass  # already solved above


        if modality != 'measure_test' and BigClass.Variabs.add_thermal_noise and BigClass.Variabs.R_update != 'beads':
            self.add_thermal_noise(BigClass)
        if modality == 'adjoint':
            self.p_adjoint = self.p.copy()
            self.u_adjoint = self.u.copy()
           
            self.p_adjoint_in_t.append(copy.copy(self.p_adjoint[:BigClass.Strctr.NN].ravel()))


        # add to State class variables
        if modality in {'measure', 'measure_for_mean', 'measure_for_accuracy', 'measure_test'}:
            self.inter = copy.copy(self.p[BigClass.Strctr.inter_nodes_arr].ravel())
            self.output: NDArray[np.float_] = copy.copy(self.p[BigClass.Strctr.output_nodes_arr].ravel())
            self.extraOutput = copy.copy(self.p[BigClass.Strctr.extraOutput_nodes_arr].ravel())

            # print
            if not BigClass.Sprvsr.supress_prints:
                # print('inter measured=', self.inter)
                print('output measured=', self.output)
                # print('extraOutput measured=', self.extraOutput)

            if modality == 'measure':  # Only save in time if measuring during training
                self.output_in_t.append(self.output)
                self.p_in_t.append(copy.copy(self.p[:BigClass.Strctr.NN].ravel()))
                self.extraOutput_in_t.append(self.extraOutput)
                self.inter_in_t.append(self.inter)
        elif modality == 'update':
            self.p_update_in_t.append(copy.copy(self.p[:BigClass.Strctr.NN].ravel()))

    def add_thermal_noise(self, BigClass: "Big_Class") -> None:
        """Add one Johnson-Nyquist draw per edge using its RC cutoff and derive the equivalent voltage noise."""
        R = 1/self.K_vec if BigClass.Variabs.R_update == 'beads' else np.asarray(self.R_in_t[-1], dtype=float)
        if BigClass.Variabs.R_update == "deltaR_NTC":
            T = self.T_from_R(BigClass, R)
        else:
            T = np.full(BigClass.Strctr.NE, BigClass.Variabs.T_room, dtype=float)
        self.f_cutoff = 1 / (2 * np.pi * R * BigClass.Variabs.C)
        current_variance = 4 * BigClass.Variabs.k_B * T * self.f_cutoff / R
        # if BigClass.Variabs.R_update == 'beads':
        #     Strctr = BigClass.Strctr
        #     degree = np.bincount(np.r_[Strctr.EI, Strctr.EJ], minlength=Strctr.NN)
        #     sealed_nodes = (degree == 1) & ~np.any(self.CstrTuple[1], axis=0) & (self.CstrTuple[2][:Strctr.NN, 0] == 0)
        #     sealed_edges = sealed_nodes[Strctr.EI] | sealed_nodes[Strctr.EJ]
        #     current_variance[sealed_edges] = 0
        self.thermal_current_noise = np.random.normal(0.0, np.sqrt(current_variance), BigClass.Strctr.NE)
        self.thermal_voltage_noise = self.thermal_current_noise * R
        self.u = np.asarray(self.u, dtype=float).reshape(-1) + self.thermal_current_noise
        self.delta_p = self.u * R

    def update_Rs(self, BigClass: "Big_Class") -> None:
        """
        Calculate and record the next resistances of all edges.

        The training loop calls this once per completed batch, after the
        sample gradients have been summed into one update-modality state.

        inputs:
        BigClass: Class instance containing User_Variables, Network_Structure, etc.

        outputs:
        R_vec  - [NE] array of resistivities
        """
        R_vec: NDArray[np.float_] = self.R_in_t[-1]
        history_length = len(self.R_in_t)
        delta_p: NDArray[np.float_] = self.u * np.where(self.u > 0, BigClass.Variabs.R_min, R_vec) if BigClass.Variabs.R_update == 'beads' else self.u * R_vec
        # delta_p: NDArray[np.float_] = np.matmul(BigClass.Strctr.DM, BigClass.State.p[:BigClass.Strctr.NN])  # same as u * R_vec

        # if hysteretic material - update only if new history. if not hysteretic, update for sure
        if BigClass.Variabs.hysteresis:
            BigClass.State.hysteresis += delta_p
            update_cond = ((BigClass.State.hysteresis > BigClass.Variabs.hyst_thresh) |
                           (BigClass.State.hysteresis < -BigClass.Variabs.hyst_thresh))
        else:
            update_cond = np.ones(BigClass.Strctr.NE, dtype=bool)

        if BigClass.Variabs.R_update in {'deltaR_propto_dp', 'deltaR_propto_dp_decay'}:  # delta_R propto p_in-p_out
            if BigClass.Sprvsr.cheat_access_all_edges:  # CHEATING - you can't access all edges
                delta_R = BigClass.Variabs.gamma*BigClass.Sprvsr.desired_update_Q * update_cond
            else:  # WHAT IT ACTUALLY SHOULD BE
                delta_R = BigClass.Variabs.gamma*delta_p * update_cond

            if BigClass.Variabs.normalize_step:
                delta_R_norm = BigClass.Sprvsr.alpha * delta_R / np.linalg.norm(delta_R)
                R_nxt: NDArray[np.float_] = self.R_in_t[-1] + delta_R_norm
            else:
                if BigClass.Variabs.R_update == 'deltaR_propto_dp_decay':  # update and add decay of resistance to 1
                    R_nxt = self.R_in_t[-1] + delta_R - BigClass.Variabs.decay*(self.R_in_t[-1] - 1)
                else:  # update regular
                    R_nxt = self.R_in_t[-1] + delta_R
            # Append to R_in_t
            self.R_in_t.append(np.clip(R_nxt, 1e-12, None))
        elif BigClass.Variabs.R_update == 'R_propto_dp':  # R propto p_in-p_out
            self.R_in_t.append(BigClass.Variabs.gamma * np.abs(delta_p))
            # self.R_in_t.append(BigClass.Variabs.gamma * delta_p)
        elif BigClass.Variabs.R_update == "R_propto_sqrt_dp":
            self.R_in_t.append(BigClass.Variabs.gamma * np.sqrt(np.abs(delta_p)))
        elif BigClass.Variabs.R_update == 'deltaR_propto_Q':  # delta_R propto flow Q
            self.R_in_t.append(R_vec + BigClass.Variabs.gamma * self.u)
        elif BigClass.Variabs.R_update == 'R_propto_Q':  # R propto flow Q
            self.R_in_t.append(BigClass.Variabs.gamma * self.u)
        elif BigClass.Variabs.R_update == 'R_propto_Q_exp':  # R propto flow Q
            R_max = copy.copy(BigClass.Variabs.R_max)
            R_min = copy.copy(BigClass.Variabs.R_min)
            R_bar: float = (R_max + R_min)/2.0
            u_0: float = 1 / (np.sqrt(BigClass.Strctr.NE) * R_bar)
            # R_nxt: float = R_max + (R_min - R_max) * np.exp(- self.u / u_0)
            R_nxt = R_max + (R_min - R_max) * np.exp(- np.abs(self.u) / u_0)
            self.R_in_t.append(BigClass.Variabs.gamma * R_nxt)
        elif BigClass.Variabs.R_update in {'deltaR_propto_dp_nonlin', 'deltaR_propto_dp_nonlin_decay'}:  # non linear rules 
            delta_R = BigClass.Variabs.gamma*(delta_p)**3 * update_cond
            if BigClass.Variabs.normalize_step:
                delta_R_norm = BigClass.Sprvsr.alpha * delta_R / np.linalg.norm(delta_R)
                R_nxt = self.R_in_t[-1] + delta_R_norm
            else:
                if BigClass.Variabs.R_update == 'deltaR_propto_dp_nonlin_decay':  # update and add decay of resistance to 1
                    R_nxt = self.R_in_t[-1] + delta_R - BigClass.Variabs.decay*(self.R_in_t[-1] - 1)
                else:
                    R_nxt = self.R_in_t[-1] + delta_R
            self.R_in_t.append(np.clip(R_nxt, 1e-12, None))
        elif BigClass.Variabs.R_update == 'deltaR_NTC':  # imitate NTC thermistor, delta_R propto -dp*Q
            self.R_in_t.append(R_vec.copy())  # working resistance state, updated and re-solved at every Euler step
            if BigClass.Sprvsr.control == 'pressure':
                T_nxt = self.evolve_NTC_temperature(BigClass, self.T_in_t[-1], delta_p=delta_p, 
                                                    euler_steps=BigClass.Variabs.euler_steps)
            else:  # current
                if BigClass.Sprvsr.cheat_access_all_edges:  # CHEATING - you can't access all edges and apply desired current
                    T_nxt = self.evolve_NTC_temperature(BigClass, self.T_in_t[-1], Q=BigClass.Sprvsr.desired_update_Q,
                                                        euler_steps=BigClass.Variabs.euler_steps, no_pinv=True)
                else: # WHAT IT ACTUALLY SHOULD BE
                    T_nxt = self.evolve_NTC_temperature(BigClass, self.T_in_t[-1], Q=self.u,
                                                        euler_steps=BigClass.Variabs.euler_steps)
            # # LEGACY FIXED-EDGE-DRIVE MODE: comment out the working-state append above and the re-solve block in
            # # evolve_NTC_temperature, then uncomment the next two lines.
            # R_nxt = self.R_from_T(BigClass, T_nxt)
            # self.R_in_t.append(R_nxt)
            self.T_in_t.append(T_nxt)
        elif BigClass.Variabs.R_update == 'grad_desc' and BigClass.Variabs.grad_desc_use == 'K':
            dcost_dK = BigClass.Sprvsr.grad_loss_over_batch  # [loss/K]
            delta_K = -BigClass.Sprvsr.alpha * dcost_dK
            K_vec = matrix_functions.K_from_R(self.R_in_t[-1])
            K_vec_nxt = np.clip(K_vec + delta_K, 1e-12, None)
            R_nxt = 1/K_vec_nxt
            if BigClass.Variabs.normalize_step:
                delta_R = R_nxt - self.R_in_t[-1]
                delta_R_size = np.linalg.norm(delta_R)
                if delta_R_size > 0:
                    R_nxt = self.R_in_t[-1] + BigClass.Sprvsr.alpha * delta_R / delta_R_size
            self.R_in_t.append(R_nxt)
        elif BigClass.Variabs.R_update == 'grad_desc' and BigClass.Variabs.grad_desc_use == 'R':
            dcost_dR = BigClass.Sprvsr.grad_loss_over_batch  # [loss/K]
            delta_R = -BigClass.Sprvsr.alpha * dcost_dR
            R_vec = self.R_in_t[-1]
            R_nxt = np.clip(R_vec + delta_R, 1e-12, None)
            if BigClass.Variabs.normalize_step:
                delta_R = R_nxt - self.R_in_t[-1]
                delta_R_size = np.linalg.norm(delta_R)
                if delta_R_size > 0:
                    R_nxt = self.R_in_t[-1] + BigClass.Sprvsr.alpha * delta_R / delta_R_size
            self.R_in_t.append(R_nxt)
        elif BigClass.Variabs.R_update == 'deltaR_propto_Power':  # delta_R propto Power dissipation dp*Q
            self.R_in_t.append(R_vec + BigClass.Variabs.gamma * self.u * delta_p * np.sign(delta_p))
        elif BigClass.Variabs.R_update == 'R_propto_Power':  # delta_R propto Power dissipation dp*Q
            self.R_in_t.append(BigClass.Variabs.gamma * self.u * delta_p * np.sign(delta_p))
        elif BigClass.Variabs.R_update == 'beads':
            # # CODEX STYLE
            # self.R_in_t.append(matrix_functions.move_beads(self.u, R_vec, BigClass.Variabs.p_thresh, BigClass.Variabs.R_max,
            #                                               BigClass.Variabs.R_min, BigClass.Strctr.net_height * BigClass.Strctr.net_len, R_backg=self.R_backg))

            # ROIE STYLE
            for _ in range(8):  # l>0 since the balls move, change K matrix which changes flow.
										 # flow then changes K so need to iterate over l>0.
                self.solve_flow_given_modality(BigClass, "same_BCs")
                K_nxt = matrix_functions.ChangeKFromFlow(self.u, BigClass.Variabs.u_thresh, self.K_vec, np.ones(BigClass.Strctr.NE)*1/BigClass.Variabs.R_min,
                                                         K_max=1/BigClass.Variabs.R_min, K_min=1/BigClass.Variabs.R_max)
                self.fixAllK(BigClass)

                if np.array_equal(self.K_vec, K_nxt):
                    break
                else:
                    self.K_vec = copy.copy(K_nxt)
                    # all input and output nodes have no marbles
            self.R_in_t.append(1/self.K_vec)

        # # continue from here
        if BigClass.Variabs.hysteresis:
            BigClass.State.hysteresis[BigClass.State.hysteresis > BigClass.Variabs.hyst_thresh] = BigClass.Variabs.hyst_thresh
            BigClass.State.hysteresis[BigClass.State.hysteresis < -BigClass.Variabs.hyst_thresh] = -BigClass.Variabs.hyst_thresh

        # print
        if not BigClass.Sprvsr.supress_prints:
            pass

        if len(self.R_in_t) != history_length + 1:
            raise ValueError(f"Unknown resistance update rule: {BigClass.Variabs.R_update}")
        if BigClass.Strctr.frozen_ground and BigClass.Strctr.ground_edges.size:
            self.R_in_t[-1][BigClass.Strctr.ground_edges] = R_vec[BigClass.Strctr.ground_edges]
            if BigClass.Variabs.R_update == "deltaR_NTC":
                self.T_in_t[-1][BigClass.Strctr.ground_edges] = self.T_in_t[-2][BigClass.Strctr.ground_edges]
        self.R_in_t[-1][self.R_in_t[-1] < 10**-12] = 10**-12

    def dK_grad_desc(self, Strctr: "Network_Structure", dK_step: float,
                     p_desired: NDArray[np.float_], func: str) -> Tuple[NDArray[np.float_], NDArray[np.float_]]:
        """
        Numerically calculate the negative cost gradient and cost gradient with respect to conductance.

        inputs:
        BigClass  - class instance including the user variables (Variabs), network structure (Strctr) and networkx (NET)
                    and network state (State) class instances
                    I will not go into everything used from there to save space here.
        CstrTuple - Tuple consisting - Cstr_full - 2D array without last column, which is f from Rocks & Katifori 2018
                                                   https://www.pnas.org/cgi/doi/10.1073/pnas.1806790116
                                       Cstr -      Cstr_full without last line
                                       f    -      constraint vector (Rocks and Katifori 2018) 1D np.arrays [NEdges]
                                                   such that EI[i] is node connected to EJ[i] at certain edge
        K_vec     - 1D np.array [NE] of conductivities (inverse of resistances)
        p_desired - 1D np.array [Nout] of desired outputs given the inputs
        func      - str

        outputs:
        delta_K  - negative cost gradient, suitable as a descent direction
        dcost_dK - cost gradient with respect to edge conductances
        """
        base_cost = self.calc_GD_cost(Strctr, p_desired, K_vec_for_GD=self.K_vec, mod='for_grad_desc', func=func)
        GD_dcost_vec = np.zeros([np.size(self.K_vec)])
        for m in range(np.size(self.K_vec)):
            dK_vec = np.zeros([np.size(self.K_vec)])
            dK_vec[m] = dK_step
            GD_dcost_vec[m] = self.calc_GD_cost(Strctr, p_desired, K_vec_for_GD=self.K_vec+dK_vec,
                                                mod='for_grad_desc', func=func)
        dcost_dK = (GD_dcost_vec - base_cost) / dK_step
        delta_K = -dcost_dK
        return delta_K, dcost_dK

    def dR_grad_desc(self, Strctr: "Network_Structure", dR_step: float, p_desired: NDArray[np.float_],
                     func: str) -> Tuple[NDArray[np.float_], NDArray[np.float_]]:
            """
            Numerically calculate the negative cost gradient and cost gradient with respect to conductance.
    
            inputs:
            BigClass  - class instance including the user variables (Variabs), network structure (Strctr) and networkx (NET)
                        and network state (State) class instances
                        I will not go into everything used from there to save space here.
            CstrTuple - Tuple consisting - Cstr_full - 2D array without last column, which is f from Rocks & Katifori 2018
                                                       https://www.pnas.org/cgi/doi/10.1073/pnas.1806790116
                                           Cstr -      Cstr_full without last line
                                           f    -      constraint vector (Rocks and Katifori 2018) 1D np.arrays [NEdges]
                                                       such that EI[i] is node connected to EJ[i] at certain edge
            K_vec     - 1D np.array [NE] of conductivities (inverse of resistances)
            p_desired - 1D np.array [Nout] of desired outputs given the inputs
            func      - str
    
            outputs:
            delta_R  - negative cost gradient, suitable as a descent direction
            dcost_dR - cost gradient with respect to edge conductances
            """
            R_vec = self.R_in_t[-1]
            base_cost = self.calc_GD_cost(Strctr, p_desired, R_vec_for_GD=R_vec, mod='for_grad_desc', func=func)
            GD_dcost_vec = np.zeros([np.size(R_vec)])
            for m in range(np.size(R_vec)):
                dR_vec = np.zeros([np.size(R_vec)])
                dR_vec[m] = dR_step
                GD_dcost_vec[m] = self.calc_GD_cost(Strctr, p_desired, R_vec_for_GD=R_vec+dR_vec,
                                                    mod='for_grad_desc', func=func)
            dcost_dR = (GD_dcost_vec - base_cost) / dR_step
            delta_R = -dcost_dR
            return delta_R, dcost_dR

    def calc_GD_cost(self, Strctr: "Network_Structure", p_desired: NDArray[np.float_],
                     K_vec_for_GD: Optional[NDArray[np.float_]] = None, R_vec_for_GD: Optional[NDArray[np.float_]] = None, 
                     mod: str = 'measure', func: str = 'MSE') -> float:
        """
        MSE or mean abs cost between desired and measured network output
        given pressure input, conductivities and constraint matrix

        inputs:
        BigClass  - class instance including the user variables (Variabs), network structure (Strctr) and networkx (NET)
                    and network state (State) class instances
                    I will not go into everything used from there to save space here.
        CstrTuple - Tuple consisting - Cstr_full - 2D array without last column, which is f from Rocks & Katifori 2018
                                                   https://www.pnas.org/cgi/doi/10.1073/pnas.1806790116
                                       Cstr -      Cstr_full without last line
                                       f    -      constraint vector (Rocks and Katifori 2018) 1D np.arrays sized NEdges
                                                   such that EI[i] is node connected to EJ[i] at certain edge
        K_vec     - 1D np.array [NE] of conductivities (inverse of resistances)
        R_vec     - 1D n.array [NE] of resistances
        p_desired - 1D np.array [Nout] of desired outputs given the inputs

        outputs:
        cost: np.float, MSE  or mean abs between maesured and desired outputs
        """
        if K_vec_for_GD is not None:
            K_vec = K_vec_for_GD
        elif R_vec_for_GD is not None:
            K_vec = 1 / R_vec_for_GD
        else:
            K_vec = self.K_vec
        p, u = solve.solve_flow(Strctr, self.CstrTuple, K_vec)
        p_out: NDArray[np.float_] = p[Strctr.output_nodes_arr][:, 0]  # p at output nodes, indexed as 1D array

        if p_out.size != p_desired.size:
            print(f"Incompatible sizes, p_out shape = {p_out.shape}, p_desired shape = {p_desired.shape}")
            cost = float("nan")
        elif func == 'MSE':
            cost = float(np.mean((p_out - p_desired) ** 2))
        elif func == 'mean_abs':
            cost = float(np.mean(np.abs(p_out - p_desired)))
        else:
            raise ValueError(f"Unknown gradient-descent cost function: {func}")
        if mod == 'measure':  # save in State class only if not part of dK_grad_desc or dR_grad_des
            self.GD_cost: float = cost
        return cost

    def calc_Power_norm(self, BigClass: "Big_Class") -> None:
        self.Power_norm = statistics.power_dissip_norm(self.u, 1/self.K_vec if BigClass.Variabs.R_update == 'beads' else self.R_in_t[-1], self.input_drawn)
        self.Power_norm_in_t.append(self.Power_norm)

        # print
        if not BigClass.Sprvsr.supress_prints:
            print('Power dissipation normalized', self.Power_norm)

    def calculate_accuracy_fullDataset(self, BigClass: "Big_Class") -> None:
        self.accuracy_vec: NDArray[np.int_] = zeros(np.shape(BigClass.Sprvsr.dataset)[0], dtype=np.int_)
        for i, datapoint in enumerate(BigClass.Sprvsr.dataset):
            self.draw_input_and_desired(BigClass.Sprvsr, i, modality='measure_for_accuracy')
            self.solve_flow_given_modality(BigClass, "measure_for_accuracy")  # measure and don't change resistances
            self.accuracy_vec[i] = statistics.calculate_accuracy_1sample(self.output, self.targets_mat,
                                                                         BigClass.Sprvsr.targets[i])
        self.accuracy = np.mean(self.accuracy_vec)

    def calculate_accuracy_testset(self, BigClass: "Big_Class") -> None:
        self.accuracy_vec = zeros(np.shape(BigClass.Sprvsr.X_test)[0], dtype=np.int_)
        for i, datapoint in enumerate(BigClass.Sprvsr.X_test):
            self.draw_input_and_desired(BigClass.Sprvsr, i, modality='measure_for_accuracy')
            self.solve_flow_given_modality(BigClass, "measure_for_accuracy")  # measure and don't change resistances
            self.accuracy_vec[i] = statistics.calculate_accuracy_1sample(self.output, self.targets_mat,
                                                                         BigClass.Sprvsr.y_test[i])
        self.accuracy = np.mean(self.accuracy_vec)

    def measure_flow(self, BigClass: "Big_Class") -> None:
        """
        Measure flow u (or Q) from all output nodes of network; summing on flow over all edges connected to output nodes

        inputs:
        BigClass: Class instance containing User_Variables, Network_Structure, etc.

        outputs:
        u_out: flow from all output nodes np.ndarray sized [Nout,]
        """
        self.u_out = np.sum(self.u[BigClass.Strctr.output_edges]*BigClass.Strctr.output_edge_directions)

    #------------------------------
    # NTC thermistor functions
    #------------------------------
    def evolve_NTC_temperature(self, BigClass: "Big_Class", T_initial: NDArray[np.float_],
                               delta_p: Optional[NDArray[np.float_]] = None, Q: Optional[NDArray[np.float_]] = None,
                               no_pinv: bool = False, euler_steps: int = 16) -> NDArray[np.float_]:
        """Evolve NTC temperatures for ``Variabs.dt`` while keeping the network boundary conditions constant.

        Supply exactly one of ``delta_p`` or ``Q`` for the first Euler step. After every resistance increment, the
        flow is normally solved again with the same boundary conditions. Exact-gradient NTC training instead
        recalculates its independently prescribed edge currents from the evolving resistance and temperature.

        no_pinv is when you can actually impose Q on all edges, not only through nodes.
        """
        if (delta_p is None) == (Q is None):
            raise ValueError("Supply exactly one of delta_p or Q")

        T = np.asarray(T_initial, dtype=float).copy()
        delta_p_const = None if delta_p is None else np.asarray(delta_p, dtype=float).copy()
        Q_const = None if Q is None else np.asarray(Q, dtype=float).copy()
        euler_dt = BigClass.Variabs.dt / euler_steps
        numerical_T_max = BigClass.Variabs.T_room / np.sqrt(np.finfo(float).eps)
        T_min = min(np.min(T_initial), BigClass.Variabs.T_room)
        frozen_ground = BigClass.Strctr.frozen_ground and BigClass.Strctr.ground_edges.size
        independent_Q = Q_const is not None and (BigClass.Sprvsr.training_scheme == "grad_desc" or no_pinv)
        recompute_Q = Q_const is not None and (BigClass.Sprvsr.training_scheme == "grad_desc" or
                                                (no_pinv and BigClass.Sprvsr.cheat_know_R_in_evolution))

        for _ in range(euler_steps):
            R = self.R_from_T(BigClass, T)
            if recompute_Q:
                Q_const = BigClass.Sprvsr.calc_grad_desc_NTC_Q(BigClass, R, T)
                BigClass.Sprvsr.desired_update_Q = Q_const.copy()
            if delta_p_const is not None:  # pressure-controlled Joule heating
                dTdt = (delta_p_const**2/R - BigClass.Strctr.G_T * (T-BigClass.Variabs.T_room)) / BigClass.Strctr.C_T
            else:  # current-controlled Joule heating
                dTdt = (Q_const**2*R - BigClass.Strctr.G_T * (T-BigClass.Variabs.T_room)) / BigClass.Strctr.C_T
            T = np.clip(T + euler_dt*dTdt, T_min, numerical_T_max)
            if frozen_ground:
                T[BigClass.Strctr.ground_edges] = T_initial[BigClass.Strctr.ground_edges]
            self.R_in_t[-1] = self.R_from_T(BigClass, T)
            if independent_Q:
                continue
            self.solve_flow_given_modality(BigClass, "same_BCs")
            if delta_p_const is not None:
                delta_p_const = self.u * self.R_in_t[-1]
            else:
                Q_const = self.u.copy()
        return T

    def T_from_R(self, BigClass: "Big_Class", R: Union[float, NDArray[np.float_]]) -> NDArray[np.float_]:
        """
        Calculate temperature from resistance using the Steinhart-Hart equation.

        inputs:
        R: Resistance value (or array of values)

        outputs:
        T: Temperature in Kelvin corresponding to the given resistance
        """
        R_25 = BigClass.Strctr.R_25  # resistance at 25°C
        B = BigClass.Strctr.B  # B coefficient
        T_room = BigClass.Variabs.T_room  # room temperature in Kelvin
        T = (1/T_room + 1/B * np.log(R/R_25))**(-1)
        return T

    def R_from_T(self, BigClass: "Big_Class", T: Union[float, NDArray[np.float_]]) -> NDArray[np.float_]:
        """Return NTC resistance corresponding to temperature ``T`` in Kelvin."""
        T_values = np.asarray(T, dtype=float)
        R_25 = BigClass.Strctr.R_25
        B = BigClass.Strctr.B
        T_room = BigClass.Variabs.T_room
        return R_25 * np.exp(B * (1/T_values - 1/T_room))

    def dRdT_from_R(self, BigClass: "Big_Class", R: Union[float, NDArray[np.float_]],
                    T: Union[float, NDArray[np.float_]],) -> NDArray[np.float_]:
        """
        Calculate the NTC resistance derivative with respect to temperature.

        inputs:
        R: Resistance value (or array of values)
        T: Temperature in Kelvin corresponding to the given resistance

        outputs:
        dRdT: Rate of change of resistance with respect to temperature
        """
        return -BigClass.Strctr.B / T**2 * R

    def dKdT_from_R(self, BigClass: "Big_Class", R: Union[float, NDArray[np.float_]],
                    T: Union[float, NDArray[np.float_]],) -> NDArray[np.float_]:
        """
        Calculate the NTC resistance derivative with respect to temperature.

        inputs:
        R: Resistance value (or array of values)
        T: Temperature in Kelvin corresponding to the given resistance

        outputs:
        dRdT: Rate of change of resistance with respect to temperature
        """
        K = 1/R
        return BigClass.Strctr.B / T**2 * K

    def fixAllK(self, BigClass):
        bc_nodes_full = [BigClass.Strctr.input_nodes_arr, BigClass.Strctr.output_nodes_arr, BigClass.Strctr.ground_nodes_arr]
        for i in bc_nodes_full:
            self.fixK(BigClass, i)

    def fixK(self, BigClass, nodes):
        length = len(nodes)
        K_backg = np.ones(BigClass.Strctr.NE) * 1/BigClass.Variabs.R_min
        for n in nodes.reshape(length):
            self.K_vec[BigClass.Strctr.EJ == n] = K_backg[BigClass.Strctr.EJ == n]
