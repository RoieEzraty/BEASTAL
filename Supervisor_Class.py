"""Training supervision, datasets, task targets, and learning-rate scheduling."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, List, Optional, cast

import numpy as np
from numpy.typing import NDArray
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.utils import Bunch, shuffle

import functions
import matrix_functions
import solve
from config import ExperimentConfig

if TYPE_CHECKING:
    from Big_Class import Big_Class
    from Network_State import Network_State
    from Network_Structure import Network_Structure
    from User_Variables import User_Variables


class Supervisor:
    """Own the task, training data, losses, and update-modality values."""

    def __init__(self, config: ExperimentConfig, Strctr: "Network_Structure", Variabs: "User_Variables") -> None:
        Sprvsr = config.Sprvsr
        self.control = Sprvsr.control
        self.iterations: int = Sprvsr.iterations
        batch_size = Sprvsr.batch_size
        if (isinstance(batch_size, bool)
                or not isinstance(batch_size, (int, np.integer))
                or batch_size < 1):
            raise ValueError("batch_size must be a positive integer")
        self.batch_size: int = int(batch_size)
        self.task_type: str = Sprvsr.task_type
        self.dataset_type: str = Sprvsr.dataset_type
        self.M_type: str = Sprvsr.M_type
        self.training_scheme: str = Sprvsr.training_scheme
        self.use_p_tag: bool = Sprvsr.use_p_tag
        self.normalize_loss: bool = Sprvsr.normalize_loss
        self.supress_prints: bool = Sprvsr.supress_prints
        self.measure_accuracy_every: int = Sprvsr.measure_accuracy_every
        self.anneal_alpha_enabled: bool = Sprvsr.anneal_alpha
        self.anneal_dt_enabled: bool = Sprvsr.anneal_dt and Variabs.R_update == "deltaR_NTC"
        self.anneal_stay_sample_enabled: bool = Sprvsr.anneal_stay_sample
        if self.anneal_stay_sample_enabled:
            self.stay_sample_max = Sprvsr.stay_sample_max
            self.stay_sample_min = Sprvsr.stay_sample_min
            self.stay_sample: int = Sprvsr.stay_sample_max
            self.stay_sample_in_t: NDArray[np.float] = self.stay_sample_max * np.ones(self.iterations)
        else:
            self.stay_sample: int = Sprvsr.stay_sample_max
        self.T: float = Sprvsr.T_annealing
        self.include_Power: bool = Sprvsr.include_Power
        self.access_interNodes: bool = Sprvsr.access_interNodes
        self.noise_to_extra: bool = Sprvsr.noise_to_extra
        self.loss_type: str = Sprvsr.loss_type
        self.print_every: int = Sprvsr.print_every
        # self.calculate_cosine_sim: bool = Sprvsr.calculate_cosine_sim and self.training_scheme in {'BEASTAL', 'BEASTAL_NTC', 
        #                                                                                            'PIECETAL_NTC'}
        self.calculate_cosine_sim: bool = Sprvsr.calculate_cosine_sim
        self.calculate_every: int = Sprvsr.calculate_every
        self.plot_every: int = Sprvsr.plot_every
        if self.calculate_every < 1 or self.plot_every < 1 or self.plot_every % self.calculate_every:
            raise ValueError("calculate_every and plot_every must be positive, with plot_every a multiple of calculate_every")
        self.alpha_scale_nonlin: float = Sprvsr.alpha_scale_nonlin
        self.cheat_know_R_in_evolution: bool = Sprvsr.cheat_know_R_in_evolution
        self.cheat_know_R_in_grad_loss: bool = Sprvsr.cheat_know_R_in_grad_loss
        self.cheat_access_all_edges: bool = Sprvsr.cheat_access_all_edges
        self.cap_Q: bool = Sprvsr.cap_Q
        self.T_max: float = Sprvsr.T_max
        if Variabs.R_update == "deltaR_NTC":
            self.initial_T: float = Sprvsr.initial_T
            self.beta: NDArray[np.float_] = np.full(Strctr.NE, Sprvsr.beta, dtype=float)
            self.dt_in_t: NDArray[np.float_] = Variabs.dt_upper * np.ones(self.iterations)
        self.loss_fn = functions.loss_fn_2samples if self.use_p_tag else functions.loss_fn_1sample
        self.lam: float = -80.0**-1
        self.dataset: NDArray[np.float_]
        self.targets: NDArray[np.float_]
        self.X_train: NDArray[np.float_]
        self.X_test: NDArray[np.float_]
        self.y_train: NDArray[np.float_]
        self.y_test: NDArray[np.float_]
        self.means: NDArray[np.float_]

        if self.control == "current" and self.cap_Q and Variabs.R_update in {"deltaR_NTC", "grad_desc"}:
            # # ROIE GET BACK TO through T
            # R_at_T_max = Strctr.R_25 * np.exp(Strctr.B * (1/self.T_max - 1/Variabs.T_room))
            # Q_sqrd_max = Strctr.G_T * (self.T_max - Variabs.T_room) / R_at_T_max
            # self.Q_max_per_edge: NDArray[np.float_] = np.asarray(np.sqrt(Q_sqrd_max), dtype=float)
            # self.Q_max_per_edge: NDArray[np.float_] = 100e-3*np.asarray(Strctr.G_T, dtype=float)
            self.Q_max: float = 0.07
            
            

        self.assign_alpha(Sprvsr.alpha, Variabs)
        self.assign_M(config, Strctr, Variabs)
        self.create_dataset_and_targets(config, Strctr, Variabs)
        self.create_noise_for_extras(Strctr, Variabs)

    def reset_training_history(self, Strctr: "Network_Structure", Strctr_FC: Optional["Network_Structure"] = None) -> None:
        """Reset physical-node histories, with optional FC-edge gradient storage for bead pressure control."""
        self.input_drawn_in_t: List[NDArray[np.float_]] = []
        self.extraInput_in_t: List[NDArray[np.float_]] = []
        self.desired_in_t: List[NDArray[np.float_]] = []
        self.loss_in_t: List[NDArray[np.float_]] = []
        self.loss_test_in_t: List[NDArray[np.float_]] = []
        self.loss_scalar_in_t: NDArray[np.float_] = np.array([], dtype=float)
        self.loss_scalar_in_t_over_batch: List[float] = []
        self.input_update_in_t: List[NDArray[np.float_]] = [np.ones(Strctr.Nin)]
        self.extraInput_update_in_t: List[NDArray[np.float_]] = [np.ones(Strctr.extraNin)]
        self.inter_update_in_t: List[NDArray[np.float_]] = [np.random.random(Strctr.Ninter)]
        self.output_update_in_t: List[NDArray[np.float_]] = [0.5 * np.ones(Strctr.Nout)]
        self.extraOutput_update_in_t: List[NDArray[np.float_]] = [0.5 * np.ones(Strctr.extraNout)]
        self.adjoint_output: NDArray[np.float_] = np.zeros(Strctr.Nout, dtype=float)
        gradient_edges = Strctr.NE if Strctr_FC is None else Strctr_FC.NE
        self.grad_loss_vec_in_t: NDArray[np.float_] = np.zeros((self.iterations*self.batch_size, gradient_edges), dtype=float)
        self.grad_loss_vec_norm_in_t: NDArray[np.float_] = np.zeros((self.iterations*self.batch_size, gradient_edges), dtype=float)
        self.grad_loss_over_batch: NDArray[np.float_] = np.zeros(gradient_edges, dtype=float)
        self.grad_loss_over_batch_norm: NDArray[np.float_] = np.zeros(gradient_edges, dtype=float)
        self.update_vec: NDArray[np.float_] = np.zeros(Strctr.NN, dtype=float)
        self.update_source_vec: NDArray[np.float_] = np.zeros(Strctr.NN, dtype=float)
        self.update_vec_in_t: NDArray[np.float_] = np.zeros((self.iterations, Strctr.NN), dtype=float)
        periodic_cosine_t = self.calculate_every * np.arange(1, self.iterations // self.calculate_every + 1)
        if periodic_cosine_t.size and periodic_cosine_t[0] == 1:
            periodic_cosine_t = periodic_cosine_t[1:]
        self.cosine_t: NDArray[np.int_] = np.concatenate(([0], periodic_cosine_t)).astype(int) if self.calculate_cosine_sim \
                                                                                               else np.array([], dtype=int)
        cosine_samples = self.cosine_t.size
        self.delta_R_GD_in_t: NDArray[np.float_] = np.zeros((cosine_samples, Strctr.NE), dtype=float)
        self.delta_R_BEASTAL_in_t: NDArray[np.float_] = np.zeros((cosine_samples, Strctr.NE), dtype=float)
        self.cosine_similarity_in_t: NDArray[np.float_] = np.full(cosine_samples, np.nan)

    def assign_alpha(self, alpha: float, Variabs: "User_Variables") -> None:
        """Assign the learning rate, including nonlinear-rule scaling."""
        nonlinear_rules = {"deltaR_propto_dp_nonlin", "deltaR_propto_dp_nonlin_decay"}
        scale = self.alpha_scale_nonlin if Variabs.R_update in nonlinear_rules else 1.0
        self.alpha_initial: float = float(alpha) * scale
        self.alpha: float = self.alpha_initial
        self.alpha_in_t: NDArray[np.float_] = self.alpha_initial * np.ones(self.iterations)

    def assign_M(self, config: ExperimentConfig, Strctr: "Network_Structure", 
                 Variabs: "User_Variables") -> None:
        """Build a configured/random task, or an unscaled task realized by a teacher on the same topology."""
        required_size = Strctr.Nin * Strctr.Nout
        configured_values = config.Sprvsr.M_values
        self.teacher_R: Optional[NDArray[np.float_]] = None
        if configured_values is None:
            if self.M_type == "teacher_net":  # teacher net
                if Variabs.R_update in {"deltaR_NTC", "grad_desc"}:
                    R_min = Strctr.R_25 * np.exp(Strctr.B * (1/self.T_max - 1/Variabs.T_room))
                    R_max = Strctr.R_25
                else:
                    R_min, R_max = Variabs.R_min, Variabs.R_max
                self.teacher_R = self.teacher_net_R(config.Sprvsr.random_state_M, Strctr.NE, R_max, R_min)
                if Strctr.frozen_ground:
                    if Variabs.R_update == "deltaR_NTC":
                        initial_R = Strctr.R_25 * np.exp(Strctr.B * (1/self.initial_T - 1/Variabs.T_room))
                    else:
                        initial_R = np.asarray(config.State.R_vec_i, dtype=float).reshape(-1)
                        if initial_R.size != Strctr.NE:
                            initial_R = np.ones(Strctr.NE, dtype=float)
                    self.teacher_R[Strctr.ground_edges] = initial_R[Strctr.ground_edges]
                grounds = Strctr.ground_nodes_arr
                if self.control == "current":
                    if not grounds.size:  # match solve_flow's implicit return terminal
                        grounds = np.array([Strctr.output_nodes_arr[-1]], dtype=int)
                    inverse_L = matrix_functions.inverse_laplacian(Strctr.DM, 1/self.teacher_R, grounds)
                    self.M = matrix_functions.M_from_inverse_L(inverse_L, Strctr.input_nodes_arr, Strctr.output_nodes_arr)
                else:
                    fixed_nodes = np.concatenate((grounds, Strctr.input_nodes_arr, Strctr.extraInput_nodes_arr))
                    inverse_L = matrix_functions.inverse_laplacian(Strctr.DM, 1/self.teacher_R, fixed_nodes)
                    laplacian = Strctr.DM.T @ ((1/self.teacher_R)[:, None] * Strctr.DM)
                    self.M = (-inverse_L @ laplacian[:, Strctr.input_nodes_arr])[Strctr.output_nodes_arr]
                return  # normalization or NTC task scaling would change the teacher's physical map
            elif self.M_type == "random":  # random
                M_values = functions.random_gen_M(config.Sprvsr.random_state_M, required_size)
        else:  # specified vals
            M_values = np.asarray(configured_values, dtype=float).reshape(-1).copy()
            if np.size(M_values) < required_size:
                M_values = functions.random_gen_M(config.Sprvsr.random_state_M, required_size)
            else:
                M_values = M_values[:required_size]
        if config.Sprvsr.normalize_M:
            M_values = functions.normalize_M(M_values, config.Sprvsr.normalize, Strctr.Nin, Strctr.Nout)

        if Variabs.R_update in {"deltaR_NTC", "grad_desc"} and self.control == "current":  # keep direct GD and NTC on the same task
            mean_R_25 = float(np.mean(Strctr.R_25))
            # print(f'multiplied M by {mean_R_25} for the NTC-matched current-controlled task')
            M_values = M_values * mean_R_25 / (Strctr.Nout * Strctr.Nin + 1)
            # M_values = M_values * Strctr.R_25
        if np.size(M_values) != required_size:
            raise ValueError(f"M has {np.size(M_values)} values; expected {required_size} " f"for Nin={Strctr.Nin}, Nout={Strctr.Nout}.")
        self.M: NDArray[np.float_] = M_values.reshape(Strctr.Nout, Strctr.Nin)

    def create_dataset_and_targets(self, config: ExperimentConfig, Strctr: "Network_Structure",
                                   Variabs: "User_Variables",
                                   train_size: Optional[float] = 0.8) -> None:
        """Create training/test data and their desired targets."""
        random_state = config.Sprvsr.random_state
        if self.task_type == "Regression":
            np.random.seed(random_state)
            self.dataset_alternating = np.eye(Strctr.Nin)
            if self.dataset_type == "alternating ones":
                self.dataset = np.tile(self.dataset_alternating, (int(self.iterations*self.batch_size / Strctr.Nin), 1))
            else:
                self.dataset = np.random.uniform(0.0, 2.0, size=(self.iterations*self.batch_size, Strctr.Nin))

            if Variabs.R_update in {'deltaR_NTC', 'grad_desc'} and self.control == 'current':
                self.dataset = self.dataset/ np.max(self.dataset) * Variabs.maximal_current
                self.dataset_alternating = self.dataset_alternating * Variabs.maximal_current

            self.targets = self.dataset @ self.M.T
            self.targets_alternating = self.dataset_alternating @ self.M.T
            self.X_train = copy.copy(self.dataset)
            self.y_train = copy.copy(self.targets)
            self.X_test = copy.copy(self.dataset_alternating)
            self.y_test = copy.copy(self.targets_alternating)
            return

        if self.task_type != "Iris_classification":
            raise ValueError(f"Unknown task type: {self.task_type}")

        iris = cast(Bunch, load_iris())
        iris_data = np.asarray(iris.data, dtype=float)
        iris_target = np.asarray(iris.target, dtype=int)
        scaler = MinMaxScaler(feature_range=(0, 5))
        self.dataset = scaler.fit_transform(iris_data)
        encoder = OneHotEncoder(sparse_output=False, categories="auto")
        self.targets = encoder.fit_transform(iris_target.reshape(-1, 1))
        if train_size:
            split_data = train_test_split(self.dataset, self.targets, train_size=train_size, random_state=random_state,
                                          stratify=iris_target)
            self.X_train = np.asarray(split_data[0], dtype=float)
            self.X_test = np.asarray(split_data[1], dtype=float)
            self.y_train = np.asarray(split_data[2], dtype=float)
            self.y_test = np.asarray(split_data[3], dtype=float)
        else:
            self.X_train = np.asarray(shuffle(copy.copy(self.dataset), random_state=random_state), dtype=float)
            self.X_test = np.asarray(shuffle(copy.copy(self.dataset), random_state=random_state), dtype=float)
            self.y_train = np.asarray(shuffle(copy.copy(self.targets), random_state=random_state), dtype=float)
            self.y_test = np.asarray(shuffle(copy.copy(self.targets), random_state=random_state), dtype=float)
        y_train_decoded = np.argmax(self.y_train, axis=1)
        self.means = np.array([np.mean(self.X_train[y_train_decoded == class_index], axis=0) for class_index in range(3)])

    def create_noise_for_extras(self, Strctr: "Network_Structure",
                                Variabs: "User_Variables") -> None:
        """Create boundary-condition noise arrays for non-task nodes."""
        dataset_size = self.X_train.shape[0]

        def uniform_noise(size: tuple[int, int]) -> NDArray[np.float_]:
            return (np.random.uniform(0.0, 1.0, size=size) - 0.5) * Variabs.bc_noise

        self.noise_in = uniform_noise((dataset_size, Strctr.extraNin))
        self.noise_inter = uniform_noise((dataset_size, Strctr.Ninter))
        self.noise_out = uniform_noise((dataset_size, Strctr.extraNout))

    def anneal_alpha(self, State: "Network_State") -> None:
        """Update the exponentially annealed learning rate at the current training time."""
        self.alpha = self.alpha_initial * np.exp(-State.t / (self.T * self.iterations))
        if State.t < self.iterations:
            self.alpha_in_t[State.t] = self.alpha

    def anneal_dt(self, State: "Network_State", Variabs: "User_Variables") -> None:
        """Exponentially anneal the NTC evolution time between its configured bounds."""
        if self.iterations <= 1:
            Variabs.dt = Variabs.dt_lower
            return
        progress = np.clip(State.t / (self.iterations-1), 0.0, 1.0)
        Variabs.dt = Variabs.dt_upper * np.exp(np.log(Variabs.dt_lower/Variabs.dt_upper)*progress)
        if State.t < self.iterations:
            self.dt_in_t[State.t] = Variabs.dt

    def anneal_stay_sample(self, State: "Network_State", Variabs: "User_Variables") -> None:
        """Exponentially anneal the amount of time step you stay on each sample between configured bounds."""
        if self.iterations <= 1:
            return
        progress = np.clip(State.t / (self.iterations-1), 0.0, 1.0)
        self.stay_sample = int(self.stay_sample_max * np.exp(np.log(self.stay_sample_min/self.stay_sample_max)*progress))
        if State.t < self.iterations:
            self.stay_sample_in_t[State.t] = self.stay_sample

    def calc_loss(self, State: "Network_State", dataset: Optional[str] = 'training') -> None:
        """Calculate and record task loss for the recent measurement.

        Parameters
        ----------
        State Class

        Returns
        -------
        None.
            Stores the loss in ``self.loss`` and appends it to ``loss_in_t``.

        Notes
        -----
        The loss is the signed residual ``desired - output`` for every output node, and is not normalized. 
        ``use_p_tag==True`` - both the current and previous samples are stored, giving shape ``(2, Nout)``; 
                              otherwise the shape is ``(1, Nout)``. 
        ``include_Power==True`` is true, ``lam * Power_norm`` is added to each corresponding residual,
                                where ``Power_norm`` is total network power divided by the mean squared input. 
        Loss normalizations are applied in ``calc_loss_scalar``.
        """
        if dataset == 'test':
            self.loss_test_in_t.append(functions.loss_fn_1sample(State.output, State.desired))
            return
        if self.use_p_tag:
            if self.include_Power:
                self.loss = functions.loss_fn_2samples(State.output, State.output_in_t[-2], State.desired, self.desired_in_t[-2],
                                                       State.Power_norm, State.Power_norm_in_t[-2], self.lam)
            else:
                self.loss = functions.loss_fn_2samples(State.output, State.output_in_t[-2], State.desired, self.desired_in_t[-2])
        elif self.include_Power:
            print('Power_norm', State.Power_norm)
            print('lam', self.lam)
            self.loss = functions.loss_fn_1sample(State.output, State.desired, State.Power_norm, self.lam)
        else:
            self.loss = functions.loss_fn_1sample(State.output, State.desired)
        self.loss_in_t.append(self.loss)

        if not self.supress_prints:
            print('loss=', self.loss)

    def calculate_test_loss(self, BigClass: "Big_Class") -> tuple[float, float]:
        """Record one test pass and return normalized MSE mean and population std across test inputs.

        Regression uses all alternating-one inputs, scaled to maximal_current
        for current-controlled NTC/GD runs. Squared prediction errors are averaged
        over outputs and divided by the mean squared test target. Test residuals
        are appended to loss_test_in_t. A copied state and the measure_test
        modality preserve training state, histories, resistances, and RNG state;
        test evaluation excludes thermal noise and training power penalties.
        """
        comparison = copy.copy(BigClass)
        State = copy.copy(BigClass.State)
        comparison.add_State(State)
        State.extraInput = self.extraInput_update_in_t[0].copy()
        for i in range(len(self.X_test)):
            State.draw_input_and_desired(self, i, modality='measure_test')
            State.solve_flow_given_modality(comparison, 'measure_test')
            self.calc_loss(State, dataset='test')
        desired = self.y_test @ State.targets_mat if self.task_type == 'Iris_classification' else self.y_test
        losses = np.mean(np.square(self.loss_test_in_t[-len(self.X_test):]), axis=(1, 2)) / np.mean(np.square(desired))
        return float(np.mean(losses)), float(np.std(losses))

    def calc_loss_scalar(self, State: "Network_State", Strctr: "Network_Structure", sample_count: int = 16) -> None:
        """Calculate and store normalized scalar loss history.

        Parameters
        ----------
        State        : Network_State
        Strctr       : Network_Structure
        sample_count : int, Maximum number of training samples used to establish MAE normalization scale

        Returns
        -------
        None. 
            Stores normalized per-measurement values in ``loss_scalar_in_t``, 
            normalizes existing values in ``loss_scalar_in_t_over_batch``

        Notes
        -----
        For each measurement, the scalar numerator is averaged over all sampled states (one or two, depending on the
        loss function) and all output nodes:
        ``loss_type == 'MAE'`` - mean absolute recorded error divided by the mean absolute error produced by the initial network
                                 on the first ``sample_count`` training samples.
        ``loss_type == 'MSE'`` - it is the mean squared recorded error divided by the mean squared desired output over the complete
                                 ``desired_in_t`` history. Thus, it does not use the initial-network errors or ``sample_count``. 
                                 The same denominator is applied to the batch-averaged scalar losses.
        """
        sample_count = min(sample_count, len(self.X_train))
        if sample_count == 0:
            raise ValueError("Cannot normalize loss with an empty training dataset")
        initial_K = matrix_functions.K_from_R(State.R_in_t[0])
        initial_outputs = []
        for input_values in self.X_train[:sample_count]:
            if self.control == "pressure":
                nodes = (Strctr.input_nodes_arr, Strctr.extraInput_nodes_arr, Strctr.ground_nodes_arr)
                constraints = functions.setup_constraints_given_pin(nodes, (input_values, self.extraInput_update_in_t[0]),
                                                                    Strctr.NN, Strctr.EI, Strctr.EJ)
            else:
                empty_nodes = np.array([], dtype=int)
                empty_values = np.array([], dtype=float)
                sources = np.zeros(Strctr.NN, dtype=float)
                sources[Strctr.input_nodes_arr] = input_values
                sources[Strctr.extraInput_nodes_arr] = self.extraInput_update_in_t[0]
                constraints = functions.setup_constraints_given_pin((empty_nodes, empty_nodes, Strctr.ground_nodes_arr),
                                                                    (empty_values, empty_values), Strctr.NN,
                                                                    Strctr.EI, Strctr.EJ, node_sources=sources)
            pressures, _ = solve.solve_flow(Strctr, constraints, initial_K)
            initial_outputs.append(pressures[Strctr.output_nodes_arr].ravel())
        desired = self.y_train[:sample_count]
        if self.task_type == 'Iris_classification':
            desired = desired @ State.targets_mat
        elif self.task_type != 'Regression':
            raise ValueError(f"Unknown task type: {self.task_type}")
        initial_losses = desired - np.asarray(initial_outputs)

        # Previous normalization denominators:
        # denominator = self.y_train
        # denominator = np.mean(np.square(np.sum(1/(Strctr.Nin+1)-self.M, axis=0)))
        if self.loss_type == 'MAE':
            denominator = np.mean(np.abs(initial_losses))
            self.loss_scalar_in_t = np.mean(np.mean(np.abs(self.loss_in_t), axis=1), axis=1)
        elif self.loss_type == 'MSE':
            # denominator = np.mean(np.square(initial_losses))
            denominator = np.mean(np.mean(np.square(self.desired_in_t), axis=0), axis=0)
            # print('denominator=', denominator)
            self.loss_scalar_in_t = np.mean(np.mean(np.square(self.loss_in_t), axis=1), axis=1)
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")
        self.loss_scalar_in_t /= denominator
        self.loss_scalar_in_t_over_batch = np.asarray(self.loss_scalar_in_t_over_batch, dtype=float) / denominator

        if not self.supress_prints:
            print('loss scalar=', self.loss_scalar_in_t)

    def calc_loss_over_batch(self, t: int) -> None:
        """Record the mean scalar loss over the measurements in batch ``t``."""
        batch_start = t * self.batch_size
        batch_end = batch_start + self.batch_size
        loss_over_batch = np.asarray(self.loss_in_t[batch_start:batch_end], dtype=float)
        if self.loss_type == 'MAE':
            self.loss_scalar_in_t_over_batch.append(float(np.mean(np.abs(loss_over_batch))))
        elif self.loss_type == 'MSE':
            self.loss_scalar_in_t_over_batch.append(float(np.mean(np.square(loss_over_batch))))
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")

    def calc_grad_loss_over_batch(self, t: int) -> None:
        """Store the mean loss-gradient vector and its normalized form for batch ``t``."""
        batch_start = t * self.batch_size
        batch_end = batch_start + self.batch_size
        self.grad_loss_over_batch = np.mean(self.grad_loss_vec_in_t[batch_start:batch_end], axis=0)
        grad_norm = np.linalg.norm(self.grad_loss_over_batch)
        self.grad_loss_over_batch_norm = self.grad_loss_over_batch / grad_norm if grad_norm > 0 \
                                                                               else np.zeros_like(self.grad_loss_over_batch)

    def calc_grad_desc_NTC_Q(self, BigClass: "Big_Class", R: NDArray[np.float_], T: NDArray[np.float_]) -> NDArray[np.float_]:
        """Return independently prescribed edge currents that implement the stored resistance-gradient step."""
        if BigClass.Variabs.grad_desc_use == "K":
            K = 1/R
            Q_sqrd = -self.alpha * BigClass.Strctr.C_T / BigClass.Variabs.dt * T**2 / BigClass.Strctr.B * self.grad_loss_K + BigClass.Strctr.G_T * (T - BigClass.Variabs.T_room) * K
            return np.sqrt(np.maximum(Q_sqrd, 0.0))
        elif BigClass.Variabs.grad_desc_use == "R":
            Q_sqrd_times_R = self.alpha * BigClass.Strctr.C_T / BigClass.Variabs.dt * T**2 / (R*BigClass.Strctr.B) * self.grad_loss_R + BigClass.Strctr.G_T * (T - BigClass.Variabs.T_room)
            return np.sqrt(np.maximum(Q_sqrd_times_R / R, 0.0))
        

    def update_input(self, BigClass: "Big_Class") -> None:
        """Calculate and record the next input boundary value in update modality."""
        R_update = BigClass.Variabs.R_update
        uses_update_vec = self.training_scheme in {'BEASTAL', 'BEASTAL_NTC', 'partial_loss_NTC', 'PIECETAL_NTC', 'clamp_outputs', 'nudge_outputs', 'DFA'} \
                          or (self.training_scheme == 'grad_desc' and R_update == 'deltaR_NTC')
        loss = self.loss_in_t[-1]
        input_update = self.input_update_in_t[-1]
        input_drawn = self.input_drawn_in_t[-1]
        if uses_update_vec:
            update_values = self.update_source_vec if self.control == "current" else self.update_vec
            delta = update_values[BigClass.Strctr.input_nodes_arr]
        else:
            if self.use_p_tag:
                input_drawn_prev = self.input_drawn_in_t[-2]
            else:
                input_drawn_prev = np.zeros([BigClass.Strctr.Nin])
                loss = np.array([copy.copy(loss[0]), np.zeros([BigClass.Strctr.Nout])])
            if self.normalize_loss:
                delta = -(input_drawn-input_drawn_prev) * self.alpha * (np.mean(loss[0]-loss[1])/np.linalg.norm(loss[0]-loss[1]))
            else:
                delta = -(input_drawn-input_drawn_prev) * self.alpha * np.mean(loss[0]-loss[1])
        if self.control == "current" and uses_update_vec:
            # # inject minus input currents, omit later!
            # if self.training_scheme == 'BEASTAL_NTC':
            #     self.input_update_nxt = -delta    
            # else:
            #     self.input_update_nxt = delta
            self.input_update_nxt = delta
        elif R_update in ['R_propto_dp', 'R_propto_Q', 'R_propto_sqrt_dp', 'R_propto_Power', 'R_propto_Q_exp']:
            self.input_update_nxt = input_update + delta
        elif R_update == 'beads':
            self.input_update_nxt = delta if uses_update_vec else input_update + self.alpha * np.mean(np.abs(loss[0]))
        elif R_update in ['deltaR_propto_dp', 'deltaR_propto_Q', 'deltaR_propto_Power', 'deltaR_NTC', 'deltaR_propto_dp_nonlin',
                          'deltaR_propto_dp_decay', 'deltaR_propto_dp_nonlin_decay']:
            self.input_update_nxt = delta
        elif R_update == 'grad_desc':
            self.input_update_nxt = input_update
        if functions.reset_update(self.input_update_nxt, BigClass.Variabs.reset_thresh_b, BigClass.Variabs.reset_thresh_s):
            self.input_update_nxt = self.input_update_in_t[0]
        self.input_update_in_t.append(self.input_update_nxt)
        if not self.supress_prints:
            print('input_update_nxt=', self.input_update_nxt)

    def update_extraInput(self, BigClass: "Big_Class") -> None:
        """Calculate and record the next extra-input boundary value in update modality."""
        R_update = BigClass.Variabs.R_update
        uses_update_vec = self.training_scheme in {'BEASTAL', 'BEASTAL_NTC', 'partial_loss_NTC', 'PIECETAL_NTC', 'clamp_outputs', 'nudge_outputs', 'DFA'} \
                          or (self.training_scheme == 'grad_desc' and R_update == 'deltaR_NTC')
        loss = self.loss_in_t[-1]
        extraInput_update = self.extraInput_update_in_t[-1]
        extraInput = self.extraInput_in_t[-1]
        if uses_update_vec:
            update_values = self.update_source_vec if self.control == "current" else self.update_vec
            delta = update_values[BigClass.Strctr.extraInput_nodes_arr]
        elif self.use_p_tag:
            extraInput_prev = self.extraInput_in_t[-2]
            delta = (extraInput-extraInput_prev) * self.alpha * np.mean(loss[0]-loss[1])
        else:
            delta = extraInput * self.alpha * np.mean(loss[0])
        if self.control == "current" and uses_update_vec:
            self.extraInput_update_nxt = delta
        elif R_update in ['R_propto_dp', 'R_propto_Q', 'R_propto_sqrt_dp', 'R_propto_Power', 'R_propto_Q_exp', 'beads']:
            self.extraInput_update_nxt = extraInput_update - delta
        elif R_update in ['deltaR_propto_dp', 'deltaR_propto_Q', 'deltaR_propto_Power', 'deltaR_propto_dp_nonlin', 'deltaR_NTC',
                          'deltaR_propto_dp_decay', 'deltaR_propto_dp_nonlin_decay']:
            self.extraInput_update_nxt = -delta
        elif R_update == 'grad_desc':
            self.extraInput_update_nxt = extraInput_update
        if functions.reset_update(self.extraInput_update_nxt, BigClass.Variabs.reset_thresh_b,
                                  BigClass.Variabs.reset_thresh_s):
            self.extraInput_update_nxt = self.extraInput_update_in_t[0]
        self.extraInput_update_in_t.append(self.extraInput_update_nxt)
        if not self.supress_prints:
            print('extraInput_update_nxt=', self.extraInput_update_nxt)

    def update_inter(self, BigClass: "Big_Class") -> None:
        """Calculate and record the next intermediate-node update value."""
        State = BigClass.State
        R_update = BigClass.Variabs.R_update
        uses_update_vec = self.training_scheme in {'BEASTAL', 'BEASTAL_NTC', 'partial_loss_NTC', 'PIECETAL_NTC', 'clamp_outputs', 'nudge_outputs', 'DFA'} \
                          or (self.training_scheme == 'grad_desc' and R_update == 'deltaR_NTC')
        loss = self.loss_in_t[-1]
        inter_update = self.inter_update_in_t[-1]
        inter = State.inter_in_t[-1]
        if self.control == "current" and uses_update_vec:
            delta = self.update_source_vec[BigClass.Strctr.inter_nodes_arr]
        elif self.use_p_tag:
            inter_prev = State.inter_in_t[-2]
            delta = (inter-inter_prev) * self.alpha * np.mean(loss[0]-loss[1])
        else:
            delta = inter * self.alpha * np.mean(loss[0])
        if self.control == "current" and uses_update_vec:
            self.inter_update_nxt = delta
        elif R_update in ['R_propto_dp', 'R_propto_Q', 'R_propto_sqrt_dp', 'R_propto_Power', 'R_propto_Q_exp', 'beads']:
            self.inter_update_nxt = inter_update - delta
        elif R_update in ['deltaR_propto_dp', 'deltaR_propto_Q', 'deltaR_propto_Power', 'deltaR_propto_dp_nonlin', 'deltaR_NTC',
                          'deltaR_propto_dp_decay', 'deltaR_propto_dp_nonlin_decay']:
            self.inter_update_nxt = -delta
        elif R_update == 'grad_desc':
            self.inter_update_nxt = inter_update
        if functions.reset_update(self.inter_update_nxt, BigClass.Variabs.reset_thresh_b,
                                  BigClass.Variabs.reset_thresh_s):
            self.inter_update_nxt = self.inter_update_in_t[0]
        self.inter_update_in_t.append(self.inter_update_nxt)
        if not self.supress_prints:
            print('inter_update_nxt=', self.inter_update_nxt)

    def update_output(self, BigClass: "Big_Class") -> None:
        """Calculate and record the next output boundary value in update modality."""
        State = BigClass.State
        R_update = BigClass.Variabs.R_update
        uses_update_vec = self.training_scheme in {'BEASTAL', 'BEASTAL_NTC', 'partial_loss_NTC', 'PIECETAL_NTC', 'clamp_outputs', 'nudge_outputs', 'DFA'} \
                          or (self.training_scheme == 'grad_desc' and R_update == 'deltaR_NTC')
        loss = self.loss_in_t[-1]
        output_update = copy.copy(self.output_update_in_t[-1])
        if uses_update_vec or self.training_scheme in {'Adjoint_current_noIn', 'Adjoint_pressure_noIn'}:
            update_values = self.update_source_vec if self.control == "current" else self.update_vec
            delta = update_values[BigClass.Strctr.output_nodes_arr]
        else:
            if self.use_p_tag:
                output_prev = State.output_in_t[-2]
                loss_multip = ((loss[0]-loss[1])/np.linalg.norm(loss[0]-loss[1])
                               if self.normalize_loss else loss[0]-loss[1])
                delta = self.alpha * (State.output-output_prev) * loss_multip
            else:
                loss_multip = loss[0]/np.linalg.norm(loss[0]) if self.normalize_loss else loss[0]
                delta = self.alpha * State.output * loss_multip
        if self.control == "current" and uses_update_vec:
            # # inject inverse current in outputs - omit later!
            # if self.training_scheme == 'BEASTAL_NTC':
            #     self.output_update_nxt = -delta    
            # else:
            #     self.output_update_nxt = delta
            self.output_update_nxt = delta
        elif R_update in ['R_propto_dp', 'R_propto_Q', 'R_propto_sqrt_dp', 'R_propto_Power', 'R_propto_Q_exp']:
            self.output_update_nxt = output_update + delta
        elif R_update == 'beads':
            self.output_update_nxt = delta if uses_update_vec else output_update + self.alpha * np.mean(loss[0])
        elif R_update in ['deltaR_propto_dp', 'deltaR_propto_Q', 'deltaR_propto_Power', 'deltaR_propto_dp_nonlin', 'deltaR_NTC',
                          'deltaR_propto_dp_decay', 'deltaR_propto_dp_nonlin_decay']:
            self.output_update_nxt = delta
        elif R_update == 'grad_desc':
            self.output_update_nxt = output_update
        if functions.reset_update(self.output_update_nxt, BigClass.Variabs.reset_thresh_b, BigClass.Variabs.reset_thresh_s):
            self.output_update_nxt = self.output_update_in_t[0]
        self.output_update_in_t.append(self.output_update_nxt)
        if not self.supress_prints:
            print('output_update_nxt', self.output_update_nxt)

    def update_extraOutput(self, BigClass: "Big_Class") -> None:
        """Calculate and record the next extra-output boundary value in update modality."""
        State = BigClass.State
        R_update = BigClass.Variabs.R_update
        uses_update_vec = self.training_scheme in {'BEASTAL', 'BEASTAL_NTC', 'partial_loss_NTC', 'PIECETAL_NTC', 'clamp_outputs', 'nudge_outputs', 'DFA'} \
                          or (self.training_scheme == 'grad_desc' and R_update == 'deltaR_NTC')
        loss = self.loss_in_t[-1]
        extraOutput_update = copy.copy(self.extraOutput_update_in_t[-1])
        if self.control == "current" and uses_update_vec:
            delta = self.update_source_vec[BigClass.Strctr.extraOutput_nodes_arr]
        elif self.use_p_tag:
            extraOutput_prev = State.extraOutput_in_t[-2]
            delta = (State.extraOutput-extraOutput_prev) * self.alpha * np.mean(loss[0]-loss[1])
        else:
            delta = State.extraOutput * self.alpha * np.mean(loss[0])
        if self.control == "current" and uses_update_vec:
            self.extraOutput_update_nxt = delta
        elif R_update in ['R_propto_dp', 'R_propto_Q', 'R_propto_sqrt_dp', 'R_propto_Power', 'R_propto_Q_exp', 'beads']:
            self.extraOutput_update_nxt = extraOutput_update + delta
        elif R_update in ['deltaR_propto_dp', 'deltaR_propto_Q', 'deltaR_propto_Power', 'deltaR_propto_dp_nonlin',
                          'deltaR_propto_dp_decay', 'deltaR_propto_dp_nonlin_decay', 'deltaR_NTC']:
            self.extraOutput_update_nxt = delta
        elif R_update == 'grad_desc':
            self.extraOutput_update_nxt = extraOutput_update
        if functions.reset_update(self.extraOutput_update_nxt, BigClass.Variabs.reset_thresh_b, BigClass.Variabs.reset_thresh_s):
            self.extraOutput_update_nxt = self.extraOutput_update_in_t[0]
        self.extraOutput_update_in_t.append(self.extraOutput_update_nxt)
        if not self.supress_prints:
            print('extraOutput_update_nxt', self.extraOutput_update_nxt)

    def calc_update_vals_vec(self, BigClass: "Big_Class", t: Optional[int] = None) -> None:
        """Calculate update-modality node values or sources for gradient-based training."""
        State = BigClass.State
        Strctr = BigClass.Strctr
        in_nodes = copy.copy(Strctr.input_nodes_arr)
        out_nodes = copy.copy(Strctr.output_nodes_arr)
        ground_nodes = copy.copy(Strctr.ground_nodes_arr)
        if self.training_scheme in {'BEASTAL', 'BEASTAL_NTC', 'partial_loss_NTC', 'PIECETAL_NTC', 'Adjoint_current_noIn', 
                                    'Adjoint_pressure_noIn', 'Adjoint_pressure', 'DFA'}:  # edge-gradient-based update vectors
            Strctr = BigClass.Strctr_fict if self.control == "pressure" and (BigClass.Strctr.Ninter > 0 or BigClass.Strctr.net_type == 'beads') else BigClass.Strctr
            grad_loss_over_batch = self.grad_loss_over_batch
            grad_loss_over_batch_norm = self.grad_loss_over_batch_norm
            if self.training_scheme == 'BEASTAL':
                desired_edge_update = -self.alpha * (grad_loss_over_batch_norm if self.normalize_loss else grad_loss_over_batch)
                if self.control == "pressure":
                    update_vec = np.matmul(Strctr.DM_dagger, desired_edge_update)
                    if BigClass.Strctr.net_type == 'beads':
                        terminal_nodes = np.concatenate((in_nodes, out_nodes, ground_nodes))
                        terminal_update = update_vec.copy()
                        if ground_nodes.size:
                            terminal_update -= terminal_update[Strctr.ground_nodes_arr[0]]
                        update_vec = np.zeros(BigClass.Strctr.NN)
                        update_vec[terminal_nodes] = terminal_update
                    elif BigClass.Strctr.Ninter > 0:
                        for idx in BigClass.Strctr.inter_nodes_arr:
                            update_vec = np.insert(update_vec, idx, 0)
                else:
                    update_vec = np.matmul(Strctr.CM_dagger, desired_edge_update)  # what it should be
                self.desired_update_Q = -self.alpha * grad_loss_over_batch
            elif self.training_scheme == 'PIECETAL_NTC':
                if self.control != 'current':
                    raise ValueError("PIECETAL_NTC requires current control")
                if Strctr.Ninter:
                    raise ValueError("PIECETAL_NTC currently requires direct input-output edges (Ninter=0)")
                if len(Strctr.ground_nodes_arr) != 1 or Strctr.frozen_ground:
                    raise ValueError("PIECETAL_NTC requires one active ground node")
                pair_index = State.t - 1 if t is None else t
                chosen_input_index = (pair_index // Strctr.Nout) % Strctr.Nin
                chosen_output_index = pair_index % Strctr.Nout
                chosen_input = int(Strctr.input_nodes_arr[chosen_input_index])
                chosen_output = int(Strctr.output_nodes_arr[chosen_output_index])
                ground = int(Strctr.ground_nodes_arr[0])

                def edge_between(node_a: int, node_b: int) -> int:
                    edge_indices = np.flatnonzero(((Strctr.EI == node_a) & (Strctr.EJ == node_b)) |
                                                  ((Strctr.EI == node_b) & (Strctr.EJ == node_a)))
                    if edge_indices.size != 1:
                        raise ValueError(f"PIECETAL_NTC expected one edge between nodes {node_a} and {node_b}, "
                                         f"found {edge_indices.size}")
                    return int(edge_indices[0])

                selected_edges = np.array([edge_between(chosen_input, chosen_output), edge_between(chosen_input, ground),
                                           edge_between(chosen_output, ground)], dtype=int)
                selected_nodes = np.array([chosen_input, chosen_output], dtype=int)
                local_current_map = Strctr.CM[np.ix_(selected_edges, selected_nodes)]  # (3, 2): chosen in/out currents to 3 edge currents
                local_current_map_dagger = np.linalg.pinv(local_current_map)  # (2, 3): desired edge currents to chosen in/out currents
                local_current_projection = local_current_map @ local_current_map_dagger  # (3, 3): project 3 requested edge currents onto realizable 2D
                selected_gradient = local_current_projection @ grad_loss_over_batch[selected_edges]
                selected_norm = np.linalg.norm(selected_gradient)
                selected_gradient_for_update = selected_gradient / selected_norm if self.normalize_loss and selected_norm > 0 \
                                                                                 else selected_gradient
                self.beta = (Strctr.CM @ self.update_vec)**2
                Up_sqrd = np.zeros(Strctr.NE, dtype=float)
                Up_sqrd[selected_edges] = self.alpha * selected_gradient_for_update + self.beta[selected_edges]
                Up = np.zeros(Strctr.NE, dtype=float)
                Up[selected_edges] = local_current_projection @ np.sqrt(np.maximum(Up_sqrd[selected_edges], 0.0))
                update_vec = np.zeros(Strctr.NN, dtype=float)
                update_vec[selected_nodes] = local_current_map_dagger @ Up[selected_edges]
                projected_gradient = np.zeros(Strctr.NE, dtype=float)
                projected_gradient[selected_edges] = selected_gradient
                self.grad_loss_over_batch = projected_gradient
                projected_norm = np.linalg.norm(projected_gradient)
                self.grad_loss_over_batch_norm = projected_gradient / projected_norm if projected_norm > 0 else projected_gradient
                self.piecetal_selected_edges = selected_edges
                self.piecetal_local_current_map = local_current_map
                self.piecetal_current_projection = local_current_projection
                self.desired_update_Q = Up
            elif self.training_scheme in {'BEASTAL_NTC', 'partial_loss_NTC', 'Adjoint_current_noIn', 'Adjoint_pressure_noIn', 'Adjoint_pressure', 'DFA'}:
                if self.control == 'pressure':
                    previous_drop = np.matmul(Strctr.DM, self.update_vec)  # forestall inertia by Codex Sep11
                    # self.beta = previous_drop  # linear, doesn't work
                    self.beta = previous_drop**2  # forestall inertia by Codex Sep11
                elif self.control == 'current':
                    if self.cheat_know_R_in_evolution:  # CHEATING - you don't know T's for offset
                        R = State.R_in_t[-1]
                        T = State.T_in_t[-1]
                        temperature_excess = np.maximum(T - BigClass.Variabs.T_room, 0.0)
                        self.beta = BigClass.Strctr.G_T * temperature_excess / R
                    # elif self.training_scheme == 'DFA':
                    #     temperature_excess = np.maximum(State.random_T - BigClass.Variabs.T_room, 0.0)
                    #     self.beta = BigClass.Strctr.G_T * temperature_excess / State.random_R
                    else:  # WHAT IT ACTUALLY SHOULD BE
                        previous_current = np.matmul(Strctr.CM, self.update_vec)  # Approximate previous currents
                        self.beta =  previous_current**2  # this is the offset inserted into update vals
                
                # # zero beta if loss changes sign to let thermal equilibrium dictate resistances
                # if len(self.loss_in_t)>1:
                #     self.beta[self.loss_in_t[-2] * self.loss_in_t[-1] < 0] = 0

                if self.cheat_know_R_in_evolution:  # CHEATING, you don't know R
                    if BigClass.Variabs.grad_desc_use == "R":
                        self.grad_loss_R = grad_loss_over_batch.copy()
                        dRdT = State.dRdT_from_R(BigClass, R, T)
                        Up_sqrd = BigClass.Strctr.C_T * (-self.alpha * grad_loss_over_batch) / (BigClass.Variabs.dt * dRdT) / R + self.beta
                    else:  # grad_desc_use == "K"
                        self.grad_loss_K = grad_loss_over_batch.copy()
                        dKdT = State.dKdT_from_R(BigClass, R, T)
                        Up_sqrd = BigClass.Strctr.C_T * (-self.alpha * grad_loss_over_batch) / (BigClass.Variabs.dt * dKdT) / R + self.beta
                elif self.training_scheme == 'DFA':
                    if BigClass.Variabs.grad_desc_use == "K":
                        Up_sqrd = -self.alpha * Strctr.C_T * State.random_T**2 / (BigClass.Variabs.dt * Strctr.B) * grad_loss_over_batch + self.beta
                    else:  # grad_desc_use == "R"
                        Up_sqrd = self.alpha * Strctr.C_T * State.random_T**2 / (BigClass.Variabs.dt * Strctr.B * State.random_R**2) * grad_loss_over_batch + self.beta
                else:  # WHAT IT ACTUALY SHOULD BE
                    gradient = grad_loss_over_batch_norm if self.normalize_loss else grad_loss_over_batch
                    gradient_sign = -1 if BigClass.Variabs.grad_desc_use == "K" else 1
                    Up_sqrd = self.alpha * gradient_sign * gradient + self.beta

                Up = np.sqrt(np.maximum(Up_sqrd, 0))  # Good concoction Sep22
                # Up = np.maximum(self.alpha * gradient_sign * gradient + self.beta**2, 0)/self.Q_max*2  # No sqrt Nov24

                self.desired_update_Q = Up
                if self.control == "pressure":
                    update_vec = np.matmul(Strctr.DM_dagger, Up)
                    if len(Strctr.ground_nodes_arr):
                        update_vec -= update_vec[Strctr.ground_nodes_arr[0]]
                    if BigClass.Strctr.Ninter > 0:
                        for idx in BigClass.Strctr.inter_nodes_arr:
                            update_vec = np.insert(update_vec, idx, 0)
                elif self.control == "current":
                    # CM_dagger maps the desired edge-current update to the least-squares node-current command directly.
                    # The grounded node supplies the return current during the physical solve.
                    update_vec = np.matmul(Strctr.CM_dagger, Up)
                    # CM_dagger = Strctr.DM.T@(Strctr.DM @ Strctr.DM_dagger)
                    # update_vec = np.matmul(CM_dagger, Up)
        elif self.training_scheme == 'grad_desc':
            if BigClass.Variabs.grad_desc_use == 'K':
                self.grad_loss_K = self.grad_loss_over_batch
                # self.grad_loss_R = (-1/BigClass.State.R_in_t[-1]**2) * grad_loss_k
            else:
                self.grad_loss_R = self.grad_loss_over_batch
            R = BigClass.State.R_in_t[-1]
            T = BigClass.State.T_in_t[-1]
            self.desired_update_Q = self.calc_grad_desc_NTC_Q(BigClass, R, T)
            update_vec = self.update_vec_in_t[0]
        elif self.training_scheme in {"clamp_outputs", "nudge_outputs"}:
            update_vec = np.zeros(BigClass.Strctr.NN, dtype=float)
            update_vec[in_nodes] = np.mean(State.p_in_t[-self.batch_size:], axis=0)[in_nodes]
            if self.training_scheme == "clamp_outputs":
                update_vec[out_nodes] = np.mean(self.desired_in_t[-self.batch_size:], axis=0)
            else:  # self.training_scheme == "nudge_outputs"
                update_vec[out_nodes] = (1 - BigClass.Variabs.eta) * np.mean(State.output_in_t[-self.batch_size:], axis=0) + \
                                        BigClass.Variabs.eta * np.mean(self.desired_in_t[-self.batch_size:], axis=0)
        else:
            raise ValueError(f"Unknown training scheme: {self.training_scheme}")
        if self.control == "current" and self.cap_Q and self.training_scheme not in {'clamp_outputs', 'nudge_outputs'} and BigClass.Variabs.R_update in {"deltaR_NTC", "grad_desc"}:
            if self.training_scheme == 'grad_desc':  # fitted sources are already capped; retain the full ground return
                pass
            else:
                update_vec = np.clip(update_vec, -self.Q_max, self.Q_max)  # clip max current
                # update_vec = np.clip(update_vec, 0, self.Q_max)  # zero what's below zero
        if self.control == "current":
            self.update_source_vec = update_vec.copy()

        self.update_vec = copy.copy(update_vec)
        update_index = State.t - 1
        if not 0 <= update_index < self.iterations:
            raise IndexError(f"Cannot store update vector for t={State.t}; "
                             f"expected 1 <= t <= {self.iterations}.")
        self.update_vec_in_t[update_index] = update_vec

        if not self.supress_prints:
            if BigClass.Variabs.R_update == 'current':
                print('thermal contribution beta=', self.beta)
                print('Up_sqrd=', Up_sqrd)
                print('desired update Up = ', Up)
            if self.training_scheme in {'BEASTAL', 'BEASTAL_NTC', 'partial_loss_NTC', 'PIECETAL_NTC'}:
                print('grad of loss over batch=', grad_loss_over_batch)

    def calc_grad_loss(self, BigClass: "Big_Class", tb: Optional[int] = None) -> None:
        """Calculate and store one measurement's raw loss gradient."""
        State = BigClass.State
        Strctr = BigClass.Strctr
        in_nodes = copy.copy(BigClass.Strctr.input_nodes_arr)
        out_nodes = copy.copy(BigClass.Strctr.output_nodes_arr)
        ground_nodes = copy.copy(BigClass.Strctr.ground_nodes_arr)
        sample_index = len(self.loss_in_t) - 1 if tb is None else tb
        if self.training_scheme == 'grad_desc':
            Strctr = BigClass.Strctr
            desired = np.asarray(self.desired_in_t[sample_index], dtype=float)
            if BigClass.Variabs.grad_desc_use == 'K':
                _, grad_loss_vec = State.dK_grad_desc(Strctr, BigClass.Variabs.dK_step, desired, func='MSE')
            else:  # grad_desc_use == 'R'
                _, grad_loss_vec = State.dR_grad_desc(Strctr, BigClass.Variabs.dR_step, desired, func='MSE')
        elif self.control == "pressure":
            Strctr = BigClass.Strctr_fict if BigClass.Strctr.Ninter > 0 or BigClass.Strctr.net_type == 'beads' else BigClass.Strctr
            p = np.concatenate([State.p[in_nodes], State.p[out_nodes], State.p[ground_nodes]])
            if BigClass.Strctr.net_type == 'beads':
                out_nodes = Strctr.output_nodes_arr
            grad_loss_vec = matrix_functions.grad_loss_FC(Strctr.NE, p, Strctr.DM, out_nodes, Strctr.ground_nodes_arr, self.loss)
        else:  # current controlled
            Strctr = BigClass.Strctr  # BEASTAL
            if self.cheat_know_R_in_grad_loss:  # CHEATING - you don't really know R/K for grad
                Strctr.build_current_injection(State.R_in_t[-1])
            else:  # WHAT IT ACTUALLY SHOULD BE
                # Strctr.build_current_injection(Strctr.R_25)  # BEASTAL, only calculated once before loop
                pass
            p = np.zeros(Strctr.NN, dtype=float)  # Node voltages; ground remains zero.
            p[in_nodes] = State.p[in_nodes].ravel()
            p[out_nodes] = State.p[out_nodes].ravel()
            if Strctr.Ninter > 0:
                p[Strctr.inter_nodes_arr] = (np.mean(p[in_nodes]) + np.mean(p[out_nodes])) / 2  # Hidden-layer midpoint estimate.
            loss_for_gradient = np.asarray(self.loss, dtype=float).copy()
            if self.training_scheme == 'PIECETAL_NTC':
                pair_index = sample_index
                chosen_output_index = pair_index % Strctr.Nout
                loss_for_gradient[..., np.arange(Strctr.Nout) != chosen_output_index] = 0.0
            if self.training_scheme in ['Adjoint_current_noIn', 'Adjoint_pressure_noIn', 'Adjoint_pressure']:  
                if self.cheat_know_R_in_grad_loss:  # CHEATING - you don't really know R/K for grad
                    p_adjoint_obs = State.p_adjoint_in_t[-1].copy()
                    p_obs = State.p_in_t[-1].copy()
                else:
                    p_adjoint_obs = np.zeros([Strctr.NN])
                    p_obs = np.zeros(Strctr.NN)
                    p_adjoint_obs[out_nodes] = State.p_adjoint_in_t[-1][out_nodes]
                    p_obs[out_nodes] = State.p_in_t[-1][out_nodes]
                grad_loss_vec = (Strctr.DM @ p_adjoint_obs) * (Strctr.DM @ p_obs)
            else:
                if self.cheat_know_R_in_grad_loss:  # CHEATING - you don't really know R/K for grad
                    grad_loss_vec = matrix_functions.grad_loss_current(p, Strctr.DM, out_nodes, Strctr.ground_nodes_arr,
                                                                       loss_for_gradient, 1/BigClass.State.R_in_t[-1],
                                                                       parameter=BigClass.Variabs.grad_desc_use,
                                                                       type="partial" if self.training_scheme == 'partial_loss_NTC' else "full")
                elif self.training_scheme == "DFA":
                    grad_loss_vec = matrix_functions.grad_loss_current(p, Strctr.DM, out_nodes, Strctr.ground_nodes_arr,
                                                                                           loss_for_gradient, 1/State.random_R, parameter=BigClass.Variabs.grad_desc_use,
                                                                                           type="partial" if self.training_scheme == 'partial_loss_NTC' else "full")
                else:  # WHAT IT SHOULD ACTUALLY BE
                    grad_loss_vec = matrix_functions.grad_loss_current(p, Strctr.DM, out_nodes, Strctr.ground_nodes_arr,
                                                                       loss_for_gradient, 1/Strctr.R_25, parameter=BigClass.Variabs.grad_desc_use,
                                                                       type="partial" if self.training_scheme == 'partial_loss_NTC' else "full")
        if Strctr.frozen_ground:
            grad_loss_vec[Strctr.ground_edges] = 0
        self.grad_loss_vec = grad_loss_vec
        self.grad_loss_vec_in_t[sample_index] = grad_loss_vec
        grad_norm = np.linalg.norm(grad_loss_vec)
        grad_loss_vec_norm = grad_loss_vec / grad_norm if grad_norm > 0 else np.zeros_like(grad_loss_vec)
        self.grad_loss_vec_norm = grad_loss_vec_norm
        self.grad_loss_vec_norm_in_t[sample_index] = grad_loss_vec_norm

    def calc_adjoint_injection(self, loss: NDArray[float]) -> None:
        """Set the output-only pressure imposed during the adjoint intermediate state."""
        output_residual = loss[0] if loss.ndim > 1 else loss
        output_residual = output_residual.reshape(-1)
        self.adjoint_injection = self.alpha * output_residual

    def teacher_net_R(self, random_state: int, size: int, R_max: float | NDArray[np.float_], R_min: float | NDArray[np.float_]) -> NDArray[np.float_]:
        """Sample reproducible teacher resistances uniformly within scalar or per-edge bounds, without changing the global RNG."""
        lower = np.broadcast_to(np.asarray(R_min, dtype=float), (size,))
        upper = np.broadcast_to(np.asarray(R_max, dtype=float), (size,))
        return np.random.default_rng(random_state).uniform(lower, upper)
