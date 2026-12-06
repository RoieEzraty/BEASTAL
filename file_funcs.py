from __future__ import annotations
import csv
import json
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.image as mpimg
import pandas as pd

import copy
from os import PathLike
from pathlib import Path

from typing import Tuple, List, Dict, Any
from typing import TYPE_CHECKING
from numpy.typing import NDArray
from brokenaxes import brokenaxes
from matplotlib.patches import FancyArrowPatch
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from matplotlib.lines import Line2D
from matplotlib.colors import LogNorm

import statistical_analysis as statistics

if TYPE_CHECKING:
    from Big_Class import Big_Class
    from Color_Scheme import Color_Scheme


def read_importants_csv(file_path: str | PathLike[str]) -> pd.DataFrame:
    """Read exported histories, decoding JSON arrays and retaining numeric t and MSE."""
    array_columns = ("input", "measured_output", "node_values", "loss", "update_values", "grad_loss_over_batch", "Rs")
    return pd.read_csv(file_path, converters={column: json.loads for column in array_columns})


def import_performance_afo_option(file_path: str | PathLike[str]) -> pd.DataFrame:
    """Read an option's deterministic test MSE means and population stds, indexed by run_name."""
    return pd.read_csv(file_path, index_col='run_name')


def export_importants_csv(BigClass: "Big_Class", file_path: str | PathLike[str]) -> None:
    """Export the principal network histories to one CSV row per update time.

    The array-valued columns are JSON arrays. Input, measured output, measured
    node values, and per-output loss have shape ``(Nvalues, batch_size)`` in
    each row, with one column per measurement in the batch. Combined
    input/output update values, the loss gradient averaged over the batch, and
    resistances are one-dimensional. MSE is the normalized scalar loss averaged
    over the batch. The initial update values and resistances are omitted; each
    row therefore contains the values resulting from that batch's averaged
    update. Four additional columns repeat the initial/final deterministic test
    MSE and population std across test inputs, recorded before/after training.

    Parameters
    ----------
    BigClass
        Simulation classes containing the recorded time histories.
    file_path
        Destination CSV filename.
    """
    State = BigClass.State
    Sprvsr = BigClass.Sprvsr
    n_updates = int(State.t)
    batch_size = int(Sprvsr.batch_size)
    histories = {"input": Sprvsr.input_drawn_in_t, "measured_output": State.output_in_t, "node_values": State.p_in_t,
                  "input_update": Sprvsr.input_update_in_t[1:], "output_update": Sprvsr.output_update_in_t[1:],
                  "loss": Sprvsr.loss_in_t, "MSE": Sprvsr.loss_scalar_in_t_over_batch,
                  "grad_loss": Sprvsr.grad_loss_vec_in_t, "Rs": State.R_in_t[1:]}

    measurement_names = ("input", "measured_output", "node_values", "loss", "grad_loss")
    for name in measurement_names:
        history = histories[name]
        required_length = n_updates * batch_size
        if len(history) < required_length:
            raise ValueError(f"Cannot export {n_updates} batches of size {batch_size}: {name} contains only "
                             f"{len(history)} entries.")
    for name in ("input_update", "output_update", "MSE", "Rs"):
        history = histories[name]
        if len(history) < n_updates:
            raise ValueError(f"Cannot export {n_updates} updates: {name} contains only " f"{len(history)} entries.")

    destination = Path(file_path)
    with destination.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["t", "input", "measured_output", "node_values", "loss", "MSE", "update_values",
                         "grad_loss_over_batch", "Rs", "initial_test_loss", "initial_test_loss_std", "final_test_loss", "final_test_loss_std"])
        for t in range(1, n_updates + 1):
            batch_start = (t - 1) * batch_size
            batch_end = t * batch_size
            inputs = np.stack([np.asarray(value).ravel() for value in histories["input"][batch_start:batch_end]], axis=1)
            measured_outputs = np.stack([np.asarray(value).ravel() for value in histories["measured_output"][batch_start:batch_end]], axis=1)
            node_values = np.stack([np.asarray(value).ravel() for value in histories["node_values"][batch_start:batch_end]], axis=1)
            # Loss functions place the current sample first; it has one value
            # per measured output. Retain every current-sample loss in the batch.
            losses = np.stack([(value[0] if value.ndim > 1 else value).ravel()
                               for value in map(np.asarray, histories["loss"][batch_start:batch_end])], axis=1)
            grad_loss_over_batch = np.mean(np.asarray(histories["grad_loss"][batch_start:batch_end]), axis=0).ravel()
            update_values = np.concatenate((np.asarray(histories["input_update"][t - 1]).ravel(),
                                            np.asarray(histories["output_update"][t - 1]).ravel()))
            writer.writerow([t, json.dumps(inputs.tolist()), json.dumps(measured_outputs.tolist()),
                             json.dumps(node_values.tolist()), json.dumps(losses.tolist()), histories["MSE"][t - 1],
                             json.dumps(update_values.tolist()), json.dumps(grad_loss_over_batch.tolist()),
                             json.dumps(np.asarray(histories["Rs"][t - 1]).tolist()),
                             Sprvsr.initial_test_loss, Sprvsr.initial_test_loss_std, Sprvsr.final_test_loss, Sprvsr.final_test_loss_std])

def export_performance_afo_option(base_folder: str | PathLike[str], run_names: List[str], file_path: str | PathLike[str] | None = None) -> None:
    """Create final_MSE_comparison.csv inside one option's run folder.

    run_names contains run suffixes or complete CSV filenames/stems. Each row
    records the option (folder name), initial_MSE, initial_MSE_std, final_MSE,
    and final_MSE_std, copied from the four deterministic test columns in each
    importants CSV. Old CSVs without test statistics must be regenerated by
    training and exporting again; training losses are never substituted.
    file_path optionally selects another destination; existing CSVs are preserved.
    """
    base_folder = Path(base_folder)
    comparison_rows = []
    for run_name in run_names:
        run_stem = run_name.removesuffix('.csv')
        filename = base_folder / f'{run_stem}.csv'
        if not filename.is_file():
            filename, = base_folder.glob(f'importants*{run_stem}.csv')
        test_columns = ['initial_test_loss', 'initial_test_loss_std', 'final_test_loss', 'final_test_loss_std']
        reference_df = pd.read_csv(filename, usecols=test_columns, nrows=1)
        row = {'run_name': run_name, 'option': base_folder.name}
        for stage in ('initial', 'final'):
            row[f'{stage}_MSE'] = reference_df[f'{stage}_test_loss'].iloc[0]
            row[f'{stage}_MSE_std'] = reference_df[f'{stage}_test_loss_std'].iloc[0]
        comparison_rows.append(row)
    final_MSE_comparison = pd.DataFrame(comparison_rows).set_index('run_name')
    destination = base_folder / 'final_MSE_comparison.csv' if file_path is None else Path(file_path)
    final_MSE_comparison.to_csv(destination, mode='x')
