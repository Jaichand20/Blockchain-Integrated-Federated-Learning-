"""Report tables, figures, and SHAP outputs for the diabetes project."""

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.project_config import (
    load_json,
    make_project_path,
    read_config,
    require_config_keys,
    require_section_keys,
    save_json,
)
from src.training import DiabetesModel

def start_plotting():
    """Starts matplotlib without opening a desktop window."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt

def save_bar_chart(labels, values, title, output_path):
    """Saves an F1 chart for the report."""
    plt = start_plotting()
    file_path = make_project_path(output_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.bar(labels, values)
    plt.ylabel("F1 score")
    plt.title(title)
    plt.ylim(0, 1)
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(file_path, dpi=200, bbox_inches="tight")
    plt.close()

def save_line_chart(series_list, title, output_path):
    """Saves the federated-round F1 chart."""
    plt = start_plotting()
    file_path = make_project_path(output_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 5))
    for item in series_list:
        plt.plot(
            item["rounds"],
            item["values"],
            marker="o",
            linewidth=2,
            label=item["label"],
        )
    plt.xlabel("Round")
    plt.ylabel("F1 score")
    plt.title(title)
    plt.ylim(0, 1)
    plt.legend()
    plt.tight_layout()
    plt.savefig(file_path, dpi=200, bbox_inches="tight")
    plt.close()

def rows_to_labels_and_f1(rows, name_key):
    """Pulls model names and F1 scores from result rows."""
    labels = []
    values = []
    for item in rows:
        labels.append(str(item[name_key]))
        values.append(float(item["f1"]))
    return labels, values

def make_round_series(label, data):
    """Creates one F1 line from federated round results."""
    rounds = []
    values = []
    for item in data["round_results"]:
        rounds.append(int(item["round"]))
        values.append(float(item["test_metrics"]["f1"]))
    result = {
        "label": label,
        "rounds": rounds,
        "values": values,
    }
    return result

def save_model_comparison_figure(config, figures):
    """Saves the central/local/FedAvg/FedProx comparison figure."""
    rows = load_json(config["comparison_json_path"])
    labels, values = rows_to_labels_and_f1(rows, "model")
    output_path = figures["model_comparison_f1_path"]
    save_bar_chart(
        labels,
        values,
        "Model comparison",
        output_path,
    )
    return output_path

def save_poisoning_figure(config, figures):
    """Saves the poisoning and defence comparison figure."""
    data = load_json(config["poisoning"]["metrics_path"])
    labels, values = rows_to_labels_and_f1(data["comparison_rows"], "scenario")
    output_path = figures["poisoning_defense_f1_path"]
    save_bar_chart(
        labels,
        values,
        "Poisoning and defense comparison",
        output_path,
    )
    return output_path

def save_federated_round_figure(config, figures):
    """Saves the FedAvg and FedProx round-by-round figure."""
    fedavg = load_json(config["fedavg_metrics_path"])
    fedprox = load_json(config["fedprox_metrics_path"])
    series_list = []
    series_list.append(make_round_series("fedavg", fedavg))
    series_list.append(make_round_series("fedprox", fedprox))
    output_path = figures["federated_round_f1_path"]
    save_line_chart(
        series_list,
        "Federated F1 by round",
        output_path,
    )
    return output_path

def run_figures(config_path=None):
    """Creates the figures used in the results chapter."""
    config = read_config(config_path)
    require_config_keys(
        config,
        [
            "comparison_json_path",
            "fedavg_metrics_path",
            "fedprox_metrics_path",
            "poisoning",
            "figures",
        ],
        "figures",
    )
    require_section_keys(config, "poisoning", ["metrics_path"])
    require_section_keys(
        config,
        "figures",
        [
            "model_comparison_f1_path",
            "poisoning_defense_f1_path",
            "federated_round_f1_path",
        ],
    )
    figures = config["figures"]
    paths = []
    paths.append(save_model_comparison_figure(config, figures))
    paths.append(save_poisoning_figure(config, figures))
    paths.append(save_federated_round_figure(config, figures))
    result = {
        "figure_paths": paths,
    }
    return result

class ShapModelWrapper(nn.Module):
    """Wraps the diabetes model so SHAP gets a column output."""
    def __init__(self, model):
        """Stores the trained diabetes model."""
        super().__init__()
        self.model = model

    def forward(self, data):
        """Runs the wrapped diabetes model."""
        result = self.model(data)
        result = result.view(-1, 1)
        return result

def load_trained_model(model_path, feature_columns, hidden_size):
    """Loads the saved diabetes model for SHAP."""
    file_path = make_project_path(model_path)
    if not file_path.exists():
        message = "Saved diabetes model was not found: " + str(file_path)
        raise FileNotFoundError(message)
    checkpoint = torch.load(file_path, map_location="cpu")
    model = DiabetesModel(len(feature_columns), hidden_size)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model

def load_feature_frame(csv_path, feature_columns):
    """Loads patient feature columns for SHAP."""
    file_path = make_project_path(csv_path)
    if not file_path.exists():
        message = "Prepared patient data was not found: " + str(file_path)
        raise FileNotFoundError(message)
    data = pd.read_csv(file_path)
    result = data[feature_columns].copy()
    return result

def choose_rows(data, row_count):
    """Chooses a small patient sample for SHAP."""
    if row_count > len(data):
        row_count = len(data)
    result = data.head(row_count).copy()
    return result

def make_tensor(data):
    """Converts patient features to a float tensor."""
    values = data.to_numpy(dtype=np.float32)
    result = torch.tensor(values, dtype=torch.float32)
    return result

def fix_shap_values(values):
    """Normalises SHAP values from DeepExplainer."""
    result = values
    if isinstance(values, list):
        result = values[0]
    result = np.array(result)
    if len(result.shape) == 3:
        result = result[:, :, 0]
    return result

def make_feature_importance(shap_values, feature_columns):
    """Calculates global SHAP importance for diabetes features."""
    result = []
    values = np.abs(shap_values).mean(axis=0)
    for index in range(len(feature_columns)):
        item = {
            "feature": feature_columns[index],
            "mean_abs_shap": float(values[index]),
        }
        result.append(item)
    result = sorted(result, key=lambda item: item["mean_abs_shap"], reverse=True)
    return result

def make_readable_feature_label(feature_name):
    """Makes feature names easier to read in report figures."""
    result = str(feature_name).replace("_", " ")
    return result

def save_global_plot(shap_values, sample_data, feature_columns, output_path):
    """Saves the global diabetes feature-importance plot."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    file_path = make_project_path(output_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    feature_importance = make_feature_importance(shap_values, feature_columns)
    top_features = feature_importance[:10]
    plot_rows = sorted(top_features, key=lambda item: item["mean_abs_shap"])
    labels = []
    values = []
    for item in plot_rows:
        labels.append(make_readable_feature_label(item["feature"]))
        values.append(float(item["mean_abs_shap"]))

    fig, axis = plt.subplots(figsize=(9, 6))
    axis.barh(labels, values, color="#4c78a8")
    axis.set_xlabel("Mean absolute SHAP value", labelpad=10)
    axis.set_title("SHAP global feature importance")
    axis.tick_params(axis="y", labelsize=9)
    fig.subplots_adjust(left=0.32, right=0.97, bottom=0.16, top=0.90)
    plt.savefig(file_path, dpi=200, bbox_inches="tight")
    plt.close()

def save_local_plot(shap_values, sample_data, feature_columns, sample_index, output_path):
    """Saves one patient-level diabetes explanation plot."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    file_path = make_project_path(output_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    values = shap_values[sample_index]
    feature_rows = []
    for index in range(len(feature_columns)):
        item = {
            "feature": feature_columns[index],
            "value": float(values[index]),
            "abs_value": abs(float(values[index])),
        }
        feature_rows.append(item)
    feature_rows = sorted(feature_rows, key=lambda item: item["abs_value"])
    labels = []
    plot_values = []
    for item in feature_rows:
        labels.append(item["feature"])
        plot_values.append(item["value"])
    plt.figure(figsize=(8, 5))
    plt.barh(labels, plot_values)
    plt.axvline(0, color="black", linewidth=1)
    plt.xlabel("SHAP value")
    plt.title("Local explanation for one diabetes prediction")
    plt.tight_layout()
    plt.savefig(file_path, dpi=200, bbox_inches="tight")
    plt.close()

def run_explainability(config_path=None):
    """Runs SHAP explainability for the trained diabetes model."""
    config = read_config(config_path)
    require_config_keys(
        config,
        [
            "processed_train_path",
            "processed_test_path",
            "feature_columns",
            "training",
            "explainability",
        ],
        "explainability",
    )
    require_section_keys(config, "training", ["hidden_size"])
    require_section_keys(
        config,
        "explainability",
        [
            "model_path",
            "summary_path",
            "global_plot_path",
            "local_plot_path",
            "background_rows",
            "sample_rows",
            "local_sample_index",
        ],
    )
    explain = config["explainability"]
    feature_columns = config["feature_columns"]
    hidden_size = int(config["training"]["hidden_size"])
    model = load_trained_model(explain["model_path"], feature_columns, hidden_size)
    wrapped_model = ShapModelWrapper(model)
    train_data = load_feature_frame(config["processed_train_path"], feature_columns)
    test_data = load_feature_frame(config["processed_test_path"], feature_columns)
    background_rows = int(explain["background_rows"])
    sample_rows = int(explain["sample_rows"])
    background = choose_rows(train_data, background_rows)
    sample_data = choose_rows(test_data, sample_rows)
    background_tensor = make_tensor(background)
    sample_tensor = make_tensor(sample_data)
    import shap
    # Uses training patients as background examples for SHAP.
    explainer = shap.DeepExplainer(wrapped_model, background_tensor)
    raw_values = explainer.shap_values(sample_tensor)
    shap_values = fix_shap_values(raw_values)
    local_index = int(explain["local_sample_index"])
    if local_index >= len(sample_data):
        local_index = 0
    importance = make_feature_importance(shap_values, feature_columns)
    save_global_plot(
        shap_values,
        sample_data,
        feature_columns,
        explain["global_plot_path"],
    )
    save_local_plot(
        shap_values,
        sample_data,
        feature_columns,
        local_index,
        explain["local_plot_path"],
    )
    summary = {
        "model_path": explain["model_path"],
        "background_rows": int(len(background)),
        "sample_rows": int(len(sample_data)),
        "local_sample_index": local_index,
        "global_plot_path": explain["global_plot_path"],
        "local_plot_path": explain["local_plot_path"],
        "feature_importance": importance,
    }
    save_json(summary, explain["summary_path"])
    return summary

def get_metric_value(metrics, name):
    """Reads one saved diabetes model metric."""
    value = metrics.get(name)
    if value is None:
        return None
    return float(value)

def make_result_row(name, metrics):
    """Creates one row for the diabetes model comparison."""
    result = {
        "model": name,
        "accuracy": get_metric_value(metrics, "accuracy"),
        "precision": get_metric_value(metrics, "precision"),
        "recall": get_metric_value(metrics, "recall"),
        "f1": get_metric_value(metrics, "f1"),
        "roc_auc": get_metric_value(metrics, "roc_auc"),
    }
    return result

def load_central_row(config):
    """Loads the centralised diabetes result row."""
    data = load_json(config["central_metrics_path"])
    result = make_result_row("centralized", data["test_metrics"])
    return result

def load_local_row(config):
    """Loads the local-only hospital result row."""
    data = load_json(config["local_metrics_path"])
    metrics = data["average_test_metrics"]
    result = make_result_row("local_only_average", metrics)
    return result

def load_fedavg_row(config):
    """Loads the FedAvg hospital result row."""
    data = load_json(config["fedavg_metrics_path"])
    result = make_result_row("fedavg", data["test_metrics"])
    return result

def load_fedprox_row(config):
    """Loads the FedProx hospital result row."""
    data = load_json(config["fedprox_metrics_path"])
    result = make_result_row("fedprox", data["test_metrics"])
    return result

def save_comparison_csv(rows, output_path):
    """Saves the diabetes model comparison table as CSV."""
    file_path = make_project_path(output_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    data = pd.DataFrame(rows)
    data.to_csv(file_path, index=False)

def run_results_summary(config_path=None):
    """Creates the result comparison files for the report."""
    config = read_config(config_path)
    require_config_keys(
        config,
        [
            "central_metrics_path",
            "local_metrics_path",
            "fedavg_metrics_path",
            "fedprox_metrics_path",
            "comparison_output_path",
            "comparison_json_path",
        ],
        "results summary",
    )
    rows = []
    # Keeps the report table in the same order as the experiments.
    rows.append(load_central_row(config))
    rows.append(load_local_row(config))
    rows.append(load_fedavg_row(config))
    rows.append(load_fedprox_row(config))
    save_comparison_csv(rows, config["comparison_output_path"])
    save_json(rows, config["comparison_json_path"])
    result = {
        "rows": rows,
        "csv_path": config["comparison_output_path"],
        "json_path": config["comparison_json_path"],
    }
    return result
