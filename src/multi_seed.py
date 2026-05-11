"""Multi-seed checks for the diabetes BCFL experiments."""

import copy
import csv
import math

from src.project_config import save_json
from src.training import run_training_from_config
from src.data_pipeline import run_pipeline_from_config
from src.training import run_fedavg_training_from_config
from src.training import run_fedprox_training_from_config
from src.poisoning_example import run_poisoning_example_from_config
from src.project_config import make_project_path, read_config, require_section_keys

METRIC_NAMES = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
]

def get_mean(values):
    """Calculates the mean metric across seeds."""
    if len(values) == 0:
        return None
    total = 0.0
    for item in values:
        total = total + float(item)
    result = total / len(values)
    return result

def get_std(values):
    """Calculates metric spread across seeds."""
    if len(values) <= 1:
        return 0.0
    mean_value = get_mean(values)
    total = 0.0
    for item in values:
        diff = float(item) - mean_value
        total = total + (diff * diff)
    variance = total / (len(values) - 1)
    result = math.sqrt(variance)
    return result

def make_seed_text(seed):
    """Creates a seed label for saved experiment files."""
    result = "seed_" + str(seed)
    return result

def make_seed_config(config, seed):
    """Creates a diabetes experiment config for one seed."""
    new_config = copy.deepcopy(config)
    experiment = new_config["multi_seed"]
    seed_text = make_seed_text(seed)
    metrics_dir = experiment["metrics_dir"]
    model_dir = experiment["model_dir"]
    new_config["seed"] = int(seed)
    new_config["processed_train_path"] = metrics_dir + "/" + seed_text + "_train.csv"
    new_config["processed_test_path"] = metrics_dir + "/" + seed_text + "_test.csv"
    new_config["summary_path"] = metrics_dir + "/" + seed_text + "_data_summary.json"
    new_config["central_model_path"] = model_dir + "/central_" + seed_text + ".pt"
    new_config["central_metrics_path"] = metrics_dir + "/central_" + seed_text + ".json"
    new_config["fedavg_model_path"] = model_dir + "/fedavg_" + seed_text + ".pt"
    new_config["fedavg_metrics_path"] = metrics_dir + "/fedavg_" + seed_text + ".json"
    new_config["fedprox_model_path"] = model_dir + "/fedprox_" + seed_text + ".pt"
    new_config["fedprox_metrics_path"] = metrics_dir + "/fedprox_" + seed_text + ".json"
    new_config["poisoning"]["metrics_path"] = metrics_dir + "/poisoning_" + seed_text + ".json"
    new_config["poisoning"]["poisoned_model_path"] = model_dir + "/poisoned_" + seed_text + ".pt"
    new_config["poisoning"]["defended_model_path"] = model_dir + "/defended_" + seed_text + ".pt"
    return new_config

def make_result_row(seed, name, metrics):
    """Creates one row for a seeded diabetes run."""
    result = {
        "seed": int(seed),
        "name": name,
    }
    for metric_name in METRIC_NAMES:
        value = metrics.get(metric_name)
        if value is None:
            result[metric_name] = None
        else:
            result[metric_name] = float(value)
    return result

def collect_poisoning_rows(seed, poisoning_result):
    """Collects poisoning rows from one seeded run."""
    rows = []
    for item in poisoning_result["comparison_rows"]:
        name = "poisoning_" + item["scenario"]
        row = make_result_row(seed, name, item)
        rows.append(row)
    return rows

def get_names(rows):
    """Gets unique model or poisoning scenario names."""
    names = []
    for item in rows:
        if item["name"] not in names:
            names.append(item["name"])
    return names

def get_metric_values(rows, name, metric_name):
    """Gets metric values for one model across seeds."""
    values = []
    for item in rows:
        if item["name"] == name:
            value = item.get(metric_name)
            if value is not None:
                values.append(float(value))
    return values

def make_summary_rows(rows):
    """Calculates mean and standard deviation rows for the report."""
    names = get_names(rows)
    summary = []
    for name in names:
        item = {
            "name": name,
        }
        run_count = 0
        for row in rows:
            if row["name"] == name:
                run_count = run_count + 1
        item["runs"] = run_count
        for metric_name in METRIC_NAMES:
            values = get_metric_values(rows, name, metric_name)
            mean_key = metric_name + "_mean"
            std_key = metric_name + "_std"
            item[mean_key] = get_mean(values)
            item[std_key] = get_std(values)
        summary.append(item)
    return summary

def save_summary_csv(rows, output_path):
    """Saves the multi-seed diabetes summary as CSV."""
    file_path = make_project_path(output_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    field_names = ["name", "runs"]
    for metric_name in METRIC_NAMES:
        field_names.append(metric_name + "_mean")
        field_names.append(metric_name + "_std")
    with file_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=field_names)
        writer.writeheader()
        for item in rows:
            writer.writerow(item)

def run_one_seed(config, seed, include_poisoning):
    """Runs the main diabetes experiments for one seed."""
    seed_config = make_seed_config(config, seed)
    rows = []
    # Rebuilds the train/test split for this seed.
    run_pipeline_from_config(seed_config)
    central = run_training_from_config(seed_config)
    rows.append(make_result_row(seed, "centralized", central["test_metrics"]))
    fedavg = run_fedavg_training_from_config(seed_config)
    rows.append(make_result_row(seed, "fedavg", fedavg["test_metrics"]))
    fedprox = run_fedprox_training_from_config(seed_config)
    rows.append(make_result_row(seed, "fedprox", fedprox["test_metrics"]))
    if include_poisoning:
        poisoning = run_poisoning_example_from_config(seed_config)
        extra_rows = collect_poisoning_rows(seed, poisoning)
        for item in extra_rows:
            rows.append(item)
    return rows

def run_multi_seed_experiment(config_path=None):
    """Runs the diabetes project over several random seeds."""
    config = read_config(config_path)
    require_section_keys(
        config,
        "multi_seed",
        ["seeds", "metrics_path", "csv_path", "metrics_dir", "model_dir"],
    )
    experiment = config["multi_seed"]
    seeds = experiment["seeds"]
    include_poisoning = bool(experiment.get("include_poisoning", True))
    run_rows = []
    for seed in seeds:
        # Keeps each seed's metrics and models in separate files.
        seed_rows = run_one_seed(config, seed, include_poisoning)
        for item in seed_rows:
            run_rows.append(item)
    summary_rows = make_summary_rows(run_rows)
    final_result = {
        "seeds": seeds,
        "include_poisoning": include_poisoning,
        "runs": run_rows,
        "summary": summary_rows,
        "metrics_path": experiment["metrics_path"],
        "csv_path": experiment["csv_path"],
    }
    save_json(final_result, experiment["metrics_path"])
    save_summary_csv(summary_rows, experiment["csv_path"])
    return final_result
