"""Poisoning and defence experiments for federated diabetes learning."""

import copy
import math

import torch

from src.data_pipeline import (
    frame_to_tensors,
    load_processed_frame,
    make_client_summary,
    split_client_data,
)
from src.project_config import read_config, require_config_keys, require_section_keys
from src.training import (
    average_state_dicts,
    clone_state_dict,
    evaluate_model,
    load_processed_data,
    make_model,
    make_state_hash,
    save_metrics,
    save_model,
    set_seed,
    train_for_epochs,
)

def median_state_dicts(client_states):
    """Aggregates hospital weights using the median."""
    final_state = {}
    first_state = client_states[0]
    # Takes the middle hospital weight for each model parameter.
    for key in first_state:
        values = []
        for item in client_states:
            values.append(item[key])
        stacked = torch.stack(values, dim=0)
        new_value = torch.median(stacked, dim=0).values
        final_state[key] = new_value
    return final_state

def choose_aggregation_clients(client_results, defend):
    """Chooses which hospital updates are used by the server."""
    if not defend:
        return client_results
    kept_clients = []
    # Keeps the hospital updates that passed the anomaly check.
    for item in client_results:
        if item["used_in_aggregation"]:
            kept_clients.append(item)
    if len(kept_clients) == 0:
        # Falls back to all hospitals if the threshold removed everyone.
        kept_clients = client_results
    return kept_clients

def get_median(values):
    """Calculates the median update distance."""
    if len(values) == 0:
        return 0.0
    sorted_values = sorted(values)
    middle = len(sorted_values) // 2
    if len(sorted_values) % 2 == 1:
        result = sorted_values[middle]
    else:
        left_value = sorted_values[middle - 1]
        right_value = sorted_values[middle]
        result = (left_value + right_value) / 2.0
    return float(result)

def detect_suspicious_clients(client_results, multiplier):
    """Finds hospital updates that look unusually large."""
    distances = []
    for item in client_results:
        distances.append(float(item["update_distance"]))
    median = get_median(distances)
    absolute_diffs = []
    for value in distances:
        absolute_diffs.append(abs(value - median))
    median_abs_diff = get_median(absolute_diffs)
    # Median absolute deviation is less affected by one poisoned hospital.
    if median_abs_diff > 0:
        threshold = median + (median_abs_diff * multiplier)
    else:
        threshold = median * multiplier
    suspicious = []
    client_scores = []
    for item in client_results:
        if item["update_distance"] > threshold:
            suspicious.append(item["client_id"])
        score = 0.0
        if median_abs_diff > 0:
            score = (float(item["update_distance"]) - median) / median_abs_diff
        temp = {
            "client_id": item["client_id"],
            "update_distance": float(item["update_distance"]),
            "score": float(score),
        }
        client_scores.append(temp)
    result = {
        "median_distance": median,
        "median_abs_diff": median_abs_diff,
        "threshold": threshold,
        "suspicious_clients": suspicious,
        "client_scores": client_scores,
    }
    return result

def flip_labels(data, target_column):
    """Flips diabetes labels for the attack demo."""
    result = data.copy()
    # Uses a simple label-flip attack for the poisoned hospital.
    result[target_column] = 1 - result[target_column]
    return result

def calculate_update_distance(global_state, client_state):
    """Calculates how far a hospital update moved from global weights."""
    total = 0.0
    for key in global_state:
        diff = client_state[key] - global_state[key]
        value = torch.sum(diff * diff)
        total = total + float(value)
    result = math.sqrt(total)
    return result

def scale_client_update(global_state, client_state, scale):
    """Makes the poisoned hospital update larger."""
    result = {}
    for key in global_state:
        diff = client_state[key] - global_state[key]
        new_value = global_state[key] + diff * scale
        result[key] = new_value
    return result

def train_attack_client(global_model, client_data, config, client_id, attack_mode="scaled"):
    """Trains one hospital during the poisoning experiment."""
    training = config["training"]
    federated = config["federated"]
    poisoning = config["poisoning"]
    feature_columns = config["feature_columns"]
    target_column = config["target_column"]
    global_state = clone_state_dict(global_model)
    client_model = make_model(feature_columns, training)
    client_model.load_state_dict(copy.deepcopy(global_model.state_dict()))
    is_poisoned = client_id == int(poisoning["poisoned_client_id"])
    if attack_mode == "none":
        is_poisoned = False
    training_data = client_data
    if is_poisoned and attack_mode in ["label_flip", "scaled"]:
        # The poisoned hospital trains on flipped diabetes labels.
        training_data = flip_labels(client_data, target_column)
    train_x, train_y = frame_to_tensors(training_data, feature_columns, target_column)
    losses = train_for_epochs(
        client_model,
        train_x,
        train_y,
        training,
        int(federated["local_epochs"]),
        True,
    )
    client_state = clone_state_dict(client_model)
    if is_poisoned and attack_mode == "scaled":
        client_state = scale_client_update(
            global_state,
            client_state,
            float(poisoning["update_scale"]),
        )
    update_distance = calculate_update_distance(global_state, client_state)
    result = {
        "client_id": client_id,
        "state": client_state,
        "rows": int(len(client_data)),
        "loss": float(losses[-1]),
        "poisoned": is_poisoned,
        "attack_mode": attack_mode,
        "update_distance": update_distance,
        "used_in_aggregation": True,
    }
    return result

def remove_model_object(data):
    """Removes the PyTorch model before writing report JSON."""
    result = {}
    for key in data:
        if key != "model":
            result[key] = data[key]
    return result

def count_detection_rounds(round_results, client_id):
    """Counts how often the poisoned hospital was flagged."""
    count = 0
    for item in round_results:
        suspicious = item["detection"]["suspicious_clients"]
        if client_id in suspicious:
            count = count + 1
    return count

def make_poisoning_row(name, data):
    """Creates one report row for a poisoning scenario."""
    metrics = data["test_metrics"]
    result = {
        "scenario": name,
        "accuracy": float(metrics["accuracy"]),
        "precision": float(metrics["precision"]),
        "recall": float(metrics["recall"]),
        "f1": float(metrics["f1"]),
        "roc_auc": metrics["roc_auc"],
    }
    if result["roc_auc"] is not None:
        result["roc_auc"] = float(result["roc_auc"])
    return result

def make_poisoning_rows(items):
    """Creates all poisoning comparison rows for the report."""
    rows = []
    for name in items:
        row = make_poisoning_row(name, items[name])
        rows.append(row)
    return rows

def make_attack_summary(poisoned, defended, poisoned_client_id, extra_results=None):
    """Summarises how much the anomaly defence helped."""
    poisoned_f1 = poisoned["test_metrics"]["f1"]
    defended_f1 = defended["test_metrics"]["f1"]
    detected_rounds = count_detection_rounds(
        defended["round_results"],
        poisoned_client_id,
    )
    result = {
        "poisoned_fedavg_f1": poisoned_f1,
        "anomaly_defended_f1": defended_f1,
        "f1_improvement": defended_f1 - poisoned_f1,
        "poisoned_client_detected_rounds": detected_rounds,
    }
    if extra_results is not None:
        for name in extra_results:
            key = name + "_f1"
            result[key] = extra_results[name]["test_metrics"]["f1"]
    return result

def make_attack_round_summary(round_number, client_results, detection, test_metrics, model_hash):
    """Creates the saved summary for one poisoned FL round."""
    clients = []
    for item in client_results:
        temp = {
            "client_id": item["client_id"],
            "rows": item["rows"],
            "loss": item["loss"],
            "poisoned": item["poisoned"],
            "attack_mode": item["attack_mode"],
            "update_distance": item["update_distance"],
            "used_in_aggregation": item["used_in_aggregation"],
        }
        clients.append(temp)
    result = {
        "round": round_number,
        "model_hash": model_hash,
        "detection": detection,
        "clients": clients,
        "test_metrics": test_metrics,
    }
    return result

def check_poisoning_config(config):
    """Checks the poisoning experiment config."""
    require_config_keys(
        config,
        [
            "seed",
            "processed_train_path",
            "processed_test_path",
            "feature_columns",
            "target_column",
            "training",
            "federated",
            "clients",
            "poisoning",
        ],
        "poisoning example",
    )
    require_section_keys(
        config,
        "training",
        ["batch_size", "learning_rate", "hidden_size", "threshold"],
    )
    require_section_keys(
        config,
        "federated",
        ["rounds", "local_epochs"],
    )
    require_section_keys(
        config,
        "clients",
        ["count", "split_column", "split_method"],
    )
    require_section_keys(
        config,
        "poisoning",
        [
            "poisoned_client_id",
            "update_scale",
            "anomaly_multiplier",
            "metrics_path",
            "poisoned_model_path",
            "defended_model_path",
        ],
    )

def run_one_attack_experiment(
    config,
    client_data_list,
    test_x,
    test_y,
    defend,
    attack_mode="scaled",
    aggregation_method="average",
    scenario_name=None,
    progress_callback=None,
):
    """Runs one federated poisoning or defence scenario."""
    training = config["training"]
    federated = config["federated"]
    poisoning = config["poisoning"]
    global_model = make_model(config["feature_columns"], training)
    round_results = []
    threshold = float(training["threshold"])
    total_rounds = int(federated["rounds"])
    if scenario_name is None:
        scenario_name = attack_mode + "_" + aggregation_method
    for round_index in range(total_rounds):
        round_number = round_index + 1
        if progress_callback is not None:
            message = scenario_name + " round " + str(round_number) + "/" + str(total_rounds)
            progress_callback(message)
        client_results = []
        for index in range(len(client_data_list)):
            client_id = index + 1
            item = client_data_list[index]
            result = train_attack_client(
                global_model,
                item,
                config,
                client_id,
                attack_mode,
            )
            client_results.append(result)
        detection = detect_suspicious_clients(
            client_results,
            float(poisoning["anomaly_multiplier"]),
        )
        if defend:
            # Suspicious hospital updates are removed before aggregation.
            for item in client_results:
                if item["client_id"] in detection["suspicious_clients"]:
                    item["used_in_aggregation"] = False
        kept_clients = choose_aggregation_clients(client_results, defend)
        client_states = []
        client_sizes = []
        for item in kept_clients:
            client_states.append(item["state"])
            client_sizes.append(item["rows"])
        if aggregation_method == "median":
            new_state = median_state_dicts(client_states)
        else:
            new_state = average_state_dicts(client_states, client_sizes)
        global_model.load_state_dict(new_state)
        test_metrics = evaluate_model(global_model, test_x, test_y, threshold)
        model_hash = make_state_hash(global_model.state_dict())
        round_summary = make_attack_round_summary(
            round_number,
            client_results,
            detection,
            test_metrics,
            model_hash,
        )
        round_results.append(round_summary)
    test_metrics = evaluate_model(global_model, test_x, test_y, threshold)
    if progress_callback is not None:
        message = scenario_name + " finished with F1 " + str(round(test_metrics["f1"], 4))
        progress_callback(message)
    result = {
        "attack_mode": attack_mode,
        "defended": bool(defend),
        "aggregation_method": aggregation_method,
        "test_metrics": test_metrics,
        "round_results": round_results,
        "model": global_model,
    }
    return result

def run_poisoning_example_from_config(config, progress_callback=None):
    """Runs all diabetes poisoning comparison scenarios."""
    check_poisoning_config(config)
    clients_config = config["clients"]
    poisoning = config["poisoning"]
    set_seed(int(config["seed"]))
    train_data = load_processed_frame(
        config["processed_train_path"],
        config["feature_columns"],
        config["target_column"],
    )
    test_x, test_y = load_processed_data(
        config["processed_test_path"],
        config["feature_columns"],
        config["target_column"],
    )
    client_data_list = split_client_data(train_data, clients_config)
    clean = run_one_attack_experiment(
        config,
        client_data_list,
        test_x,
        test_y,
        False,
        "none",
        "average",
        "clean FedAvg",
        progress_callback,
    )
    set_seed(int(config["seed"]))
    label_flip = run_one_attack_experiment(
        config,
        client_data_list,
        test_x,
        test_y,
        False,
        "label_flip",
        "average",
        "label-flip attack",
        progress_callback,
    )
    set_seed(int(config["seed"]))
    poisoned = run_one_attack_experiment(
        config,
        client_data_list,
        test_x,
        test_y,
        False,
        "scaled",
        "average",
        "scaled attack",
        progress_callback,
    )
    set_seed(int(config["seed"]))
    defended = run_one_attack_experiment(
        config,
        client_data_list,
        test_x,
        test_y,
        True,
        "scaled",
        "average",
        "anomaly defended",
        progress_callback,
    )
    set_seed(int(config["seed"]))
    median_defended = run_one_attack_experiment(
        config,
        client_data_list,
        test_x,
        test_y,
        False,
        "scaled",
        "median",
        "median defended",
        progress_callback,
    )
    client_summaries = []
    for index in range(len(client_data_list)):
        client_id = index + 1
        temp = make_client_summary(
            client_data_list[index],
            client_id,
            clients_config["split_column"],
            config["target_column"],
        )
        client_summaries.append(temp)
    save_model(
        poisoned["model"],
        config,
        poisoning["poisoned_model_path"],
    )
    save_model(
        defended["model"],
        config,
        poisoning["defended_model_path"],
    )
    poisoned_client_id = int(poisoning["poisoned_client_id"])
    attack_summary = make_attack_summary(
        poisoned,
        defended,
        poisoned_client_id,
        {
            "clean_fedavg": clean,
            "label_flip_only": label_flip,
            "median_defended": median_defended,
        },
    )
    comparison_items = {
        "clean_fedavg": clean,
        "label_flip_only": label_flip,
        "scaled_attack": poisoned,
        "anomaly_defended": defended,
        "median_defended": median_defended,
    }
    comparison_rows = make_poisoning_rows(
        comparison_items,
    )
    final_result = {
        "poisoned_client_id": poisoned_client_id,
        "update_scale": float(poisoning["update_scale"]),
        "anomaly_multiplier": float(poisoning["anomaly_multiplier"]),
        "attack_summary": attack_summary,
        "comparison_rows": comparison_rows,
        "client_summaries": client_summaries,
        "clean_fedavg": remove_model_object(clean),
        "label_flip_only": remove_model_object(label_flip),
        "poisoned_fedavg": remove_model_object(poisoned),
        "anomaly_defended": remove_model_object(defended),
        "median_defended": remove_model_object(median_defended),
        "poisoned_model_path": poisoning["poisoned_model_path"],
        "defended_model_path": poisoning["defended_model_path"],
    }
    save_metrics(final_result, poisoning["metrics_path"])
    return final_result

def run_poisoning_example(config_path=None, progress_callback=None):
    """Loads config and runs the poisoning experiment."""
    config = read_config(config_path)
    result = run_poisoning_example_from_config(config, progress_callback)
    return result
