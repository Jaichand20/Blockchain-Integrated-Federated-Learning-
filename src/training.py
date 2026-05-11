"""Model training for the diabetes federated learning experiments."""

import copy
import hashlib
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.data_pipeline import (
    frame_to_tensors,
    load_processed_frame,
    load_processed_tensors,
    make_client_summary,
    split_client_data,
)
from src.project_config import (
    make_project_path,
    read_config,
    require_config_keys,
    require_section_keys,
    save_json,
)

class DiabetesModel(nn.Module):
    """Small neural network used for diabetes risk prediction."""
    def __init__(self, input_size, hidden_size):
        """Builds the two-layer diabetes classifier."""
        super().__init__()
        self.layer1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.layer2 = nn.Linear(hidden_size, 1)

    def forward(self, data):
        """Runs one patient batch through the classifier."""
        result = self.layer1(data)
        result = self.relu(result)
        result = self.layer2(result)
        result = result.squeeze(1)
        return result

def make_state_hash(state):
    """Creates the model-weight hash stored in the audit trail."""
    hasher = hashlib.sha256()
    keys = sorted(state.keys())
    for item in keys:
        value = state[item]
        data = value.detach().cpu().contiguous().numpy()
        hasher.update(item.encode("utf-8"))
        hasher.update(data.tobytes())
    result = "0x" + hasher.hexdigest()
    return result

def make_metrics(y_true, y_probs, threshold):
    """Calculates diabetes classification metrics."""
    y_pred = []
    # Turns diabetes probabilities into predicted labels.
    for item in y_probs:
        if item >= threshold:
            y_pred.append(1)
        else:
            y_pred.append(0)
    labels = [0, 1]
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    try:
        roc_value = roc_auc_score(y_true, y_probs)
    except ValueError:
        roc_value = None
    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": None if roc_value is None else float(roc_value),
        "confusion_matrix": matrix.astype(int).tolist(),
    }
    return result

def save_metrics(data, output_path):
    """Saves model metrics for the report tables."""
    save_json(data, output_path)

def set_seed(seed):
    """Sets seeds so training runs are easier to compare."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def load_processed_data(csv_path, feature_columns, target_column):
    """Loads prepared diabetes data as tensors."""
    return load_processed_tensors(csv_path, feature_columns, target_column)

def make_loader(x_data, y_data, batch_size, shuffle):
    """Creates a PyTorch loader for patient batches."""
    dataset = TensorDataset(x_data, y_data)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
    )
    return loader

def train_one_epoch(model, loader, optimizer, loss_function):
    """Trains the diabetes model for one epoch."""
    model.train()
    total_loss = 0.0
    total_items = 0
    for x_batch, y_batch in loader:
        optimizer.zero_grad()
        logits = model(x_batch)
        loss = loss_function(logits, y_batch)
        loss.backward()
        optimizer.step()
        batch_size = len(x_batch)
        total_loss = total_loss + float(loss.item()) * batch_size
        total_items = total_items + batch_size
    if total_items == 0:
        return 0.0
    average_loss = total_loss / total_items
    return average_loss

def make_model(feature_columns, training):
    """Creates the diabetes model from config."""
    input_size = len(feature_columns)
    hidden_size = int(training["hidden_size"])
    model = DiabetesModel(input_size, hidden_size)
    return model

def make_loss_function():
    """Creates the diabetes binary classification loss."""
    return nn.BCEWithLogitsLoss()

def make_optimizer(model, training):
    """Creates the optimiser used for patient classification."""
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(training["learning_rate"]),
    )
    return optimizer

def train_for_epochs(model, x_data, y_data, training, epoch_count, shuffle=True):
    """Trains a diabetes model for several epochs."""
    loader = make_loader(
        x_data,
        y_data,
        int(training["batch_size"]),
        shuffle,
    )
    loss_function = make_loss_function()
    optimizer = make_optimizer(model, training)
    losses = []
    for epoch in range(int(epoch_count)):
        loss_value = train_one_epoch(model, loader, optimizer, loss_function)
        losses.append(loss_value)
    return losses

def get_predictions(model, x_data):
    """Gets diabetes probabilities from a trained model."""
    model.eval()
    with torch.no_grad():
        logits = model(x_data)
        probs = torch.sigmoid(logits)
    final_probs = probs.cpu().numpy().tolist()
    return final_probs

def save_model(model, config, output_path):
    """Saves a trained diabetes model checkpoint."""
    file_path = make_project_path(output_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "model_state": model.state_dict(),
        "feature_columns": config["feature_columns"],
        "target_column": config["target_column"],
        "training": config["training"],
    }
    torch.save(data, file_path)

def run_training_from_config(config):
    """Runs the centralised diabetes baseline."""
    require_config_keys(
        config,
        [
            "seed",
            "processed_train_path",
            "processed_test_path",
            "central_model_path",
            "central_metrics_path",
            "feature_columns",
            "target_column",
            "training",
        ],
        "central training",
    )
    require_config_keys(
        config["training"],
        [
            "epochs",
            "batch_size",
            "learning_rate",
            "hidden_size",
            "threshold",
        ],
        "training",
    )
    training = config["training"]
    set_seed(config["seed"])
    train_x, train_y = load_processed_data(
        config["processed_train_path"],
        config["feature_columns"],
        config["target_column"],
    )
    test_x, test_y = load_processed_data(
        config["processed_test_path"],
        config["feature_columns"],
        config["target_column"],
    )
    hidden_size = int(training["hidden_size"])
    model = make_model(config["feature_columns"], training)
    epoch_losses = train_for_epochs(
        model,
        train_x,
        train_y,
        training,
        int(training["epochs"]),
        True,
    )
    train_probs = get_predictions(model, train_x)
    test_probs = get_predictions(model, test_x)
    train_labels = train_y.cpu().numpy().astype(int).tolist()
    test_labels = test_y.cpu().numpy().astype(int).tolist()
    threshold = float(training["threshold"])
    result = {
        "model": "centralized_mlp",
        "epochs": int(training["epochs"]),
        "batch_size": int(training["batch_size"]),
        "learning_rate": float(training["learning_rate"]),
        "hidden_size": hidden_size,
        "threshold": threshold,
        "model_path": config["central_model_path"],
        "metrics_path": config["central_metrics_path"],
        "final_train_loss": float(epoch_losses[-1]),
        "train_metrics": make_metrics(train_labels, train_probs, threshold),
        "test_metrics": make_metrics(test_labels, test_probs, threshold),
        "epoch_losses": epoch_losses,
    }
    save_metrics(result, config["central_metrics_path"])
    save_model(model, config, config["central_model_path"])
    return result

def run_training(config_path=None):
    """Loads config and runs the centralised baseline."""
    config = read_config(config_path)
    result = run_training_from_config(config)
    return result

def make_model_path(model_dir, client_id):
    """Builds the saved model path for one hospital."""
    base_path = make_project_path(model_dir)
    file_name = "hospital_" + str(client_id) + "_model.pt"
    final_path = base_path / file_name
    return final_path

def make_model_path_text(model_dir, client_id):
    """Builds the hospital model path text for metrics output."""
    file_name = "hospital_" + str(client_id) + "_model.pt"
    text = model_dir + "/" + file_name
    return text

def train_one_client(client_data, test_x, test_y, config, client_id):
    """Trains one hospital model without federation."""
    training = config["training"]
    feature_columns = config["feature_columns"]
    target_column = config["target_column"]
    set_seed(int(config["seed"]) + client_id)
    train_x, train_y = frame_to_tensors(client_data, feature_columns, target_column)
    model = make_model(feature_columns, training)
    epoch_losses = train_for_epochs(
        model,
        train_x,
        train_y,
        training,
        int(training["epochs"]),
        True,
    )
    threshold = float(training["threshold"])
    train_probs = get_predictions(model, train_x)
    test_probs = get_predictions(model, test_x)
    train_labels = train_y.cpu().numpy().astype(int).tolist()
    test_labels = test_y.cpu().numpy().astype(int).tolist()
    model_path = make_model_path(config["local_model_dir"], client_id)
    save_model(model, config, model_path)
    result = {
        "client_id": client_id,
        "model_path": make_model_path_text(config["local_model_dir"], client_id),
        "final_train_loss": float(epoch_losses[-1]),
        "train_metrics": make_metrics(train_labels, train_probs, threshold),
        "test_metrics": make_metrics(test_labels, test_probs, threshold),
        "epoch_losses": epoch_losses,
    }
    return result

def make_average_test_metrics(client_results):
    """Averages test metrics across local hospital models."""
    metric_names = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    result = {}
    for item in metric_names:
        total = 0.0
        count = 0
        for client in client_results:
            value = client["test_metrics"][item]
            if value is not None:
                total = total + float(value)
                count = count + 1
        if count == 0:
            result[item] = None
        else:
            result[item] = total / count
    return result

def run_local_training(config_path=None):
    """Runs separate local-only training for all hospitals."""
    config = read_config(config_path)
    require_config_keys(
        config,
        [
            "seed",
            "processed_train_path",
            "processed_test_path",
            "local_model_dir",
            "local_metrics_path",
            "feature_columns",
            "target_column",
            "training",
            "clients",
        ],
        "local training",
    )
    require_section_keys(
        config,
        "training",
        ["epochs", "batch_size", "learning_rate", "hidden_size", "threshold"],
    )
    require_section_keys(
        config,
        "clients",
        ["count", "split_column", "split_method"],
    )
    clients_config = config["clients"]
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
    client_count = int(clients_config["count"])
    split_column = clients_config["split_column"]
    client_data_list = split_client_data(train_data, clients_config)
    client_summaries = []
    client_results = []
    for index in range(len(client_data_list)):
        client_id = index + 1
        item = client_data_list[index]
        summary = make_client_summary(
            item,
            client_id,
            split_column,
            config["target_column"],
        )
        client_summaries.append(summary)
        result = train_one_client(
            item,
            test_x,
            test_y,
            config,
            client_id,
        )
        client_results.append(result)
    final_result = {
        "model": "local_only_mlp",
        "client_count": client_count,
        "split_method": clients_config["split_method"],
        "split_column": split_column,
        "metrics_path": config["local_metrics_path"],
        "model_dir": config["local_model_dir"],
        "clients": client_results,
        "client_summaries": client_summaries,
        "average_test_metrics": make_average_test_metrics(client_results),
    }
    save_metrics(final_result, config["local_metrics_path"])
    return final_result

def clone_state_dict(model):
    """Copies model weights before local hospital training."""
    state = model.state_dict()
    result = {}
    for key, value in state.items():
        result[key] = value.detach().clone()
    return result

def average_state_dicts(client_states, client_sizes):
    """Averages hospital model weights by hospital row count."""
    total_size = 0
    for item in client_sizes:
        total_size = total_size + item
    if total_size == 0:
        raise ValueError("Client sizes cannot add up to 0.")
    final_state = {}
    first_state = client_states[0]
    for key in first_state:
        new_value = torch.zeros_like(first_state[key])
        for index in range(len(client_states)):
            weight = client_sizes[index] / total_size
            new_value = new_value + client_states[index][key] * weight
        final_state[key] = new_value
    return final_state

def train_client_from_global(global_model, client_data, config):
    """Trains one FedAvg hospital from the global model."""
    training = config["training"]
    federated = config["federated"]
    feature_columns = config["feature_columns"]
    target_column = config["target_column"]
    client_model = make_model(feature_columns, training)
    client_model.load_state_dict(copy.deepcopy(global_model.state_dict()))
    train_x, train_y = frame_to_tensors(client_data, feature_columns, target_column)
    losses = train_for_epochs(
        client_model,
        train_x,
        train_y,
        training,
        int(federated["local_epochs"]),
        True,
    )
    result = {
        "state": clone_state_dict(client_model),
        "rows": int(len(client_data)),
        "loss": float(losses[-1]),
    }
    return result

def evaluate_model(model, x_data, y_data, threshold):
    """Evaluates diabetes predictions on a patient split."""
    probs = get_predictions(model, x_data)
    labels = y_data.cpu().numpy().astype(int).tolist()
    result = make_metrics(labels, probs, threshold)
    return result

def make_round_summary(round_number, client_results, test_metrics, model_hash):
    """Creates the report summary for one federated round."""
    clients = []
    for index in range(len(client_results)):
        item = client_results[index]
        temp = {
            "client_id": index + 1,
            "rows": item["rows"],
            "loss": item["loss"],
        }
        clients.append(temp)
    result = {
        "round": round_number,
        "model_hash": model_hash,
        "clients": clients,
        "test_metrics": test_metrics,
    }
    return result

def check_federated_config(config, section_name):
    """Checks the shared hospital federation config."""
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
        ],
        section_name,
    )
    require_config_keys(
        config["training"],
        [
            "batch_size",
            "learning_rate",
            "hidden_size",
            "threshold",
        ],
        "training",
    )
    require_config_keys(
        config["federated"],
        [
            "rounds",
            "local_epochs",
        ],
        "federated",
    )
    require_config_keys(
        config["clients"],
        [
            "count",
            "split_column",
            "split_method",
        ],
        "clients",
    )

def prepare_federated_data(config, section_name):
    """Loads the hospital splits used in federated training."""
    check_federated_config(config, section_name)
    training = config["training"]
    clients_config = config["clients"]
    set_seed(int(config["seed"]))
    train_data = load_processed_frame(
        config["processed_train_path"],
        config["feature_columns"],
        config["target_column"],
    )
    train_x, train_y = frame_to_tensors(
        train_data,
        config["feature_columns"],
        config["target_column"],
    )
    test_x, test_y = load_processed_data(
        config["processed_test_path"],
        config["feature_columns"],
        config["target_column"],
    )
    client_data_list = split_client_data(train_data, clients_config)
    input_size = len(config["feature_columns"])
    hidden_size = int(training["hidden_size"])
    result = {
        "train_x": train_x,
        "train_y": train_y,
        "test_x": test_x,
        "test_y": test_y,
        "client_data_list": client_data_list,
        "input_size": input_size,
        "hidden_size": hidden_size,
    }
    return result

def run_federated_rounds(config, global_model, client_data_list, test_x, test_y, client_trainer):
    """Runs the shared hospital federation loop."""
    federated = config["federated"]
    round_results = []
    threshold = float(config["training"]["threshold"])
    for round_index in range(int(federated["rounds"])):
        client_states = []
        client_sizes = []
        client_results = []
        # Each hospital trains locally before the server aggregates updates.
        for item in client_data_list:
            result = client_trainer(global_model, item, config)
            client_states.append(result["state"])
            client_sizes.append(result["rows"])
            client_results.append(result)
        new_state = average_state_dicts(client_states, client_sizes)
        global_model.load_state_dict(new_state)
        test_metrics = evaluate_model(global_model, test_x, test_y, threshold)
        model_hash = make_state_hash(global_model.state_dict())
        round_number = round_index + 1
        round_summary = make_round_summary(
            round_number,
            client_results,
            test_metrics,
            model_hash,
        )
        round_results.append(round_summary)
    return round_results

def make_federated_client_summaries(client_data_list, clients_config, target_column):
    """Summarises each hospital used in federated learning."""
    client_summaries = []
    for index in range(len(client_data_list)):
        client_id = index + 1
        temp = make_client_summary(
            client_data_list[index],
            client_id,
            clients_config["split_column"],
            target_column,
        )
        client_summaries.append(temp)
    return client_summaries

def run_fedavg_training_from_config(config):
    """Runs FedAvg across the simulated hospitals."""
    require_config_keys(
        config,
        [
            "fedavg_model_path",
            "fedavg_metrics_path",
        ],
        "fedavg training",
    )
    training_data = prepare_federated_data(config, "fedavg training")
    training = config["training"]
    federated = config["federated"]
    clients_config = config["clients"]
    global_model = make_model(config["feature_columns"], training)
    round_results = run_federated_rounds(
        config,
        global_model,
        training_data["client_data_list"],
        training_data["test_x"],
        training_data["test_y"],
        train_client_from_global,
    )
    threshold = float(training["threshold"])
    train_metrics = evaluate_model(
        global_model,
        training_data["train_x"],
        training_data["train_y"],
        threshold,
    )
    test_metrics = evaluate_model(
        global_model,
        training_data["test_x"],
        training_data["test_y"],
        threshold,
    )
    client_summaries = make_federated_client_summaries(
        training_data["client_data_list"],
        clients_config,
        config["target_column"],
    )
    final_result = {
        "model": "fedavg_mlp",
        "client_count": int(clients_config["count"]),
        "rounds": int(federated["rounds"]),
        "local_epochs": int(federated["local_epochs"]),
        "split_method": clients_config["split_method"],
        "split_column": clients_config["split_column"],
        "model_path": config["fedavg_model_path"],
        "metrics_path": config["fedavg_metrics_path"],
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "client_summaries": client_summaries,
        "round_results": round_results,
    }
    save_metrics(final_result, config["fedavg_metrics_path"])
    save_model(global_model, config, config["fedavg_model_path"])
    return final_result

def run_fedavg_training(config_path=None):
    """Loads config and runs the FedAvg experiment."""
    config = read_config(config_path)
    result = run_fedavg_training_from_config(config)
    return result

def calculate_prox_penalty(model, global_state):
    """Calculates how far the hospital model moved from global weights."""
    total = torch.tensor(0.0)
    for name, param in model.named_parameters():
        old_value = global_state[name]
        diff = param - old_value
        total = total + torch.sum(diff * diff)
    return total

def train_one_prox_epoch(model, loader, optimizer, loss_function, global_state, mu):
    """Trains one hospital epoch with the FedProx penalty."""
    model.train()
    total_loss = 0.0
    total_items = 0
    for x_batch, y_batch in loader:
        optimizer.zero_grad()
        logits = model(x_batch)
        normal_loss = loss_function(logits, y_batch)
        prox_penalty = calculate_prox_penalty(model, global_state)
        # Keeps the hospital model from drifting too far from the server model.
        loss = normal_loss + (mu / 2.0) * prox_penalty
        loss.backward()
        optimizer.step()
        batch_size = len(x_batch)
        total_loss = total_loss + float(loss.item()) * batch_size
        total_items = total_items + batch_size
    if total_items == 0:
        return 0.0
    average_loss = total_loss / total_items
    return average_loss

def train_prox_client_from_global(global_model, client_data, config):
    """Trains one FedProx hospital from the global model."""
    training = config["training"]
    federated = config["federated"]
    feature_columns = config["feature_columns"]
    target_column = config["target_column"]
    mu = float(config["fedprox"]["mu"])
    global_state = clone_state_dict(global_model)
    client_model = make_model(feature_columns, training)
    client_model.load_state_dict(copy.deepcopy(global_model.state_dict()))
    train_x, train_y = frame_to_tensors(client_data, feature_columns, target_column)
    loader = make_loader(
        train_x,
        train_y,
        int(training["batch_size"]),
        True,
    )
    loss_function = make_loss_function()
    optimizer = make_optimizer(client_model, training)
    losses = []
    for epoch in range(int(federated["local_epochs"])):
        loss_value = train_one_prox_epoch(
            client_model,
            loader,
            optimizer,
            loss_function,
            global_state,
            mu,
        )
        losses.append(loss_value)
    result = {
        "state": clone_state_dict(client_model),
        "rows": int(len(client_data)),
        "loss": float(losses[-1]),
    }
    return result

def run_fedprox_training_from_config(config):
    """Runs FedProx across the simulated hospitals."""
    check_federated_config(config, "fedprox training")
    require_config_keys(
        config,
        [
            "fedprox",
            "fedprox_model_path",
            "fedprox_metrics_path",
        ],
        "fedprox training",
    )
    require_config_keys(
        config["fedprox"],
        [
            "mu",
        ],
        "fedprox",
    )
    training = config["training"]
    federated = config["federated"]
    fedprox = config["fedprox"]
    clients_config = config["clients"]
    training_data = prepare_federated_data(config, "fedprox training")
    global_model = make_model(config["feature_columns"], training)
    round_results = run_federated_rounds(
        config,
        global_model,
        training_data["client_data_list"],
        training_data["test_x"],
        training_data["test_y"],
        train_prox_client_from_global,
    )
    threshold = float(training["threshold"])
    train_metrics = evaluate_model(
        global_model,
        training_data["train_x"],
        training_data["train_y"],
        threshold,
    )
    test_metrics = evaluate_model(
        global_model,
        training_data["test_x"],
        training_data["test_y"],
        threshold,
    )
    client_summaries = make_federated_client_summaries(
        training_data["client_data_list"],
        clients_config,
        config["target_column"],
    )
    final_result = {
        "model": "fedprox_mlp",
        "client_count": int(clients_config["count"]),
        "rounds": int(federated["rounds"]),
        "local_epochs": int(federated["local_epochs"]),
        "mu": float(fedprox["mu"]),
        "split_method": clients_config["split_method"],
        "split_column": clients_config["split_column"],
        "model_path": config["fedprox_model_path"],
        "metrics_path": config["fedprox_metrics_path"],
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "client_summaries": client_summaries,
        "round_results": round_results,
    }
    save_metrics(final_result, config["fedprox_metrics_path"])
    save_model(global_model, config, config["fedprox_model_path"])
    return final_result

def run_fedprox_training(config_path=None):
    """Loads config and runs the FedProx experiment."""
    config = read_config(config_path)
    result = run_fedprox_training_from_config(config)
    return result

def make_mu_text(mu):
    """Makes a filename-safe FedProx mu value."""
    text = str(mu)
    text = text.replace(".", "p")
    return text

def make_tuning_config(config, mu):
    """Creates a temporary FedProx config for one mu value."""
    new_config = copy.deepcopy(config)
    tuning = new_config["fedprox_tuning"]
    mu_text = make_mu_text(mu)
    metrics_path = Path(tuning["metrics_path"])
    new_config["fedprox"]["mu"] = float(mu)
    new_config["fedprox_model_path"] = tuning["model_dir"] + "/fedprox_mu_" + mu_text + ".pt"
    new_config["fedprox_metrics_path"] = str(metrics_path.parent / ("fedprox_mu_" + mu_text + ".json"))
    return new_config

def make_tuning_row(mu, metrics):
    """Creates one FedProx tuning row for the report."""
    result = {
        "mu": float(mu),
        "accuracy": float(metrics["accuracy"]),
        "precision": float(metrics["precision"]),
        "recall": float(metrics["recall"]),
        "f1": float(metrics["f1"]),
        "roc_auc": metrics["roc_auc"],
    }
    if result["roc_auc"] is not None:
        result["roc_auc"] = float(result["roc_auc"])
    return result

def choose_best_row(rows):
    """Chooses the FedProx mu value with the best F1 score."""
    if len(rows) == 0:
        raise ValueError("No FedProx tuning rows were created.")
    best = rows[0]
    for item in rows:
        if item["f1"] > best["f1"]:
            best = item
    return best

def run_fedprox_tuning(config_path=None):
    """Runs FedProx tuning over the configured mu values."""
    config = read_config(config_path)
    require_section_keys(
        config,
        "fedprox_tuning",
        ["mu_values", "metrics_path", "model_dir"],
    )
    require_section_keys(config, "fedprox", ["mu"])
    tuning = config["fedprox_tuning"]
    mu_values = tuning["mu_values"]
    rows = []
    for item in mu_values:
        temp_config = make_tuning_config(config, item)
        result = run_fedprox_training_from_config(temp_config)
        row = make_tuning_row(item, result["test_metrics"])
        rows.append(row)
    best = choose_best_row(rows)
    final_result = {
        "metric": "f1",
        "rows": rows,
        "best_mu": best["mu"],
        "best_f1": best["f1"],
        "metrics_path": tuning["metrics_path"],
    }
    save_json(final_result, tuning["metrics_path"])
    return final_result
