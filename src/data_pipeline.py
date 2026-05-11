"""Dataset preparation for the simulated hospital diabetes study."""

import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from src.project_config import make_project_path, read_config, require_config_keys, save_json

RISK_PROFILE_NAMES = [
    "general_low_risk",
    "mixed_community",
    "older_high_risk_specialist",
]

RISK_PROFILE_CUTS = [0.45, 0.35, 0.20]

RISK_SCORE_COLUMNS = [
    "age",
    "bmi",
    "HbA1c_level",
    "blood_glucose_level",
    "hypertension",
    "heart_disease",
]

def encode_categorical_columns(patient_rows, categorical_columns):
    """Converts patient text fields, such as gender, into model columns."""
    encoded_patient_rows = patient_rows.copy()
    for column in categorical_columns:
        if column not in encoded_patient_rows.columns:
            message = "Categorical column was not found: " + column
            raise ValueError(message)
        encoded_columns = pd.get_dummies(encoded_patient_rows[column], prefix=column)
        for item in encoded_columns.columns:
            encoded_patient_rows[item] = encoded_columns[item].astype(int)
        encoded_patient_rows = encoded_patient_rows.drop(columns=[column])
    return encoded_patient_rows

def check_processed_columns(patient_rows, feature_columns, target_column):
    """Checks that the processed patient table matches the model setup."""
    missing_columns = []
    for item in feature_columns:
        if item not in patient_rows.columns:
            missing_columns.append(item)
    if target_column not in patient_rows.columns:
        missing_columns.append(target_column)
    if len(missing_columns) > 0:
        message = "Processed diabetes data is missing: " + ", ".join(missing_columns)
        raise ValueError(message)

def load_processed_frame(csv_path, feature_columns, target_column):
    """Loads the prepared train or test patient table."""
    file_path = make_project_path(csv_path)
    if not file_path.exists():
        message = "Prepared diabetes data was not found at " + str(file_path)
        raise FileNotFoundError(message)
    data = pd.read_csv(file_path)
    check_processed_columns(data, feature_columns, target_column)
    return data

def split_non_iid_by_column(patient_rows, split_column, client_count):
    """Splits patients into hospitals using one sorted risk feature."""
    if split_column not in patient_rows.columns:
        message = "Hospital split column was not found: " + split_column
        raise ValueError(message)
    if client_count < 2:
        raise ValueError("At least two simulated hospitals are needed.")
    sorted_data = patient_rows.sort_values(by=split_column).reset_index(drop=True)
    total_rows = len(sorted_data)
    base_size = total_rows // client_count
    extra_rows = total_rows % client_count
    start = 0
    client_frames = []
    # Splits the patients so each hospital sees a different distribution.
    for index in range(client_count):
        size = base_size
        if index < extra_rows:
            size = size + 1
        end = start + size
        temp = sorted_data.iloc[start:end].reset_index(drop=True)
        client_frames.append(temp)
        start = end
    return client_frames

def calculate_risk_score(data):
    """Calculates the diabetes risk score used for hospital splitting."""
    missing_columns = []
    for item in RISK_SCORE_COLUMNS:
        if item not in data.columns:
            missing_columns.append(item)
    if len(missing_columns) > 0:
        message = "Risk-profile hospital split is missing: " + ", ".join(missing_columns)
        raise ValueError(message)
    # Combines the main diabetes risk features into one hospital split score.
    score = (
        data["age"].rank(pct=True) * 0.20
        + data["bmi"].rank(pct=True) * 0.15
        + data["HbA1c_level"].rank(pct=True) * 0.25
        + data["blood_glucose_level"].rank(pct=True) * 0.25
        + data["hypertension"].rank(pct=True) * 0.075
        + data["heart_disease"].rank(pct=True) * 0.075
    )
    return score

def split_by_risk_profile(data, client_count):
    """Creates the low, mixed, and high-risk simulated hospitals."""
    if client_count != 3:
        raise ValueError("The risk-profile setup is written for exactly 3 hospitals.")
    temp_data = data.copy()
    temp_data["hospital_risk_score"] = calculate_risk_score(temp_data)
    sorted_data = temp_data.sort_values(by="hospital_risk_score").reset_index(drop=True)
    total_rows = len(sorted_data)
    start = 0
    client_frames = []
    for index in range(client_count):
        if index < client_count - 1:
            size = int(total_rows * RISK_PROFILE_CUTS[index])
            end = start + size
        else:
            end = total_rows
        temp = sorted_data.iloc[start:end].reset_index(drop=True)
        temp["hospital_profile"] = RISK_PROFILE_NAMES[index]
        client_frames.append(temp)
        start = end
    return client_frames

def split_client_data(data, clients_config):
    """Chooses how the simulated hospitals are created."""
    method = clients_config.get("split_method", "age_sorted")
    client_count = int(clients_config["count"])
    if method == "risk_profile":
        return split_by_risk_profile(data, client_count)
    return split_non_iid_by_column(
        data,
        clients_config["split_column"],
        client_count,
    )

def frame_to_tensors(data, feature_columns, target_column):
    """Converts patient rows into PyTorch feature and label tensors."""
    check_processed_columns(data, feature_columns, target_column)
    x_data = data[feature_columns].to_numpy(dtype="float32")
    y_data = data[target_column].to_numpy(dtype="float32")
    x_tensor = torch.tensor(x_data, dtype=torch.float32)
    y_tensor = torch.tensor(y_data, dtype=torch.float32)
    return x_tensor, y_tensor

def load_processed_tensors(csv_path, feature_columns, target_column):
    """Loads prepared patient data as tensors."""
    data = load_processed_frame(csv_path, feature_columns, target_column)
    x_tensor, y_tensor = frame_to_tensors(data, feature_columns, target_column)
    return x_tensor, y_tensor

def make_count_dict(data, target_column):
    """Counts diabetes and non-diabetes labels."""
    values = data[target_column].value_counts(dropna=False).sort_index()
    result = {}
    for key, value in values.items():
        result[str(key)] = int(value)
    return result

def make_client_summary(data, client_id, split_column, target_column):
    """Creates a short profile for one simulated hospital."""
    split_min = None
    split_max = None
    if split_column in data.columns:
        split_min = float(data[split_column].min())
        split_max = float(data[split_column].max())
    profile_name = None
    if "hospital_profile" in data.columns and len(data) > 0:
        profile_name = str(data["hospital_profile"].iloc[0])
    feature_means = {}
    for item in RISK_SCORE_COLUMNS:
        if item in data.columns:
            feature_means[item] = float(data[item].mean())
    result = {
        "client_id": client_id,
        "rows": int(len(data)),
        "split_column": split_column,
        "split_min": split_min,
        "split_max": split_max,
        "hospital_profile": profile_name,
        "feature_means": feature_means,
        "outcome_counts": make_count_dict(data, target_column),
    }
    return result

def load_raw_data(csv_path):
    """Loads the raw diabetes CSV."""
    file_path = make_project_path(csv_path)
    if not file_path.exists():
        message = "Could not find the raw diabetes dataset at " + str(file_path)
        raise FileNotFoundError(message)
    data = pd.read_csv(file_path)
    return data

def check_required_columns(data, required_columns):
    """Checks that the raw diabetes CSV has the expected columns."""
    missing_columns = []
    # Checks each diabetes column the pipeline expects.
    for item in required_columns:
        if item not in data.columns:
            missing_columns.append(item)
    if len(missing_columns) > 0:
        message = "Missing required columns: " + ", ".join(missing_columns)
        raise ValueError(message)

def check_target_values(data, target_column):
    """Checks that diabetes labels are only 0 or 1."""
    values = data[target_column].dropna().unique()
    allowed_values = [0, 1]
    bad_values = []
    for item in values:
        if item not in allowed_values:
            bad_values.append(item)
    if len(bad_values) > 0:
        message = "Target column must only contain 0 and 1 values."
        raise ValueError(message)

def prepare_model_columns(data, config):
    """Prepares the diabetes columns used by the model."""
    categorical_columns = config.get("categorical_columns", [])
    if len(categorical_columns) > 0:
        data = encode_categorical_columns(data, categorical_columns)
    required_columns = list(config["feature_columns"]) + [config["target_column"]]
    check_required_columns(data, required_columns)
    return data

def replace_zero_values(data, zero_missing_columns):
    """Treats configured medical zero values as missing values."""
    new_data = data.copy()
    zero_counts = {}
    for item in zero_missing_columns:
        if item in new_data.columns:
            new_data[item] = pd.to_numeric(new_data[item], errors="coerce")
            zero_mask = new_data[item] == 0
            zero_count = int(zero_mask.sum())
            zero_counts[item] = zero_count
            new_data.loc[zero_mask, item] = float("nan")
    return new_data, zero_counts

def split_train_test(data, target_column, test_size, seed):
    """Creates a stratified train and test split."""
    y = data[target_column]
    train_data, test_data = train_test_split(
        data,
        test_size=test_size,
        random_state=seed,
        stratify=y,
    )
    train_data = train_data.reset_index(drop=True)
    test_data = test_data.reset_index(drop=True)
    return train_data, test_data

def make_feature_stats(train_data, feature_columns):
    """Calculates training-set means and standard deviations."""
    stats = {
        "means": {},
        "stds": {},
    }
    for item in feature_columns:
        mean_value = train_data[item].mean()
        std_value = train_data[item].std()
        if pd.isna(mean_value):
            mean_value = 0.0
        if pd.isna(std_value) or std_value == 0:
            std_value = 1.0
        stats["means"][item] = float(mean_value)
        stats["stds"][item] = float(std_value)
    return stats

def apply_preprocessing(data, feature_columns, target_column, stats):
    """Fills missing medical values and standardises features."""
    final_data = data.copy()
    for item in feature_columns:
        mean_value = stats["means"][item]
        std_value = stats["stds"][item]
        # Fills and scales the feature in small steps.
        final_data[item] = final_data[item].fillna(mean_value)
        final_data[item] = final_data[item] - mean_value
        final_data[item] = final_data[item] / std_value
    final_columns = []
    for item in feature_columns:
        final_columns.append(item)
    final_columns.append(target_column)
    final_data = final_data[final_columns]
    return final_data

def save_csv(data, output_path):
    """Saves a prepared patient table as CSV."""
    file_path = make_project_path(output_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(file_path, index=False)

def make_outcome_counts(data, target_column):
    """Counts diabetes outcome labels."""
    counts = data[target_column].value_counts(dropna=False).sort_index()
    result = {}
    for key, value in counts.items():
        result[str(key)] = int(value)
    return result

def make_missing_counts(data, columns):
    """Counts missing medical values for selected columns."""
    result = {}
    for item in columns:
        count = int(data[item].isna().sum())
        result[item] = count
    return result

def make_summary(raw_data, cleaned_data, train_data, test_data, config, zero_counts, stats):
    """Creates the dataset preparation summary for the report."""
    target_column = config["target_column"]
    feature_columns = config["feature_columns"]
    summary = {
        "raw_rows": int(len(raw_data)),
        "raw_columns": int(len(raw_data.columns)),
        "train_rows": int(len(train_data)),
        "test_rows": int(len(test_data)),
        "target_column": target_column,
        "feature_columns": feature_columns,
        "categorical_columns": config.get("categorical_columns", []),
        "outcome_counts": make_outcome_counts(raw_data, target_column),
        "zero_values_changed_to_missing": zero_counts,
        "missing_after_zero_fix": make_missing_counts(cleaned_data, feature_columns),
        "feature_means_from_train": stats["means"],
        "feature_stds_from_train": stats["stds"],
    }
    return summary

def run_pipeline_from_config(config):
    """Runs the diabetes dataset preparation pipeline."""
    require_config_keys(
        config,
        [
            "raw_data_path",
            "processed_train_path",
            "processed_test_path",
            "summary_path",
            "test_size",
            "target_column",
            "feature_columns",
            "required_columns",
            "zero_missing_columns",
            "seed",
        ],
        "data pipeline",
    )
    raw_data = load_raw_data(config["raw_data_path"])
    required_columns = config["required_columns"]
    check_required_columns(raw_data, required_columns)
    check_target_values(raw_data, config["target_column"])
    model_data = prepare_model_columns(raw_data, config)
    cleaned_data, zero_counts = replace_zero_values(
        model_data,
        config["zero_missing_columns"],
    )
    train_data, test_data = split_train_test(
        cleaned_data,
        config["target_column"],
        config["test_size"],
        config["seed"],
    )
    stats = make_feature_stats(train_data, config["feature_columns"])
    train_final = apply_preprocessing(
        train_data,
        config["feature_columns"],
        config["target_column"],
        stats,
    )
    test_final = apply_preprocessing(
        test_data,
        config["feature_columns"],
        config["target_column"],
        stats,
    )
    save_csv(train_final, config["processed_train_path"])
    save_csv(test_final, config["processed_test_path"])
    summary = make_summary(
        raw_data,
        cleaned_data,
        train_final,
        test_final,
        config,
        zero_counts,
        stats,
    )
    save_json(summary, config["summary_path"])
    return summary

def run_pipeline(config_path=None):
    """Loads config and prepares the diabetes dataset."""
    config = read_config(config_path)
    result = run_pipeline_from_config(config)
    return result
