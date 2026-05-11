"""One command-line entry point for the diabetes BCFL project."""

import argparse

from src.blockchain_audit import run_anomaly_audit, run_blockchain_audit, run_tamper_demo
from src.data_pipeline import run_pipeline
from src.multi_seed import run_multi_seed_experiment
from src.poisoning_example import run_poisoning_example
from src.reporting import run_explainability, run_figures, run_results_summary
from src.training import (
    run_fedavg_training,
    run_fedprox_training,
    run_fedprox_tuning,
    run_local_training,
    run_training,
)

def get_pipeline_steps(skip_shap=False, skip_tuning=False):
    """Builds the full diabetes project pipeline."""
    steps = []
    steps.append(("data check", run_pipeline))
    steps.append(("central training", run_training))
    steps.append(("local training", run_local_training))
    steps.append(("fedavg training", run_fedavg_training))
    steps.append(("fedprox training", run_fedprox_training))
    if not skip_tuning:
        steps.append(("fedprox tuning", run_fedprox_tuning))
    steps.append(("poisoning example", run_poisoning_example))
    steps.append(("results summary", run_results_summary))
    steps.append(("figures", run_figures))
    if not skip_shap:
        steps.append(("shap explanations", run_explainability))
    return steps

def run_pipeline_all(config_path=None, skip_shap=False, skip_tuning=False):
    """Runs every local diabetes BCFL step in order."""
    steps = get_pipeline_steps(skip_shap, skip_tuning)
    finished = []
    for name, runner in steps:
        print("Starting " + name + " for the diabetes BCFL pipeline...")
        runner(config_path)
        finished.append(name)
    return {
        "finished": finished,
    }

def add_config_argument(parser):
    """Adds the shared config argument."""
    parser.add_argument(
        "--config",
        default=None,
        help="Path to the config JSON file. Uses src/default_config.json if omitted.",
    )

def print_metrics(metrics):
    """Prints diabetes model metrics."""
    print("Accuracy:", round(metrics["accuracy"], 4))
    print("Precision:", round(metrics["precision"], 4))
    print("Recall:", round(metrics["recall"], 4))
    print("F1:", round(metrics["f1"], 4))
    if metrics["roc_auc"] is None:
        print("ROC-AUC: not available")
    else:
        print("ROC-AUC:", round(metrics["roc_auc"], 4))

def command_check_data(args):
    """Prepares the diabetes dataset."""
    summary = run_pipeline(args.config)
    print("Diabetes data preparation complete.")
    print("Raw patient rows:", summary["raw_rows"])
    print("Training patients:", summary["train_rows"])
    print("Test patients:", summary["test_rows"])
    print("Dataset summary written to outputs/summaries/data_summary.json")

def command_train_central(args):
    """Runs the central diabetes baseline."""
    result = run_training(args.config)
    print("Centralised diabetes baseline complete.")
    print_metrics(result["test_metrics"])
    print("Central baseline metrics:", result["metrics_path"])
    print("Central baseline model:", result["model_path"])

def command_train_local(args):
    """Runs local-only hospital baselines."""
    result = run_local_training(args.config)
    print("Local hospital baselines complete.")
    for client in result["clients"]:
        metrics = client["test_metrics"]
        text = "Hospital " + str(client["client_id"])
        text = text + " | accuracy " + str(round(metrics["accuracy"], 4))
        text = text + " | f1 " + str(round(metrics["f1"], 4))
        if metrics["roc_auc"] is None:
            text = text + " | roc-auc n/a"
        else:
            text = text + " | roc-auc " + str(round(metrics["roc_auc"], 4))
        print(text)
    average = result["average_test_metrics"]
    print("Average hospital accuracy:", round(average["accuracy"], 4))
    print("Average hospital F1:", round(average["f1"], 4))
    print("Local metrics:", result["metrics_path"])
    print("Local model folder:", result["model_dir"])

def command_train_fedavg(args):
    """Runs the FedAvg hospital experiment."""
    result = run_fedavg_training(args.config)
    print("FedAvg hospital federation complete.")
    print("Rounds:", result["rounds"])
    print("Local epochs:", result["local_epochs"])
    print_metrics(result["test_metrics"])
    print("FedAvg metrics:", result["metrics_path"])
    print("FedAvg global model:", result["model_path"])

def command_train_fedprox(args):
    """Runs the FedProx hospital experiment."""
    result = run_fedprox_training(args.config)
    print("FedProx hospital federation complete.")
    print("Rounds:", result["rounds"])
    print("Local epochs:", result["local_epochs"])
    print("Mu:", result["mu"])
    print_metrics(result["test_metrics"])
    print("FedProx metrics:", result["metrics_path"])
    print("FedProx global model:", result["model_path"])

def command_tune_fedprox(args):
    """Runs the FedProx mu check."""
    result = run_fedprox_tuning(args.config)
    print("FedProx mu check complete.")
    print("Best mu for this hospital split:", result["best_mu"])
    print("Best FedProx F1:", round(result["best_f1"], 4))
    print("Tuning record:", result["metrics_path"])

def command_poisoning(args):
    """Runs the hospital poisoning experiment."""
    def show_progress(message):
        print(message, flush=True)
    result = run_poisoning_example(args.config, show_progress)
    print("Hospital poisoning experiment complete.")
    print("Poisoned hospital:", result["poisoned_client_id"])
    print("Scaled-update factor:", result["update_scale"])
    print("Anomaly threshold multiplier:", result["anomaly_multiplier"])
    print("Rounds where poisoned hospital was flagged:", result["attack_summary"]["poisoned_client_detected_rounds"])
    scenarios = [
        ("Clean FedAvg", result["clean_fedavg"]["test_metrics"]),
        ("Label flip only", result["label_flip_only"]["test_metrics"]),
        ("Scaled attack", result["poisoned_fedavg"]["test_metrics"]),
        ("Anomaly defended", result["anomaly_defended"]["test_metrics"]),
        ("Median defended", result["median_defended"]["test_metrics"]),
    ]
    for name, metrics in scenarios:
        print(name)
        print_metrics(metrics)
    print("Poisoning metrics: outputs/results/poisoning_anomaly_metrics.json")

def command_summarize(args):
    """Creates the report comparison files."""
    result = run_results_summary(args.config)
    print("Diabetes model comparison complete.")
    for row in result["rows"]:
        text = row["model"]
        text = text + " | accuracy " + str(round(row["accuracy"], 4))
        text = text + " | f1 " + str(round(row["f1"], 4))
        if row["roc_auc"] is None:
            text = text + " | roc-auc n/a"
        else:
            text = text + " | roc-auc " + str(round(row["roc_auc"], 4))
        print(text)
    print("Comparison CSV:", result["csv_path"])
    print("Comparison JSON:", result["json_path"])

def command_figures(args):
    """Creates diabetes report figures."""
    result = run_figures(args.config)
    print("Diabetes report figures created.")
    for path in result["figure_paths"]:
        print(path)

def command_explain(args):
    """Creates SHAP diabetes explanations."""
    result = run_explainability(args.config)
    print("SHAP diabetes explanation complete.")
    print("Background patients:", result["background_rows"])
    print("Explained test patients:", result["sample_rows"])
    print("Top diabetes features:")
    for item in result["feature_importance"][:5]:
        text = item["feature"] + ": " + str(round(item["mean_abs_shap"], 4))
        print(text)
    print("Global SHAP plot:", result["global_plot_path"])
    print("Patient SHAP plot:", result["local_plot_path"])

def command_blockchain_log(args):
    """Writes federated training logs to the local chain."""
    result = run_blockchain_audit(args.config, args.method, args.deploy, args.address)
    print("Federated audit log written to the local chain.")
    print("Audited method:", result["method"])
    print("TrainingAuditLog contract:", result["contract_address"])
    print("Round logs submitted:", result["submitted_count"])
    print("Round logs read back:", result["chain_log_count"])
    print("Audit JSON: outputs/blockchain/audit_log.json")

def command_anomaly_log(args):
    """Writes anomaly decisions to the local chain."""
    result = run_anomaly_audit(args.config, args.deploy, args.address)
    print("Hospital anomaly audit log written to the local chain.")
    print("TrainingAuditLog contract:", result["contract_address"])
    print("Anomaly logs submitted:", result["submitted_count"])
    print("Anomaly logs read back:", result["chain_log_count"])
    print("Anomaly audit JSON: outputs/blockchain/anomaly_audit_log.json")

def command_tamper(args):
    """Runs the blockchain tamper check."""
    result = run_tamper_demo(args.config, args.method)
    original = result["original_check"]
    tampered = result["tampered_check"]
    print("Audit tamper check complete.")
    print("Checked federated method:", result["method"])
    print("Original record mismatches:", original["mismatch_count"])
    print("Changed record mismatches:", tampered["mismatch_count"])
    print("Audit conclusion:", result["conclusion"])
    print("Tamper report: outputs/blockchain/tamper_report.json")

def command_multi_seed(args):
    """Runs the multi-seed diabetes experiment."""
    result = run_multi_seed_experiment(args.config)
    print("Multi-seed diabetes experiment complete.")
    print("Seeds tested:", result["seeds"])
    print("Model stability summary:")
    for item in result["summary"]:
        f1_text = str(round(item["f1_mean"], 4)) + " +/- " + str(round(item["f1_std"], 4))
        auc_text = "not available"
        if item["roc_auc_mean"] is not None:
            auc_text = str(round(item["roc_auc_mean"], 4))
        print(item["name"] + " F1: " + f1_text + " ROC-AUC: " + auc_text)
    print("Multi-seed JSON:", result["metrics_path"])
    print("Multi-seed CSV:", result["csv_path"])

def command_run_all(args):
    """Runs the full diabetes BCFL pipeline."""
    result = run_pipeline_all(args.config, args.skip_shap, args.skip_tuning)
    print("Diabetes BCFL pipeline complete.")
    print("Pipeline steps completed:", len(result["finished"]))

def build_parser():
    """Builds the project command parser."""
    parser = argparse.ArgumentParser(description="Run diabetes BCFL project commands.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    command_map = [
        ("check-data", "Prepare the diabetes dataset.", command_check_data),
        ("train-central", "Train the centralised baseline.", command_train_central),
        ("train-local", "Train local hospital baselines.", command_train_local),
        ("train-fedavg", "Train FedAvg.", command_train_fedavg),
        ("train-fedprox", "Train FedProx.", command_train_fedprox),
        ("tune-fedprox", "Try FedProx mu values.", command_tune_fedprox),
        ("poisoning-example", "Run the poisoning example.", command_poisoning),
        ("summarize-results", "Create result comparison files.", command_summarize),
        ("make-figures", "Create report figures.", command_figures),
        ("explain-model", "Create SHAP explanations.", command_explain),
        ("multi-seed", "Run multi-seed experiments.", command_multi_seed),
    ]
    for name, help_text, function in command_map:
        command_parser = subparsers.add_parser(name, help=help_text)
        add_config_argument(command_parser)
        command_parser.set_defaults(function=function)
    blockchain_parser = subparsers.add_parser("blockchain-log", help="Log federated rounds on-chain.")
    add_config_argument(blockchain_parser)
    blockchain_parser.add_argument("--method", default="fedprox", choices=["fedavg", "fedprox"])
    blockchain_parser.add_argument("--deploy", action="store_true")
    blockchain_parser.add_argument("--address", default=None)
    blockchain_parser.set_defaults(function=command_blockchain_log)
    anomaly_parser = subparsers.add_parser("anomaly-log", help="Log anomaly decisions on-chain.")
    add_config_argument(anomaly_parser)
    anomaly_parser.add_argument("--deploy", action="store_true")
    anomaly_parser.add_argument("--address", default=None)
    anomaly_parser.set_defaults(function=command_anomaly_log)
    tamper_parser = subparsers.add_parser("tamper-demo", help="Run the tamper-evidence check.")
    add_config_argument(tamper_parser)
    tamper_parser.add_argument("--method", default="fedprox", choices=["fedavg", "fedprox"])
    tamper_parser.set_defaults(function=command_tamper)
    all_parser = subparsers.add_parser("run-all", help="Run the full local pipeline.")
    add_config_argument(all_parser)
    all_parser.add_argument("--skip-shap", action="store_true")
    all_parser.add_argument("--skip-tuning", action="store_true")
    all_parser.set_defaults(function=command_run_all)
    return parser

def main():
    """Runs the selected project command."""
    parser = build_parser()
    args = parser.parse_args()
    try:
        args.function(args)
    except FileNotFoundError as error:
        print(str(error))
        return 1
    except ConnectionError as error:
        print(str(error))
        print("Start the local Hardhat node before writing blockchain audit logs.")
        return 1
    except ValueError as error:
        print(str(error))
        return 1
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
