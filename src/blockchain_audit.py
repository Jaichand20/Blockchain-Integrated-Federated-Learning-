"""Blockchain audit helpers for federated diabetes training logs."""

import copy
import hashlib
import json

from src.project_config import (
    load_json,
    read_config,
    require_config_keys,
    require_section_keys,
    save_json,
)

def load_contract_artifact(artifact_path):
    """Loads the audit contract ABI and bytecode."""
    contract_artifact = load_json(artifact_path)
    if "abi" not in contract_artifact:
        raise ValueError("TrainingAuditLog artifact is missing the ABI.")
    if "bytecode" not in contract_artifact:
        raise ValueError("TrainingAuditLog artifact is missing bytecode.")
    return contract_artifact["abi"], contract_artifact["bytecode"]

def make_web3(rpc_url):
    """Connects to the local Hardhat blockchain."""
    from web3 import Web3
    web3 = Web3(Web3.HTTPProvider(rpc_url))
    if not web3.is_connected():
        raise ConnectionError("Could not reach the Hardhat RPC at " + rpc_url)
    return web3

def get_account(web3, account_index):
    """Gets the local account that submits audit logs."""
    accounts = web3.eth.accounts
    if len(accounts) == 0:
        raise ValueError("Hardhat has no unlocked account for audit logging.")
    if account_index >= len(accounts):
        raise ValueError("Configured audit account index is outside the Hardhat account list.")
    return accounts[account_index]

def deploy_contract(web3, artifact_path, account):
    """Deploys the training audit smart contract."""
    abi, bytecode = load_contract_artifact(artifact_path)
    contract = web3.eth.contract(abi=abi, bytecode=bytecode)
    tx_hash = contract.constructor().transact({"from": account})
    receipt = web3.eth.wait_for_transaction_receipt(tx_hash)
    return receipt.contractAddress

def get_contract(web3, artifact_path, contract_address):
    """Loads the deployed training audit contract."""
    abi, _bytecode = load_contract_artifact(artifact_path)
    contract = web3.eth.contract(address=contract_address, abi=abi)
    return contract

def save_contract_address(contract_address, output_path):
    """Saves the deployed audit contract address."""
    data = {
        "contract_address": contract_address,
    }
    save_json(data, output_path)

def load_contract_address(path_value):
    """Loads the saved audit contract address."""
    address_data = load_json(path_value)
    if "contract_address" not in address_data:
        raise ValueError("Saved audit address file is missing contract_address.")
    return address_data["contract_address"]

def submit_round_log(web3, contract, account, entry):
    """Writes one federated training round to the audit contract."""
    tx_hash = contract.functions.addLog(
        entry["round"],
        entry["client_id"],
        entry["model_hash"],
        entry["validation_metric"],
    ).transact({"from": account})
    receipt = web3.eth.wait_for_transaction_receipt(tx_hash)
    result = {
        "round": entry["round"],
        "client_id": entry["client_id"],
        "model_hash": entry["model_hash"],
        "validation_metric": entry["validation_metric"],
        "tx_hash": tx_hash.hex(),
        "block_number": int(receipt.blockNumber),
    }
    return result

def submit_anomaly_log(web3, contract, account, entry):
    """Writes one hospital anomaly decision to the audit contract."""
    tx_hash = contract.functions.addAnomalyLog(
        entry["round"],
        entry["client_id"],
        entry["update_distance_scaled"],
        entry["threshold_scaled"],
        entry["accepted"],
    ).transact({"from": account})
    receipt = web3.eth.wait_for_transaction_receipt(tx_hash)
    result = {
        "round": entry["round"],
        "client_id": entry["client_id"],
        "update_distance": entry["update_distance"],
        "threshold": entry["threshold"],
        "accepted": entry["accepted"],
        "tx_hash": tx_hash.hex(),
        "block_number": int(receipt.blockNumber),
    }
    return result

def read_chain_logs(contract):
    """Reads federated training logs from the audit contract."""
    count = contract.functions.getLogCount().call()
    result = []
    for index in range(count):
        item = contract.functions.getLog(index).call()
        hash_text = item[2].hex()
        if not hash_text.startswith("0x"):
            hash_text = "0x" + hash_text
        temp = {
            "round": int(item[0]),
            "client_id": item[1],
            "model_hash": hash_text,
            "timestamp": int(item[3]),
            "validation_metric": int(item[4]),
            "sender": item[5],
        }
        result.append(temp)
    return result

def read_chain_anomaly_logs(contract):
    """Reads hospital anomaly logs from the audit contract."""
    count = contract.functions.getAnomalyLogCount().call()
    result = []
    for index in range(count):
        item = contract.functions.getAnomalyLog(index).call()
        temp = {
            "round": int(item[0]),
            "client_id": item[1],
            "update_distance_scaled": int(item[2]),
            "threshold_scaled": int(item[3]),
            "accepted": bool(item[4]),
            "timestamp": int(item[5]),
            "sender": item[6],
        }
        result.append(temp)
    return result

def scale_metric(value):
    """Scales F1 or another metric for Solidity storage."""
    if value is None:
        return 0
    new_value = float(value) * 10000
    result = int(round(new_value))
    return result

def scale_distance(value):
    """Scales hospital update distance for Solidity storage."""
    if value is None:
        return 0
    new_value = float(value) * 1000000
    result = int(round(new_value))
    return result

def make_fallback_hash(data):
    """Creates a fallback audit hash when a round has no model hash."""
    text = json.dumps(data, sort_keys=True)
    value = hashlib.sha256(text.encode("utf-8")).hexdigest()
    result = "0x" + value
    return result

def clean_hash(value):
    """Normalises a model hash into 0x-prefixed form."""
    if value is None:
        raise ValueError("Model hash cannot be empty.")
    text = str(value)
    if text.startswith("0x"):
        text = text[2:]
    if len(text) != 64:
        raise ValueError("Model hash must be a 32-byte hex string.")
    return "0x" + text

def get_metrics_path(config, method_name):
    """Chooses the federated metrics file to audit."""
    if method_name == "fedavg":
        return config["fedavg_metrics_path"]
    if method_name == "fedprox":
        return config["fedprox_metrics_path"]
    raise ValueError("Blockchain audit only supports fedavg or fedprox metrics.")

def load_round_entries(metrics_path, method_name, metric_name):
    """Turns saved federated rounds into audit log entries."""
    metrics_data = load_json(metrics_path)
    if "round_results" not in metrics_data:
        raise ValueError("Federated metrics file has no round_results section.")
    entries = []
    for item in metrics_data["round_results"]:
        test_metrics = item["test_metrics"]
        metric_value = test_metrics.get(metric_name)
        model_hash = item.get("model_hash")
        if model_hash is None:
            model_hash = make_fallback_hash(item)
        entry = {
            "round": int(item["round"]),
            "client_id": method_name + "_global",
            "model_hash": clean_hash(model_hash),
            "metric_name": metric_name,
            "metric_value": metric_value,
            "validation_metric": scale_metric(metric_value),
        }
        entries.append(entry)
    return entries

def load_anomaly_entries(metrics_path):
    """Turns poisoning-defence results into audit log entries."""
    poisoning_data = load_json(metrics_path)
    if "anomaly_defended" not in poisoning_data:
        raise ValueError("Poisoning metrics have no anomaly_defended section.")
    round_results = poisoning_data["anomaly_defended"]["round_results"]
    entries = []
    for round_item in round_results:
        detection = round_item["detection"]
        threshold = float(detection["threshold"])
        clients = round_item["clients"]
        for item in clients:
            client_text = "client_" + str(item["client_id"])
            update_distance = float(item["update_distance"])
            temp = {
                "round": int(round_item["round"]),
                "client_id": client_text,
                "update_distance": update_distance,
                "threshold": threshold,
                "accepted": bool(item["used_in_aggregation"]),
                "update_distance_scaled": scale_distance(update_distance),
                "threshold_scaled": scale_distance(threshold),
            }
            entries.append(temp)
    return entries

def check_blockchain_config(config):
    """Checks the blockchain audit config."""
    require_section_keys(
        config,
        "blockchain",
        [
            "rpc_url",
            "contract_artifact_path",
            "contract_address_path",
            "audit_log_path",
            "anomaly_audit_log_path",
            "default_account_index",
            "metric_name",
        ],
    )

def resolve_contract_address(blockchain, web3, account, deploy, address):
    """Finds or deploys the audit contract address."""
    artifact_path = blockchain["contract_artifact_path"]
    if deploy:
        contract_address = deploy_contract(web3, artifact_path, account)
        save_contract_address(contract_address, blockchain["contract_address_path"])
    elif address is not None:
        contract_address = address
    else:
        contract_address = load_contract_address(blockchain["contract_address_path"])
    return contract_address

def make_contract_context(blockchain, deploy, address):
    """Builds the local audit-chain context."""
    web3 = make_web3(blockchain["rpc_url"])
    account = get_account(web3, int(blockchain["default_account_index"]))
    contract_address = resolve_contract_address(
        blockchain,
        web3,
        account,
        deploy,
        address,
    )
    contract = get_contract(
        web3,
        blockchain["contract_artifact_path"],
        contract_address,
    )
    result = {
        "web3": web3,
        "account": account,
        "contract_address": contract_address,
        "contract": contract,
    }
    return result

def run_blockchain_audit(config_path=None, method_name="fedprox", deploy=False, address=None):
    """Logs federated training evidence on the local blockchain."""
    config = read_config(config_path)
    check_blockchain_config(config)
    if method_name == "fedavg":
        require_config_keys(config, ["fedavg_metrics_path"], "blockchain audit")
    elif method_name == "fedprox":
        require_config_keys(config, ["fedprox_metrics_path"], "blockchain audit")
    else:
        raise ValueError("Blockchain audit only supports fedavg or fedprox metrics.")
    blockchain = config["blockchain"]
    context = make_contract_context(blockchain, deploy, address)
    metrics_path = get_metrics_path(config, method_name)
    entries = load_round_entries(metrics_path, method_name, blockchain["metric_name"])
    submitted = []
    # Writes each federated round to the audit contract.
    for item in entries:
        result = submit_round_log(
            context["web3"],
            context["contract"],
            context["account"],
            item,
        )
        submitted.append(result)
    chain_logs = read_chain_logs(context["contract"])
    final_result = {
        "method": method_name,
        "contract_address": context["contract_address"],
        "account": context["account"],
        "submitted_count": len(submitted),
        "chain_log_count": len(chain_logs),
        "submitted": submitted,
        "chain_logs": chain_logs,
    }
    save_json(final_result, blockchain["audit_log_path"])
    return final_result

def run_anomaly_audit(config_path=None, deploy=False, address=None):
    """Logs poisoning-defence decisions on the local blockchain."""
    config = read_config(config_path)
    check_blockchain_config(config)
    require_section_keys(config, "poisoning", ["metrics_path"])
    blockchain = config["blockchain"]
    context = make_contract_context(blockchain, deploy, address)
    metrics_path = config["poisoning"]["metrics_path"]
    entries = load_anomaly_entries(metrics_path)
    submitted = []
    # Writes each hospital anomaly decision to the audit contract.
    for item in entries:
        result = submit_anomaly_log(
            context["web3"],
            context["contract"],
            context["account"],
            item,
        )
        submitted.append(result)
    chain_logs = read_chain_anomaly_logs(context["contract"])
    final_result = {
        "contract_address": context["contract_address"],
        "account": context["account"],
        "submitted_count": len(submitted),
        "chain_log_count": len(chain_logs),
        "submitted": submitted,
        "chain_logs": chain_logs,
    }
    output_path = blockchain["anomaly_audit_log_path"]
    save_json(final_result, output_path)
    return final_result

def make_log_key(item):
    """Creates a lookup key for one audit record."""
    result = str(item["round"]) + ":" + str(item["client_id"])
    return result

def make_chain_lookup(chain_logs):
    """Groups blockchain audit logs by round and client."""
    result = {}
    for item in chain_logs:
        key = make_log_key(item)
        if key not in result:
            result[key] = []
        result[key].append(item)
    return result

def hashes_match(left_value, right_value):
    """Compares a local model hash with the on-chain hash."""
    left_text = str(left_value).lower()
    right_text = str(right_value).lower()
    return left_text == right_text

def compare_entries_to_chain(entries, chain_logs):
    """Compares local training records with blockchain audit records."""
    chain_lookup = make_chain_lookup(chain_logs)
    matches = []
    mismatches = []
    for item in entries:
        key = make_log_key(item)
        chain_items = chain_lookup.get(key)
        if chain_items is None:
            temp = {
                "round": item["round"],
                "client_id": item["client_id"],
                "problem": "missing_on_chain",
            }
            mismatches.append(temp)
            continue
        if len(chain_items) > 1:
            temp = {
                "round": item["round"],
                "client_id": item["client_id"],
                "problem": "duplicate_on_chain",
                "chain_record_count": len(chain_items),
            }
            mismatches.append(temp)
            continue
        chain_item = chain_items[0]
        # Both the model hash and F1 metric must match the audit contract.
        hash_ok = hashes_match(item["model_hash"], chain_item["model_hash"])
        metric_ok = int(item["validation_metric"]) == int(chain_item["validation_metric"])
        if hash_ok and metric_ok:
            matches.append(
                {
                    "round": item["round"],
                    "client_id": item["client_id"],
                }
            )
        else:
            temp = {
                "round": item["round"],
                "client_id": item["client_id"],
                "problem": "local_record_changed",
                "local_model_hash": item["model_hash"],
                "chain_model_hash": chain_item["model_hash"],
                "local_validation_metric": int(item["validation_metric"]),
                "chain_validation_metric": int(chain_item["validation_metric"]),
            }
            mismatches.append(temp)
    result = {
        "checked_count": len(entries),
        "match_count": len(matches),
        "mismatch_count": len(mismatches),
        "matches": matches,
        "mismatches": mismatches,
    }
    return result

def choose_fake_metric(old_value):
    """Chooses a fake F1 value for the tamper demo."""
    if old_value is None:
        return 1.0
    old_float = float(old_value)
    if old_float < 0.99:
        result = 1.0
    else:
        result = 0.0
    return result

def make_tampered_metrics_copy(metrics_path, output_path, metric_name):
    """Creates a changed FedProx metrics file for the audit demo."""
    data = load_json(metrics_path)
    new_data = copy.deepcopy(data)
    if "round_results" not in new_data:
        raise ValueError("Federated metrics file has no round_results section.")
    if len(new_data["round_results"]) == 0:
        raise ValueError("Federated metrics file has no rounds to audit.")
    round_item = new_data["round_results"][-1]
    test_metrics = round_item["test_metrics"]
    old_metric = test_metrics.get(metric_name)
    new_metric = choose_fake_metric(old_metric)
    # Change the metric and hash so the blockchain comparison has something to catch.
    test_metrics[metric_name] = new_metric
    round_item["model_hash"] = "0x" + ("f" * 64)
    new_data["tamper_demo"] = {
        "changed_round": int(round_item["round"]),
        "metric_name": metric_name,
        "old_metric": old_metric,
        "new_metric": new_metric,
    }
    save_json(new_data, output_path)
    result = {
        "tampered_metrics_path": output_path,
        "changed_round": int(round_item["round"]),
        "old_metric": old_metric,
        "new_metric": new_metric,
    }
    return result

def make_conclusion(original_check, tampered_check):
    """Summarises whether the audit trail caught the changed record."""
    if original_check["mismatch_count"] == 0 and tampered_check["mismatch_count"] > 0:
        return "tampering_detected"
    if original_check["mismatch_count"] > 0:
        return "original_record_did_not_match_chain"
    return "tampering_not_detected"

def run_tamper_demo(config_path=None, method_name="fedprox"):
    """Runs the FedProx tamper-evidence demo."""
    config = read_config(config_path)
    blockchain = config["blockchain"]
    metric_name = blockchain["metric_name"]
    audit_data = load_json(blockchain["audit_log_path"])
    chain_logs = audit_data["chain_logs"]
    metrics_path = get_metrics_path(config, method_name)
    entries = load_round_entries(metrics_path, method_name, metric_name)
    original_check = compare_entries_to_chain(entries, chain_logs)
    tamper_info = make_tampered_metrics_copy(
        metrics_path,
        blockchain["tampered_metrics_path"],
        metric_name,
    )
    tampered_entries = load_round_entries(
        blockchain["tampered_metrics_path"],
        method_name,
        metric_name,
    )
    tampered_check = compare_entries_to_chain(tampered_entries, chain_logs)
    final_result = {
        "method": method_name,
        "metric_name": metric_name,
        "audit_log_path": blockchain["audit_log_path"],
        "original_metrics_path": metrics_path,
        "tampered_metrics_path": blockchain["tampered_metrics_path"],
        "tamper_info": tamper_info,
        "original_check": original_check,
        "tampered_check": tampered_check,
        "conclusion": make_conclusion(original_check, tampered_check),
    }
    save_json(final_result, blockchain["tamper_report_path"])
    return final_result
