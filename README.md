# Blockchain-Integrated Federated Learning for Diabetes Diagnosis

This repository contains a proof-of-concept blockchain-integrated federated learning workflow for diabetes diagnosis across simulated non-IID healthcare institutions.

The project demonstrates how hospitals can train local models without centralising patient records, aggregate those models with federated learning, and record training or anomaly decisions on a local blockchain audit trail.

## Features

- Diabetes dataset preparation and risk-profile hospital splitting
- Centralised, local-only, FedAvg, and FedProx model training
- Poisoning attack simulation with anomaly-based defence
- SHAP-based model explainability outputs
- Solidity smart contract for federated training audit logs
- Tamper-evidence demo comparing local metrics with blockchain records

## Project Structure

- `src/` contains the Python pipeline and command-line interface.
- `data/` contains raw and processed diabetes datasets.
- `models/` contains saved model outputs.
- `outputs/` contains generated metrics, figures, summaries, and blockchain audit evidence.
- `smart-contracts/` contains the Hardhat project and Solidity audit contract.
- `requirements.txt` lists the Python dependencies.

## Setup

Install the Python dependencies:

```bash
pip install -r requirements.txt
```

Install the smart contract dependencies:

```bash
cd smart-contracts
npm install
cd ..
```

## Main Commands

Prepare the dataset:

```bash
python -m src.cli check-data
```

Train the core models:

```bash
python -m src.cli train-central
python -m src.cli train-local
python -m src.cli train-fedavg
python -m src.cli train-fedprox
```

Run the poisoning and anomaly detection example:

```bash
python -m src.cli poisoning-example
```

Create result summaries and figures:

```bash
python -m src.cli summarize-results
python -m src.cli make-figures
python -m src.cli explain-model
```

Run the full local pipeline:

```bash
python -m src.cli run-all
```

## Blockchain Audit Demo

Start a local Hardhat chain:

```bash
cd smart-contracts
npm run compile
npm run node
```

In another terminal, deploy the contract and write audit logs:

```bash
python -m src.cli blockchain-log --method fedprox --deploy
python -m src.cli anomaly-log --deploy
```

Run the tamper-evidence check:

```bash
python -m src.cli tamper-demo
```

The tamper demo compares stored local metrics with the blockchain audit trail, then checks a deliberately changed metrics file to show that mismatches can be detected.

## Included Results

The repository includes generated evidence for the main experiments. The current proof-of-concept results show that:

- Federated models perform close to the centralised baseline.
- Scaled poisoning can significantly damage the global model.
- Anomaly detection can recover performance close to the clean baseline.
- Blockchain logging provides a tamper-evident audit record for training and anomaly decisions.

## Limitations

- Healthcare institutions are simulated from a public dataset.
- The blockchain demo uses a local Hardhat network.
- The model and attack scenarios are intentionally simple research examples.
- This is not a clinical diagnostic system.
