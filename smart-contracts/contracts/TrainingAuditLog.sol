// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;

contract TrainingAuditLog {
    struct TrainingLog {
        uint256 roundNumber;
        string clientId;
        bytes32 modelHash;
        uint256 timestamp;
        uint256 validationMetric;
        address sender;
    }

    struct AnomalyLog {
        uint256 roundNumber;
        string clientId;
        uint256 updateDistance;
        uint256 threshold;
        bool accepted;
        uint256 timestamp;
        address sender;
    }

    TrainingLog[] private logs;
    AnomalyLog[] private anomalyLogs;

    event TrainingRoundLogged(
        uint256 indexed logId,
        uint256 indexed roundNumber,
        string clientId,
        bytes32 modelHash,
        uint256 timestamp,
        uint256 validationMetric,
        address sender
    );

    event AnomalyLogged(
        uint256 indexed logId,
        uint256 indexed roundNumber,
        string clientId,
        uint256 updateDistance,
        uint256 threshold,
        bool accepted,
        uint256 timestamp,
        address sender
    );

    function addLog(
        uint256 roundNumber,
        string calldata clientId,
        bytes32 modelHash,
        uint256 validationMetric
    ) external {
        TrainingLog memory newLog = TrainingLog({
            roundNumber: roundNumber,
            clientId: clientId,
            modelHash: modelHash,
            timestamp: block.timestamp,
            validationMetric: validationMetric,
            sender: msg.sender
        });

        logs.push(newLog);

        emit TrainingRoundLogged(
            logs.length - 1,
            roundNumber,
            clientId,
            modelHash,
            block.timestamp,
            validationMetric,
            msg.sender
        );
    }

    function getLogCount() external view returns (uint256) {
        return logs.length;
    }

    function getLog(uint256 index) external view returns (
        uint256 roundNumber,
        string memory clientId,
        bytes32 modelHash,
        uint256 timestamp,
        uint256 validationMetric,
        address sender
    ) {
        TrainingLog storage item = logs[index];

        return (
            item.roundNumber,
            item.clientId,
            item.modelHash,
            item.timestamp,
            item.validationMetric,
            item.sender
        );
    }

    function addAnomalyLog(
        uint256 roundNumber,
        string calldata clientId,
        uint256 updateDistance,
        uint256 threshold,
        bool accepted
    ) external {
        AnomalyLog memory newLog = AnomalyLog({
            roundNumber: roundNumber,
            clientId: clientId,
            updateDistance: updateDistance,
            threshold: threshold,
            accepted: accepted,
            timestamp: block.timestamp,
            sender: msg.sender
        });

        anomalyLogs.push(newLog);

        emit AnomalyLogged(
            anomalyLogs.length - 1,
            roundNumber,
            clientId,
            updateDistance,
            threshold,
            accepted,
            block.timestamp,
            msg.sender
        );
    }

    function getAnomalyLogCount() external view returns (uint256) {
        return anomalyLogs.length;
    }

    function getAnomalyLog(uint256 index) external view returns (
        uint256 roundNumber,
        string memory clientId,
        uint256 updateDistance,
        uint256 threshold,
        bool accepted,
        uint256 timestamp,
        address sender
    ) {
        AnomalyLog storage item = anomalyLogs[index];

        return (
            item.roundNumber,
            item.clientId,
            item.updateDistance,
            item.threshold,
            item.accepted,
            item.timestamp,
            item.sender
        );
    }
}
