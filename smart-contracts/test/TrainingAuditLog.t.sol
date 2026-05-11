// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;

import {TrainingAuditLog} from "../contracts/TrainingAuditLog.sol";

contract TrainingAuditLogTest {
    TrainingAuditLog auditLog;

    function setUp() public {
        auditLog = new TrainingAuditLog();
    }

    function test_AddLogStoresTrainingRound() public {
        bytes32 modelHash = keccak256("round-one-model");

        auditLog.addLog(1, "fedprox_global", modelHash, 5769);

        require(auditLog.getLogCount() == 1, "log count should be 1");

        (
            uint256 roundNumber,
            string memory clientId,
            bytes32 savedHash,
            ,
            uint256 validationMetric,
            address sender
        ) = auditLog.getLog(0);

        require(roundNumber == 1, "wrong round");
        require(
            keccak256(bytes(clientId)) == keccak256(bytes("fedprox_global")),
            "wrong client"
        );
        require(savedHash == modelHash, "wrong hash");
        require(validationMetric == 5769, "wrong metric");
        require(sender == address(this), "wrong sender");
    }

    function test_AddAnomalyLogStoresDecision() public {
        auditLog.addAnomalyLog(2, "client_3", 900000, 250000, false);

        require(auditLog.getAnomalyLogCount() == 1, "anomaly count should be 1");

        (
            uint256 roundNumber,
            string memory clientId,
            uint256 updateDistance,
            uint256 threshold,
            bool accepted,
            ,
            address sender
        ) = auditLog.getAnomalyLog(0);

        require(roundNumber == 2, "wrong round");
        require(
            keccak256(bytes(clientId)) == keccak256(bytes("client_3")),
            "wrong client"
        );
        require(updateDistance == 900000, "wrong distance");
        require(threshold == 250000, "wrong threshold");
        require(accepted == false, "wrong accepted value");
        require(sender == address(this), "wrong sender");
    }
}
