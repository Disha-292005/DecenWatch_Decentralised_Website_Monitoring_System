const { expect } = require("chai");
const { ethers } = require("hardhat");

describe("ProofOfReputation", function () {
  let proofOfReputation;
  let owner;
  let addr1;
  let addr2;
  let addrs;

  beforeEach(async function () {
    // Get the ContractFactory and Signers here.
    const ProofOfReputation = await ethers.getContractFactory("ProofOfReputation");
    [owner, addr1, addr2, ...addrs] = await ethers.getSigners();

    // To deploy our contract
    proofOfReputation = await ProofOfReputation.deploy();
    await proofOfReputation.waitForDeployment();
  });

  describe("Deployment", function () {
    it("Should set the right owner", async function () {
      expect(await proofOfReputation.owner()).to.equal(owner.address);
    });

    it("Should start with zero registered nodes", async function () {
      expect(await proofOfReputation.getNodeCount()).to.equal(0);
    });
  });

  describe("Node Registration", function () {
    it("Should register a new node", async function () {
      const nodeId = "node_test_1";
      await expect(proofOfReputation.registerNode(nodeId))
        .to.emit(proofOfReputation, "NodeRegistered")
        .withArgs(nodeId, owner.address);

      expect(await proofOfReputation.isNodeRegistered(nodeId)).to.be.true;
      expect(await proofOfReputation.getNodeCount()).to.equal(1);
    });

    it("Should not allow duplicate registration", async function () {
      const nodeId = "node_test_1";
      await proofOfReputation.registerNode(nodeId);
      
      await expect(proofOfReputation.registerNode(nodeId))
        .to.be.revertedWith("Node already registered");
    });

    it("Should not allow empty node ID", async function () {
      await expect(proofOfReputation.registerNode(""))
        .to.be.revertedWith("Node ID cannot be empty");
    });
  });

  describe("Reputation Management", function () {
    const nodeId = "node_test_1";
    const monitoringTrust = 800; // 0.8
    const mlScore = 900; // 0.9
    const expectedReputation = (monitoringTrust * 40 + mlScore * 60) / 100; // 860

    beforeEach(async function () {
      await proofOfReputation.registerNode(nodeId);
    });

    it("Should update node reputation correctly", async function () {
      await expect(proofOfReputation.updateReputation(nodeId, monitoringTrust, mlScore))
        .to.emit(proofOfReputation, "ReputationUpdated")
        .withArgs(nodeId, expectedReputation, monitoringTrust, mlScore);

      const reputation = await proofOfReputation.getNodeReputation(nodeId);
      expect(reputation.reputation).to.equal(expectedReputation);
      expect(reputation.monitoringTrust).to.equal(monitoringTrust);
      expect(reputation.mlScore).to.equal(mlScore);
    });

    it("Should calculate PoR formula correctly", async function () {
      // Test with different values
      const testCases = [
        { monitoringTrust: 1000, mlScore: 1000, expected: 1000 },
        { monitoringTrust: 0, mlScore: 0, expected: 0 },
        { monitoringTrust: 500, mlScore: 500, expected: 500 },
        { monitoringTrust: 800, mlScore: 900, expected: 860 }
      ];

      for (const testCase of testCases) {
        await proofOfReputation.updateReputation(nodeId, testCase.monitoringTrust, testCase.mlScore);
        const reputation = await proofOfReputation.getNodeReputation(nodeId);
        expect(reputation.reputation).to.equal(testCase.expected);
      }
    });

    it("Should not allow values > 1000", async function () {
      await expect(proofOfReputation.updateReputation(nodeId, 1001, mlScore))
        .to.be.revertedWith("Monitoring trust must be <= 1000");
      
      await expect(proofOfReputation.updateReputation(nodeId, monitoringTrust, 1001))
        .to.be.revertedWith("ML score must be <= 1000");
    });

    it("Should not allow reputation update for unregistered node", async function () {
      const unregisteredNodeId = "unregistered_node";
      await expect(proofOfReputation.updateReputation(unregisteredNodeId, monitoringTrust, mlScore))
        .to.be.revertedWith("Node must be registered");
    });
  });

  describe("Report Submission", function () {
    const nodeId = "node_test_1";

    beforeEach(async function () {
      await proofOfReputation.registerNode(nodeId);
    });

    it("Should submit reports and update statistics", async function () {
      // Submit some reports
      await proofOfReputation.submitReport(nodeId, true);
      await proofOfReputation.submitReport(nodeId, true);
      await proofOfReputation.submitReport(nodeId, false);

      const stats = await proofOfReputation.getNodeStats(nodeId);
      expect(stats.totalReports).to.equal(3);
      expect(stats.successfulReports).to.equal(2);
      expect(stats.successRate).to.equal(66); // 2/3 * 100 = 66.66, rounded down
    });

    it("Should emit ReportSubmitted event", async function () {
      await expect(proofOfReputation.submitReport(nodeId, true))
        .to.emit(proofOfReputation, "ReportSubmitted")
        .withArgs(nodeId, true);
    });

    it("Should not allow report submission for unregistered node", async function () {
      const unregisteredNodeId = "unregistered_node";
      await expect(proofOfReputation.submitReport(unregisteredNodeId, true))
        .to.be.revertedWith("Node must be registered");
    });
  });

  describe("Query Functions", function () {
    const nodeId1 = "node_test_1";
    const nodeId2 = "node_test_2";

    beforeEach(async function () {
      await proofOfReputation.registerNode(nodeId1);
      await proofOfReputation.connect(addr1).registerNode(nodeId2);
      
      // Set different reputations
      await proofOfReputation.updateReputation(nodeId1, 800, 900); // 860
      await proofOfReputation.updateReputation(nodeId2, 600, 700); // 660
    });

    it("Should return all registered nodes", async function () {
      const allNodes = await proofOfReputation.getAllNodes();
      expect(allNodes.length).to.equal(2);
      expect(allNodes).to.include(nodeId1);
      expect(allNodes).to.include(nodeId2);
    });

    it("Should return top nodes by reputation", async function () {
      const [topNodeIds, topReputations] = await proofOfReputation.getTopNodes(2);
      expect(topNodeIds[0]).to.equal(nodeId1); // Higher reputation
      expect(topNodeIds[1]).to.equal(nodeId2);
      expect(topReputations[0]).to.equal(860);
      expect(topReputations[1]).to.equal(660);
    });

    it("Should limit top nodes to requested number", async function () {
      const [topNodeIds, topReputations] = await proofOfReputation.getTopNodes(1);
      expect(topNodeIds.length).to.equal(1);
      expect(topReputations.length).to.equal(1);
      expect(topNodeIds[0]).to.equal(nodeId1);
    });
  });

  describe("Owner Functions", function () {
    it("Should allow owner to transfer ownership", async function () {
      await proofOfReputation.transferOwnership(addr1.address);
      expect(await proofOfReputation.owner()).to.equal(addr1.address);
    });

    it("Should not allow non-owner to transfer ownership", async function () {
      await expect(proofOfReputation.connect(addr1).transferOwnership(addr2.address))
        .to.be.revertedWith("Only owner can call this function");
    });

    it("Should allow owner to remove node", async function () {
      const nodeId = "node_test_1";
      await proofOfReputation.registerNode(nodeId);
      
      await proofOfReputation.removeNode(nodeId);
      expect(await proofOfReputation.isNodeRegistered(nodeId)).to.be.false;
      expect(await proofOfReputation.getNodeCount()).to.equal(0);
    });

    it("Should not allow non-owner to remove node", async function () {
      const nodeId = "node_test_1";
      await proofOfReputation.registerNode(nodeId);
      
      await expect(proofOfReputation.connect(addr1).removeNode(nodeId))
        .to.be.revertedWith("Only owner can call this function");
    });
  });

  describe("Persistent Slashing & Regression Verification", function () {
    const nodeId = "node_slash_test";

    beforeEach(async function () {
      await proofOfReputation.registerNode(nodeId);
    });

    it("REGRESSION: should keep reputation penalized across subsequent epoch updates", async function () {
      // 1. Initial healthy reputation = 1000
      await proofOfReputation.updateReputation(nodeId, 1000, 1000);
      let rep = await proofOfReputation.getNodeReputation(nodeId);
      expect(rep.reputation).to.equal(1000n);

      // 2. Slash node by 10% (1000 basis points) in epoch 1 -> reputation drops to 900
      await proofOfReputation.slashNode(nodeId, 1000, "Byzantine report in epoch 1", 1);
      rep = await proofOfReputation.getNodeReputation(nodeId);
      expect(rep.reputation).to.equal(900n);

      // 3. Next epoch update (epoch 2) with raw score 1000 -> MUST remain penalized at 900
      await proofOfReputation.updateReputation(nodeId, 1000, 1000);
      rep = await proofOfReputation.getNodeReputation(nodeId);
      expect(rep.reputation).to.equal(900n); // On old contract, this returns 1000 and FAILS!
    });

    it("NON-COMPOUNDING: updateReputation then slashNode in same epoch for 5 epochs keeps rep at raw*0.9", async function () {
      // Rule 1a: repeated slashes at 1000 bps without increase must not compound stored rep
      for (let epoch = 1; epoch <= 5; epoch++) {
        await proofOfReputation.updateReputation(nodeId, 1000, 1000);
        await proofOfReputation.slashNode(nodeId, 1000, `Repeated slash in epoch ${epoch}`, epoch);
        const rep = await proofOfReputation.getNodeReputation(nodeId);
        expect(rep.reputation).to.equal(900n);
        expect(await proofOfReputation.slashPenaltyBps(nodeId)).to.equal(1000n);
      }
    });

    it("PROBATION DECAY TIMELINE: exact 10-epoch worked example recovery", async function () {
      // Initial slash of 10% (1000 bps)
      await proofOfReputation.slashNode(nodeId, 1000, "Initial slash", 1);
      expect(await proofOfReputation.slashPenaltyBps(nodeId)).to.equal(1000n);

      // Epochs 1 to 5: Clean updates (1000, 1000). Probation period: penalty strictly stays 1000 bps, rep = 900
      for (let epoch = 1; epoch <= 5; epoch++) {
        await proofOfReputation.updateReputation(nodeId, 1000, 1000);
        const rep = await proofOfReputation.getNodeReputation(nodeId);
        expect(rep.reputation).to.equal(900n);
        expect(await proofOfReputation.consecutiveHonestUpdates(nodeId)).to.equal(BigInt(epoch));
        expect(await proofOfReputation.slashPenaltyBps(nodeId)).to.equal(1000n);
      }

      // Epoch 6: First decay (-200 bps -> 800 bps), rep = 920
      await proofOfReputation.updateReputation(nodeId, 1000, 1000);
      let rep = await proofOfReputation.getNodeReputation(nodeId);
      expect(rep.reputation).to.equal(920n);
      expect(await proofOfReputation.slashPenaltyBps(nodeId)).to.equal(800n);

      // Epoch 7: Second decay (-200 bps -> 600 bps), rep = 940
      await proofOfReputation.updateReputation(nodeId, 1000, 1000);
      rep = await proofOfReputation.getNodeReputation(nodeId);
      expect(rep.reputation).to.equal(940n);
      expect(await proofOfReputation.slashPenaltyBps(nodeId)).to.equal(600n);

      // Epoch 8: Third decay (-200 bps -> 400 bps), rep = 960
      await proofOfReputation.updateReputation(nodeId, 1000, 1000);
      rep = await proofOfReputation.getNodeReputation(nodeId);
      expect(rep.reputation).to.equal(960n);
      expect(await proofOfReputation.slashPenaltyBps(nodeId)).to.equal(400n);

      // Epoch 9: Fourth decay (-200 bps -> 200 bps), rep = 980
      await proofOfReputation.updateReputation(nodeId, 1000, 1000);
      rep = await proofOfReputation.getNodeReputation(nodeId);
      expect(rep.reputation).to.equal(980n);
      expect(await proofOfReputation.slashPenaltyBps(nodeId)).to.equal(200n);

      // Epoch 10: Fifth decay (-200 bps -> 0 bps), rep = 1000 (full recovery)
      await proofOfReputation.updateReputation(nodeId, 1000, 1000);
      rep = await proofOfReputation.getNodeReputation(nodeId);
      expect(rep.reputation).to.equal(1000n);
      expect(await proofOfReputation.slashPenaltyBps(nodeId)).to.equal(0n);
    });

    it("LAPSE RESET: degraded update during probation resets recovery counter", async function () {
      await proofOfReputation.slashNode(nodeId, 1000, "Slash", 1);
      
      // Advance 3 clean epochs
      for (let i = 1; i <= 3; i++) {
        await proofOfReputation.updateReputation(nodeId, 1000, 1000);
      }
      expect(await proofOfReputation.consecutiveHonestUpdates(nodeId)).to.equal(3n);

      // Submit degraded telemetry (< 600)
      await proofOfReputation.updateReputation(nodeId, 400, 500);
      expect(await proofOfReputation.consecutiveHonestUpdates(nodeId)).to.equal(0n);
      expect(await proofOfReputation.slashPenaltyBps(nodeId)).to.equal(1000n);
    });

    it("PERMANENT EXPULSION: 10,000 bps (100%) penalty never decays", async function () {
      await proofOfReputation.slashNode(nodeId, 10000, "Malicious syndicate", 1);
      let rep = await proofOfReputation.getNodeReputation(nodeId);
      expect(rep.reputation).to.equal(0n);
      expect(await proofOfReputation.slashPenaltyBps(nodeId)).to.equal(10000n);

      // Run 10 clean updates: reputation must remain 0 and penalty 10000 bps
      for (let i = 1; i <= 10; i++) {
        await proofOfReputation.updateReputation(nodeId, 1000, 1000);
        rep = await proofOfReputation.getNodeReputation(nodeId);
        expect(rep.reputation).to.equal(0n);
        expect(await proofOfReputation.slashPenaltyBps(nodeId)).to.equal(10000n);
      }
    });

    it("BATCH PATHS: batchSlashNodes and batchUpdateReputation respect penalty", async function () {
      const node2 = "node_batch_2";
      await proofOfReputation.connect(addr1).registerNode(node2);

      await proofOfReputation.batchSlashNodes([nodeId, node2], [1000, 2000], "Batch slash", 1);
      expect(await proofOfReputation.slashPenaltyBps(nodeId)).to.equal(1000n);
      expect(await proofOfReputation.slashPenaltyBps(node2)).to.equal(2000n);

      // Batch update reputations with raw score 1000
      await proofOfReputation.batchUpdateReputation([nodeId, node2], [1000, 1000], [1000, 1000]);
      let rep1 = await proofOfReputation.getNodeReputation(nodeId);
      let rep2 = await proofOfReputation.getNodeReputation(node2);
      expect(rep1.reputation).to.equal(900n);  // 1000 * 0.9
      expect(rep2.reputation).to.equal(800n);  // 1000 * 0.8

      // submitEpochDecision must also respect penalty but NOT advance probation
      await proofOfReputation.submitEpochDecision(10, [nodeId, node2], [0, 0], [1000, 1000]);
      rep1 = await proofOfReputation.getNodeReputation(nodeId);
      rep2 = await proofOfReputation.getNodeReputation(node2);
      expect(rep1.reputation).to.equal(900n);
      expect(rep2.reputation).to.equal(800n);
      expect(await proofOfReputation.consecutiveHonestUpdates(nodeId)).to.equal(1n); // untouched by submitEpochDecision
    });

    it("GOVERNANCE: unslashNode is owner-only and restores reputation", async function () {
      await proofOfReputation.slashNode(nodeId, 1000, "Slash", 1);
      expect(await proofOfReputation.slashPenaltyBps(nodeId)).to.equal(1000n);

      // Non-owner call reverts
      await expect(proofOfReputation.connect(addr1).unslashNode(nodeId))
        .to.be.revertedWith("Only owner can call this function");

      // Owner restores
      await proofOfReputation.unslashNode(nodeId);
      expect(await proofOfReputation.slashPenaltyBps(nodeId)).to.equal(0n);
      expect(await proofOfReputation.consecutiveHonestUpdates(nodeId)).to.equal(0n);

      // Next update immediately restores to full raw reputation
      await proofOfReputation.updateReputation(nodeId, 1000, 1000);
      const rep = await proofOfReputation.getNodeReputation(nodeId);
      expect(rep.reputation).to.equal(1000n);
    });
  });
});
