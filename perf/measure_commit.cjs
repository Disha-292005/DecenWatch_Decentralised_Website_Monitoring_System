const path = require("path");
const hre = require(path.join(process.cwd(), "node_modules", "hardhat"));

async function main() {
  const { ethers } = hre;
  const signers = await ethers.getSigners();
  const owner = signers[0];

  const scales = [10, 20, 50];
  const K_ITERATIONS = 30;

  console.log("================================================================================");
  console.log("MEASURING REAL ON-CHAIN COMMIT ON LOCAL HARDHAT (SINGLE LEADER BATCH)");
  console.log("================================================================================");

  for (const n_nodes of scales) {
    // Deploy fresh contract for this scale
    const Factory = await ethers.getContractFactory("ProofOfReputation");
    const contract = await Factory.deploy();
    await contract.waitForDeployment();

    const nodeIds = [];
    const trusts = [];
    const scores = [];
    const verdicts = [];
    const reps = [];

    for (let i = 0; i < n_nodes; i++) {
      const nid = `node_${i}`;
      nodeIds.push(nid);
      trusts.push(800);
      scores.push(900);
      verdicts.push(0);
      reps.push(860);

      let signer;
      if (i < signers.length) {
        signer = signers[i];
      } else {
        signer = ethers.Wallet.createRandom().connect(ethers.provider);
        await owner.sendTransaction({ to: signer.address, value: ethers.parseEther("0.1") });
      }
      await contract.connect(signer).registerNode(nid);
    }

    // Warm up
    const warmTx = await contract.batchUpdateReputation(nodeIds, trusts, scores);
    await warmTx.wait();

    const samples_ms = [];
    let gasUsedLast = 0;

    for (let it = 0; it < K_ITERATIONS; it++) {
      const t0 = process.hrtime.bigint();
      const tx = await contract.batchUpdateReputation(nodeIds, trusts, scores);
      const rc = await tx.wait();
      const t1 = process.hrtime.bigint();
      const ms = Number(t1 - t0) / 1e6;
      samples_ms.push(ms);
      gasUsedLast = Number(rc.gasUsed);
    }

    samples_ms.sort((a, b) => a - b);
    const p50 = samples_ms[Math.floor(K_ITERATIONS * 0.50)];
    const p95 = samples_ms[Math.floor(K_ITERATIONS * 0.95)];
    const mean = samples_ms.reduce((a, b) => a + b, 0) / K_ITERATIONS;

    console.log(`N = ${n_nodes}: raw_samples_count=${K_ITERATIONS}, mean=${mean.toFixed(2)} ms, p50=${p50.toFixed(2)} ms, p95=${p95.toFixed(2)} ms, gasUsed=${gasUsedLast}`);
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
