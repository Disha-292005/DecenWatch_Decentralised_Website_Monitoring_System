import pkg from "hardhat";
import "dotenv/config";
import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";

const { ethers, network } = pkg;
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

async function main() {
  console.log("Deploying ProofOfReputation contract...");
  
  // Get the contract factory
  const ProofOfReputation = await ethers.getContractFactory("ProofOfReputation");
  
  // Deploy the contract
  const proofOfReputation = await ProofOfReputation.deploy();
  
  // Wait for deployment to complete (ethers.js v6 syntax)
  await proofOfReputation.waitForDeployment();
  
  const contractAddress = await proofOfReputation.getAddress();
  const deploymentTx = proofOfReputation.deploymentTransaction();
  console.log("ProofOfReputation deployed to:", contractAddress);
  console.log("Transaction hash:", deploymentTx.hash);
  
  // Create deployment info
  const signer = await ethers.provider.getSigner();
  const deploymentInfo = {
    contractAddress,
    network: network.name,
    deployer: await signer.getAddress(),
    timestamp: new Date().toISOString(),
    transactionHash: deploymentTx.hash
  };
  
  // Save deployment info
  const deploymentPath = path.join(__dirname, "..", "deployment.json");
  fs.writeFileSync(deploymentPath, JSON.stringify(deploymentInfo, null, 2));
  
  // Save ABI
  const abiPath = path.join(__dirname, "..", "ProofOfReputation.json");
  fs.writeFileSync(abiPath, JSON.stringify({
    abi: ProofOfReputation.interface.format("json"),
    address: contractAddress
  }, null, 2));
  
  console.log("Deployment info saved to:", deploymentPath);
  console.log("ABI saved to:", abiPath);
  
  console.log("\nContract deployment completed successfully!");
}

main()
  .then(() => process.exit(0))
  .catch((error) => {
    console.error("Deployment failed:", error);
    process.exit(1);
  });
