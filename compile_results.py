import sys
import os

# Add necessary paths
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "node_service")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "node_service", "src")))

from run_scaling_experiments import ScalingExperimentRunner

if __name__ == "__main__":
    runner = ScalingExperimentRunner()
    runner.generate_plots()
    runner.generate_reports()
    print("Plots and reports generated successfully from current CSV files!")
