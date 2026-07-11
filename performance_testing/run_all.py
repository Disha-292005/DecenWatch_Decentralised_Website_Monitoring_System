import os
import sys
import asyncio
import subprocess

# Ensure we are in the root directory context
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

async def main():
    print("=========================================================")
    print("Starting Performance Evaluation Framework Pipeline")
    print("=========================================================")
    
    # 1. Run the benchmark evaluation matrix
    print("\n[Step 1] Running Benchmark Evaluation Matrix (run_eval.py)...")
    import run_eval
    runner = run_eval.PerformanceEvaluator()
    await runner.run_eval_matrix()
    
    # 2. Generate publication-quality plots
    print("\n[Step 2] Generating Scalability Graphs (visualize.py)...")
    import visualize
    visualize.generate_plots()
    
    # 3. Compile markdown analysis report and JSON summary
    print("\n[Step 3] Compiling Performance Analysis Report (generate_report.py)...")
    import generate_report
    generate_report.generate_report_file()
    
    print("\n=========================================================")
    print("Performance Evaluation Framework execution completed!")
    print("Results are saved under performance_testing/results/")
    print("Visual graphs are saved under performance_testing/results/plots/")
    print("Markdown report is generated as performance_testing/performance_report.md")
    print("=========================================================")

if __name__ == "__main__":
    asyncio.run(main())
