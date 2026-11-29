"""Launch the three-task differentiable-forest pilot using existing local conventions."""
import sys
from run_pairwise_redesign_experiment import main

if __name__ == "__main__":
    if "--tasks" not in sys.argv:
        sys.argv.extend(["--tasks", "regression__airfoil", "regression__yacht", "regression__diabets"])
    raise SystemExit(main(driver="tools/t1_soft_forest.py"))
