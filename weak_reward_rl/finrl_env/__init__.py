"""FinRL's PortfolioOptimizationEnv, copied for reference (env_portfolio_optimization.py; MIT License, LICENSE_FinRL).
The project's environment is custom_portfolio_env.CustomPortfolioEnv; check_environment.py checks its settlement against
this original (it imports gym 0.25, as FinRL does)."""
import numpy as np

np.bool8 = np.bool_  # incompatibility between gym==0.25.2 and numpy > 2.0 (as in the course projects)
