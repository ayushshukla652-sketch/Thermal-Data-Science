"""Optional H100 offload for the big ridge pieces (Gram matrices and solves). Falls back to numpy if no GPU / torch.
float64 is used (H100 has full-rate-ish FP64), so results match the CPU path to rounding."""
import os
import numpy as np
try:
    import torch
    ON = torch.cuda.is_available() and os.environ.get("USE_GPU", "1") == "1"
except Exception:
    torch, ON = None, False
MIN = 20_000_000        # only offload products with more than this many multiply-adds (copy cost otherwise dominates)


def gram(X, Y):
    """returns X.T @ X, X.T @ Y"""
    if ON and X.shape[0] * X.shape[1] * X.shape[1] > MIN:
        x = torch.as_tensor(X, device="cuda", dtype=torch.float64)
        y = torch.as_tensor(Y, device="cuda", dtype=torch.float64)
        return (x.T @ x).cpu().numpy(), (x.T @ y).cpu().numpy()
    return X.T @ X, X.T @ Y


def solve(A, b):
    if ON and A.shape[0] >= 400:
        r = torch.linalg.solve(torch.as_tensor(A, device="cuda", dtype=torch.float64), torch.as_tensor(b, device="cuda", dtype=torch.float64))
        return r.cpu().numpy()
    return np.linalg.solve(A, b)
