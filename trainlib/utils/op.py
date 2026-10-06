from torch import Tensor


def r2_score(y: Tensor, y_hat: Tensor) -> Tensor:
    ss_res = ((y - y_hat) ** 2).sum()
    ss_tot = ((y - y.mean()) ** 2).sum()
    r2 = 1 - ss_res / ss_tot

    return r2
