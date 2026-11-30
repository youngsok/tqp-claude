"""Date functions on int64 nanoseconds-since-epoch tensors."""
import torch

NS_PER_DAY = 86_400 * 1_000_000_000


def _civil(ns: torch.Tensor):
    # Howard Hinnant's civil_from_days, expressed with tensor integer ops
    z = torch.div(ns, NS_PER_DAY, rounding_mode="floor") + 719468
    era = torch.div(z, 146097, rounding_mode="floor")
    doe = z - era * 146097
    yoe = torch.div(doe - torch.div(doe, 1460, rounding_mode="floor") + torch.div(doe, 36524, rounding_mode="floor")
                    - torch.div(doe, 146096, rounding_mode="floor"), 365, rounding_mode="floor")
    y = yoe + era * 400
    doy = doe - (365 * yoe + torch.div(yoe, 4, rounding_mode="floor") - torch.div(yoe, 100, rounding_mode="floor"))
    mp = torch.div(5 * doy + 2, 153, rounding_mode="floor")
    d = doy - torch.div(153 * mp + 2, 5, rounding_mode="floor") + 1
    m = torch.where(mp < 10, mp + 3, mp - 9)
    y = y + (m <= 2).to(y.dtype)
    return y, m, d


def year(ns):
    return _civil(ns)[0]


def month(ns):
    return _civil(ns)[1]


def dayofmonth(ns):
    return _civil(ns)[2]
