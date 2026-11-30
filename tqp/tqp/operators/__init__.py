from .base import TensorOperator
from .relational import (AggregateOp, FilterOp, JoinOp, LimitOp, ProjectOp, ScanOp, SortOp, TopKOp)

# Planning layer dictionary: IR operator alias -> tensor program implementation
OPERATOR_REGISTRY = {
    "Scan": ScanOp,
    "Filter": FilterOp,
    "Project": ProjectOp,
    "Aggregate": AggregateOp,
    "Sort": SortOp,
    "TopK": TopKOp,
    "Limit": LimitOp,
    "Join": JoinOp,
}
