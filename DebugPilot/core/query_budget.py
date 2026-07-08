from __future__ import annotations


class QueryBudget:
    def __init__(self, max_queries: int | None = None) -> None:
        self.max_queries = max_queries
        self.used_queries = 0

    @property
    def remaining(self) -> int | None:
        if self.max_queries is None:
            return None
        return self.max_queries - self.used_queries

    def consume(self, amount: int = 1) -> None:
        if amount < 0:
            raise ValueError("amount must be non-negative")
        if self.max_queries is not None and self.used_queries + amount > self.max_queries:
            raise RuntimeError(
                f"Query budget exceeded: used={self.used_queries}, "
                f"requested={amount}, max={self.max_queries}"
            )
        self.used_queries += amount

    def can_consume(self, amount: int = 1) -> bool:
        if amount < 0:
            return False
        if self.max_queries is None:
            return True
        return self.used_queries + amount <= self.max_queries

    def to_dict(self) -> dict:
        return {
            "max_queries": self.max_queries,
            "used_queries": self.used_queries,
            "remaining": self.remaining,
        }
