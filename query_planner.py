#!/usr/bin/env python3
"""Query planner — cost-based SQL query optimization.

One file. Zero deps. Does one thing well.

Implements a simplified query planner with table stats, selectivity estimation,
join ordering via dynamic programming, and EXPLAIN output.
"""
import sys, itertools, math

class TableStats:
    def __init__(self, name, rows, avg_row_bytes=100, indexes=None):
        self.name = name
        self.rows = rows
        self.avg_row_bytes = avg_row_bytes
        self.indexes = indexes or {}  # col -> cardinality
        self.pages = max(1, (rows * avg_row_bytes) // 8192)

class Predicate:
    def __init__(self, table, column, op, value=None):
        self.table = table
        self.column = column
        self.op = op  # '=', '<', '>', 'range', 'like'
        self.value = value

    def selectivity(self, stats):
        card = stats.indexes.get(self.column, stats.rows)
        if self.op == '=':
            return 1.0 / card
        elif self.op in ('<', '>'):
            return 1.0 / 3.0
        elif self.op == 'range':
            return 1.0 / 4.0
        elif self.op == 'like':
            return 1.0 / 10.0
        return 0.5

class JoinCondition:
    def __init__(self, left_table, left_col, right_table, right_col):
        self.left_table = left_table
        self.left_col = left_col
        self.right_table = right_table
        self.right_col = right_col

class ScanPlan:
    def __init__(self, table, method, cost, rows):
        self.table = table
        self.method = method  # 'seq_scan', 'index_scan'
        self.cost = cost
        self.rows = rows

    def explain(self, indent=0):
        pad = "  " * indent
        return f"{pad}{self.method}({self.table}) cost={self.cost:.0f} rows={self.rows:.0f}"

class JoinPlan:
    def __init__(self, left, right, method, cost, rows):
        self.left = left
        self.right = right
        self.method = method  # 'nested_loop', 'hash_join', 'merge_join'
        self.cost = cost
        self.rows = rows

    def explain(self, indent=0):
        pad = "  " * indent
        lines = [f"{pad}{self.method} cost={self.cost:.0f} rows={self.rows:.0f}"]
        lines.append(self.left.explain(indent + 1))
        lines.append(self.right.explain(indent + 1))
        return "\n".join(lines)

class QueryPlanner:
    def __init__(self):
        self.tables = {}

    def add_table(self, stats):
        self.tables[stats.name] = stats

    def plan_scan(self, table_name, predicates=None):
        stats = self.tables[table_name]
        sel = 1.0
        for p in (predicates or []):
            if p.table == table_name:
                sel *= p.selectivity(stats)
        est_rows = max(1, stats.rows * sel)
        # Check if index scan is worthwhile
        best_method = 'seq_scan'
        best_cost = stats.pages  # sequential I/O
        for p in (predicates or []):
            if p.table == table_name and p.column in stats.indexes and p.op == '=':
                idx_cost = math.log2(stats.rows) + est_rows * 4  # random I/O
                if idx_cost < best_cost:
                    best_cost = idx_cost
                    best_method = f'index_scan({p.column})'
        return ScanPlan(table_name, best_method, best_cost, est_rows)

    def plan_join(self, left, right, join_cond=None):
        # Estimate join rows
        if join_cond:
            left_stats = self.tables.get(join_cond.left_table)
            right_stats = self.tables.get(join_cond.right_table)
            if left_stats and right_stats:
                left_card = left_stats.indexes.get(join_cond.left_col, left_stats.rows)
                right_card = right_stats.indexes.get(join_cond.right_col, right_stats.rows)
                sel = 1.0 / max(left_card, right_card)
            else:
                sel = 0.1
        else:
            sel = 0.1
        est_rows = max(1, left.rows * right.rows * sel)

        # Cost models
        nl_cost = left.cost + left.rows * right.cost  # nested loop
        hj_cost = left.cost + right.cost + 3 * (left.rows + right.rows)  # hash join
        mj_cost = left.cost + right.cost + left.rows * math.log2(max(1, left.rows)) + right.rows * math.log2(max(1, right.rows))

        costs = [('nested_loop', nl_cost), ('hash_join', hj_cost), ('merge_join', mj_cost)]
        best_method, best_cost = min(costs, key=lambda x: x[1])
        return JoinPlan(left, right, best_method, best_cost, est_rows)

    def optimize_join_order(self, table_names, joins, predicates=None):
        """Dynamic programming join ordering (System R style)."""
        n = len(table_names)
        scans = {t: self.plan_scan(t, predicates) for t in table_names}
        if n == 1:
            return scans[table_names[0]]
        # Build join graph
        join_map = {}
        for j in joins:
            join_map[(j.left_table, j.right_table)] = j
            join_map[(j.right_table, j.left_table)] = j
        # DP over subsets
        best = {frozenset([t]): scans[t] for t in table_names}
        for size in range(2, n + 1):
            for subset in itertools.combinations(table_names, size):
                fs = frozenset(subset)
                best_plan = None
                for i in range(1, len(subset)):
                    for left_combo in itertools.combinations(subset, i):
                        left_set = frozenset(left_combo)
                        right_set = fs - left_set
                        if left_set not in best or right_set not in best:
                            continue
                        # Find join condition
                        jc = None
                        for lt in left_set:
                            for rt in right_set:
                                if (lt, rt) in join_map:
                                    jc = join_map[(lt, rt)]
                                    break
                        plan = self.plan_join(best[left_set], best[right_set], jc)
                        if best_plan is None or plan.cost < best_plan.cost:
                            best_plan = plan
                if best_plan:
                    best[fs] = best_plan
        return best.get(frozenset(table_names))

def main():
    planner = QueryPlanner()
    planner.add_table(TableStats("users", 100000, indexes={"id": 100000, "email": 100000}))
    planner.add_table(TableStats("orders", 500000, indexes={"id": 500000, "user_id": 100000}))
    planner.add_table(TableStats("items", 2000000, indexes={"id": 2000000, "order_id": 500000}))

    predicates = [Predicate("users", "email", "=", "test@example.com")]
    joins = [
        JoinCondition("users", "id", "orders", "user_id"),
        JoinCondition("orders", "id", "items", "order_id"),
    ]

    plan = planner.optimize_join_order(["users", "orders", "items"], joins, predicates)
    print("EXPLAIN:")
    print(plan.explain())
    print(f"\nTotal cost: {plan.cost:.0f}")

if __name__ == "__main__":
    main()
