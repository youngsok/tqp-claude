"""Figure 8: a prediction query mixing ML (one-hot encoding, scaling, concatenation, a
128-tree depth-8 gradient boosting model) with relational operators (join, aggregation,
filters) over TPC-H customer/orders. Systems:
  * TQP: SQL compiled by TQP + ML compiled to tensors (unified tensor program)
  * DuckDB (SQL) + scikit-learn (ML)
  * Spark SQL + MLlib
"""
import argparse
import json
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from common.bench import append_result, limit_threads, timeit  # noqa: E402

FEATURE_SQL = """
SELECT c_custkey, c_nationkey, c_acctbal, o_orderstatus, sum(o_totalprice) AS total
FROM customer, orders
WHERE c_custkey = o_custkey {filters}
GROUP BY c_custkey, c_nationkey, c_acctbal, o_orderstatus
"""
QUERY = FEATURE_SQL.format(filters="AND c_mktsegment = 'BUILDING' AND o_orderdate >= date '1993-10-01'")
NUM = ["c_custkey", "c_nationkey", "c_acctbal", "total"]
CAT = ["o_orderstatus"]
CATS = [["F", "O", "P"]]


def label(df):
    import numpy as np
    rng = np.random.default_rng(0)
    z = (np.sin(df.c_acctbal / 700) + (df.total / 4e5) * np.cos(df.c_nationkey) + 0.5 * (df.o_orderstatus == "F")
         + 0.3 * rng.standard_normal(len(df)))
    return (z > z.median()).astype(int)


def train(sf, model_dir):
    """Train scikit-learn and MLlib models once on a sample of the (unfiltered) feature query."""
    import duckdb
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from common.compare import data_dir, duckdb_con
    con = duckdb_con(data_dir(sf))
    df = con.execute("SELECT * FROM (" + FEATURE_SQL.format(filters="") + ") USING SAMPLE reservoir(20000 ROWS) REPEATABLE (7)").df()
    y = label(df)
    pipe = Pipeline([("prep", ColumnTransformer([("cat", OneHotEncoder(categories=CATS), CAT),
                                                 ("num", StandardScaler(), NUM)])),
                     ("gbt", GradientBoostingClassifier(n_estimators=128, max_depth=8, random_state=0))])
    t = time.time()
    pipe.fit(df[CAT + NUM], y)
    print("sklearn training", time.time() - t)
    os.makedirs(model_dir, exist_ok=True)
    pickle.dump(pipe, open(os.path.join(model_dir, "sk_pipe.pkl"), "wb"))
    df.assign(label=y).to_parquet(os.path.join(model_dir, "train.parquet"))


def train_mllib(spark, model_dir):
    from pyspark.ml import Pipeline as SPipeline
    from pyspark.ml.classification import GBTClassifier
    from pyspark.ml.feature import OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
    path = os.path.join(model_dir, "mllib_pipe")
    if os.path.exists(path):
        from pyspark.ml import PipelineModel
        return PipelineModel.load(path)
    df = spark.read.parquet(os.path.join(model_dir, "train.parquet"))
    stages = [StringIndexer(inputCol="o_orderstatus", outputCol="st_idx", stringOrderType="alphabetAsc"),
              OneHotEncoder(inputCol="st_idx", outputCol="st_oh", dropLast=False),
              VectorAssembler(inputCols=NUM, outputCol="num"),
              StandardScaler(inputCol="num", outputCol="num_s", withMean=True, withStd=True),
              VectorAssembler(inputCols=["st_oh", "num_s"], outputCol="features"),
              GBTClassifier(featuresCol="features", labelCol="label", maxIter=128, maxDepth=8, seed=0)]
    t = time.time()
    m = SPipeline(stages=stages).fit(df)
    print("mllib training", time.time() - t)
    m.save(path)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sf", type=float, default=10)
    ap.add_argument("--cores", type=int, default=1)
    ap.add_argument("--systems", nargs="*", default=["tqp", "duckdb_sklearn", "spark_mllib"])
    ap.add_argument("--train", action="store_true")
    a = ap.parse_args()
    model_dir = os.path.join(HERE, "..", "results", "pred_models")
    if a.train:
        train(1, model_dir)
        return
    limit_threads(a.cores)
    import numpy as np
    import torch
    torch.set_num_threads(a.cores)
    from common.compare import data_dir, duckdb_load_tables
    pipe = pickle.load(open(os.path.join(model_dir, "sk_pipe.pkl"), "rb"))
    out = os.path.join(HERE, "..", "results", "fig8_prediction.jsonl")
    ddir = data_dir(a.sf)
    ref = None
    if "duckdb_sklearn" in a.systems or "tqp" in a.systems:
        con = duckdb_load_tables(ddir, threads=a.cores)

        def run_duck():
            df = con.execute(QUERY).df()
            return pipe.predict_proba(df[CAT + NUM])[:, 1]
        ref = run_duck()
        if "duckdb_sklearn" in a.systems:
            med, ts = timeit(run_duck)
            print(f"duckdb+sklearn cores={a.cores}: {med:.3f}s rows={len(ref)}", flush=True)
            append_result(out, dict(system="duckdb_sklearn", sf=a.sf, cores=a.cores, time=med, runs=ts))
    if "tqp" in a.systems:
        from tqp import TQP
        from tqp.ml import GBTClassifierModule, PipelineModule
        engine = TQP(ddir)
        q = engine.compile(QUERY)
        sc = pipe.named_steps["prep"].named_transformers_["num"]
        Xp = pipe.named_steps["prep"].transform(pd_sample(q))
        model = GBTClassifierModule(pipe.named_steps["gbt"], Xp)
        ml = PipelineModule(CATS, sc.mean_, sc.scale_, model)
        names = q.names

        def run_tqp():
            with torch.no_grad():
                cols = q.run_tensors()  # relational part
                c = dict(zip(names, cols))
                return ml([c[n].data for n in CAT], [c[n].data for n in NUM])  # ML part
        got = run_tqp().numpy()
        assert len(got) == len(ref) and np.allclose(np.sort(got), np.sort(ref), atol=1e-9), "TQP != sklearn"
        med, ts = timeit(run_tqp)
        print(f"tqp cores={a.cores}: {med:.3f}s", flush=True)
        append_result(out, dict(system="tqp", sf=a.sf, cores=a.cores, time=med, runs=ts))
    if "spark_mllib" in a.systems:
        from tqp.frontend.spark import SparkFrontend
        fe = SparkFrontend(ddir, cores=a.cores, memory="64g",
                           extra_conf={"spark.sql.adaptive.enabled": "true"})
        for name in ["customer", "orders"]:
            df = fe.spark.table(name).cache()
            df.count()
            df.createOrReplaceTempView(name)
        m = train_mllib(fe.spark, model_dir)

        def run_spark():
            return m.transform(fe.spark.sql(QUERY)).select("probability").collect()
        med, ts = timeit(run_spark)
        print(f"spark+mllib cores={a.cores}: {med:.3f}s", flush=True)
        append_result(out, dict(system="spark_mllib", sf=a.sf, cores=a.cores, time=med, runs=ts))


def pd_sample(q):
    from tqp.columns import cols_to_pandas
    return cols_to_pandas(q.run_tensors(), q.names).head(16)[CAT + NUM]


if __name__ == "__main__":
    main()
