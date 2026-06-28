import traceback
import pandas as pd
import liq_filter_pipeline_day as lf

DATA_DIR = "/data/liquidation_task/data"
OUT_DIR = "/data/liquidation_task"

SYMBOLS = ["btcusdt", "ethusdt"]

TARGETS = [
    "pnl",
    "clipped",
    "downside",
    "classification",
    "tanh",
]

BASE_PARAMS = {
    "objective": "huber",
    "num_leaves": 31,
    "learning_rate": 0.03,
    "num_boost_round_per_chunk": 5,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "num_threads": -1,
    "verbosity": -1,
}

all_results = []

for symbol in SYMBOLS:
    name = f"{symbol}_heuristic_full"

    try:
        print(f"\n\n========== START {name} ==========", flush=True)

        fitted, reports, df = lf.run_experiment(
            DATA_DIR,
            name=name,
            use_ml=False,
            symbols=(symbol,),
            target_turnover_per_day=50_000_000,
            train_chunk_rows=8_000_000,
            eval_chunk_rows=8_000_000,
            max_chunks_per_day=None,
            verbose=True,
        )

        df.to_csv(f"{OUT_DIR}/{name}.csv", index=False)
        all_results.append(df)

    except Exception:
        print(f"ERROR in {name}", flush=True)
        traceback.print_exc()

    for target in TARGETS:
        name = f"{symbol}_ml_{target}_leaves31_full"

        try:
            print(f"\n\n========== START {name} ==========", flush=True)

            params = dict(BASE_PARAMS)
            if target == "classification":
                params.pop("objective", None)

            fitted, reports, df = lf.run_experiment(
                DATA_DIR,
                name=name,
                use_ml=True,
                symbols=(symbol,),
                target_type=target,
                target_turnover_per_day=50_000_000,
                train_chunk_rows=8_000_000,
                eval_chunk_rows=8_000_000,
                max_chunks_per_day=None,
                model_params=params,
                verbose=True,
            )

            df.to_csv(f"{OUT_DIR}/{name}.csv", index=False)
            all_results.append(df)

        except Exception:
            print(f"ERROR in {name}", flush=True)
            traceback.print_exc()

if all_results:
    final = pd.concat(all_results, ignore_index=True)
    final.to_csv(f"{OUT_DIR}/overnight_all_results.csv", index=False)

    print("\n\n========== FINAL ALL RESULTS ==========", flush=True)
    print(final.sort_values(["symbol", "tau", "score"], ascending=[True, True, False]), flush=True)
