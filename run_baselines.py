#!/usr/bin/env python3
"""
Parallel Baseline Runner for MPCE-Net

모든 GBDT 계열 모델을 병렬로 실행하여 빠른 비교 실험 수행
"""

import os
import sys
from pathlib import Path
import json
import time
import logging
import argparse
from typing import Dict, Any, List, Tuple
import pandas as pd
import numpy as np
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from multiprocessing import cpu_count
import warnings

warnings.filterwarnings("ignore")

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def load_data(
    data_path: str, trace_id: int = 0
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """데이터 로드 (각 프로세스에서 독립적으로 실행)"""
    base_path = Path(data_path)
    trace_dir = base_path / f"trace_{trace_id}"

    X_train = pd.read_csv(trace_dir / "X_train.csv").values
    X_test = pd.read_csv(trace_dir / "X_test.csv").values
    y_train = np.load(trace_dir / "y_train.npy")
    y_test = np.load(trace_dir / "y_test.npy")

    return X_train, X_test, y_train, y_test


def run_sklearn_gbdt(data_path: str, trace_id: int, output_dir: str) -> Dict[str, Any]:
    """Scikit-learn GBDT 실행"""
    try:
        from sklearn.ensemble import GradientBoostingClassifier
        from sklearn.metrics import accuracy_score, f1_score

        logger.info("Running Scikit-learn GBDT")
        X_train, X_test, y_train, y_test = load_data(data_path, trace_id)

        # 모델 설정 및 훈련
        start_time = time.time()
        model = GradientBoostingClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
            validation_fraction=0.1,
            n_iter_no_change=10,
        )

        train_start = time.time()
        model.fit(X_train, y_train)
        training_time = time.time() - train_start

        # 예측 및 평가
        inference_start = time.time()
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)
        inference_time = time.time() - inference_start

        accuracy = accuracy_score(y_test, y_pred)
        f1_macro = f1_score(y_test, y_pred, average="macro")
        confidence = np.mean(np.max(y_proba, axis=1))

        results = {
            "model_type": "sklearn_gbdt",
            "accuracy": float(accuracy),
            "f1_macro": float(f1_macro),
            "confidence": float(confidence),
            "training_time": training_time,
            "inference_time": inference_time,
            "throughput": len(X_test) / inference_time,
            "num_features": X_train.shape[1],
            "num_classes": len(np.unique(y_train)),
            "n_estimators": model.n_estimators_,
            "feature_importance": model.feature_importances_.tolist(),
        }

        # 결과 저장
        os.makedirs(output_dir, exist_ok=True)
        with open(f"{output_dir}/sklearn_gbdt_results.json", "w") as f:
            json.dump(results, f, indent=2)

        logger.info(
            f"GBDT completed - Accuracy: {accuracy:.4f}, Time: {training_time:.2f}s"
        )
        return results

    except Exception as e:
        logger.error(f"GBDT failed: {e}")
        return {"model_type": "sklearn_gbdt", "error": str(e)}


def run_xgboost(data_path: str, trace_id: int, output_dir: str) -> Dict[str, Any]:
    """XGBoost 실행"""
    try:
        import xgboost as xgb
        from sklearn.metrics import accuracy_score, f1_score

        logger.info("Running XGBoost")
        X_train, X_test, y_train, y_test = load_data(data_path, trace_id)

        # 데이터 준비
        dtrain = xgb.DMatrix(X_train, label=y_train)
        dtest = xgb.DMatrix(X_test, label=y_test)

        # 파라미터 설정
        params = {
            "objective": "multi:softprob",
            "num_class": len(np.unique(y_train)),
            "eval_metric": "mlogloss",
            "max_depth": 6,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "random_state": 42,
            "verbosity": 0,
        }

        # 훈련
        train_start = time.time()
        model = xgb.train(
            params,
            dtrain,
            num_boost_round=500,
            evals=[(dtrain, "train"), (dtest, "eval")],
            early_stopping_rounds=20,
            verbose_eval=False,
        )
        training_time = time.time() - train_start

        # 예측
        inference_start = time.time()
        y_proba = model.predict(dtest)
        y_pred = np.argmax(y_proba, axis=1)
        inference_time = time.time() - inference_start

        accuracy = accuracy_score(y_test, y_pred)
        f1_macro = f1_score(y_test, y_pred, average="macro")
        confidence = np.mean(np.max(y_proba, axis=1))

        results = {
            "model_type": "xgboost",
            "accuracy": float(accuracy),
            "f1_macro": float(f1_macro),
            "confidence": float(confidence),
            "training_time": training_time,
            "inference_time": inference_time,
            "throughput": len(X_test) / inference_time,
            "num_features": X_train.shape[1],
            "num_classes": len(np.unique(y_train)),
            "best_iteration": model.best_iteration,
            "best_score": model.best_score,
            "feature_importance": list(
                model.get_score(importance_type="gain").values()
            ),
        }

        # 결과 저장
        os.makedirs(output_dir, exist_ok=True)
        with open(f"{output_dir}/xgboost_results.json", "w") as f:
            json.dump(results, f, indent=2)

        logger.info(
            f"XGBoost completed - Accuracy: {accuracy:.4f}, Time: {training_time:.2f}s"
        )
        return results

    except ImportError:
        logger.warning("XGBoost not available, skipping")
        return {"model_type": "xgboost", "error": "XGBoost not installed"}
    except Exception as e:
        logger.error(f"XGBoost failed: {e}")
        return {"model_type": "xgboost", "error": str(e)}


def run_lightgbm(data_path: str, trace_id: int, output_dir: str) -> Dict[str, Any]:
    """LightGBM 실행"""
    try:
        import lightgbm as lgb
        from sklearn.metrics import accuracy_score, f1_score
        from sklearn.model_selection import train_test_split

        logger.info("Running LightGBM")
        X_train, X_test, y_train, y_test = load_data(data_path, trace_id)

        # 훈련 데이터를 train/validation으로 분할
        X_tr, X_val, y_tr, y_val = train_test_split(
            X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
        )

        # 데이터 준비
        train_data = lgb.Dataset(X_tr, label=y_tr)
        valid_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

        # 파라미터 설정
        params = {
            "objective": "multiclass",
            "num_class": len(np.unique(y_train)),
            "metric": "multi_logloss",
            "max_depth": 6,
            "learning_rate": 0.1,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 5,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "verbose": -1,
            "random_state": 42,
        }

        # 훈련 (검증 데이터와 함께)
        train_start = time.time()
        model = lgb.train(
            params,
            train_data,
            valid_sets=[train_data, valid_data],
            valid_names=["train", "valid"],
            num_boost_round=500,
            callbacks=[
                lgb.early_stopping(stopping_rounds=20),
                lgb.log_evaluation(period=0),
            ],
        )
        training_time = time.time() - train_start

        # 예측
        inference_start = time.time()
        y_proba = model.predict(X_test)
        y_pred = np.argmax(y_proba, axis=1)
        inference_time = time.time() - inference_start

        accuracy = accuracy_score(y_test, y_pred)
        f1_macro = f1_score(y_test, y_pred, average="macro")
        confidence = np.mean(np.max(y_proba, axis=1))

        results = {
            "model_type": "lightgbm",
            "accuracy": float(accuracy),
            "f1_macro": float(f1_macro),
            "confidence": float(confidence),
            "training_time": training_time,
            "inference_time": inference_time,
            "throughput": len(X_test) / inference_time,
            "num_features": X_train.shape[1],
            "num_classes": len(np.unique(y_train)),
            "num_trees": model.num_trees(),
            "feature_importance": model.feature_importance().tolist(),
        }

        # 결과 저장
        os.makedirs(output_dir, exist_ok=True)
        with open(f"{output_dir}/lightgbm_results.json", "w") as f:
            json.dump(results, f, indent=2)

        logger.info(
            f"LightGBM completed - Accuracy: {accuracy:.4f}, Time: {training_time:.2f}s"
        )
        return results

    except ImportError:
        logger.warning("LightGBM not available, skipping")
        return {"model_type": "lightgbm", "error": "LightGBM not installed"}
    except Exception as e:
        logger.error(f"LightGBM failed: {e}")
        return {"model_type": "lightgbm", "error": str(e)}


def run_catboost(data_path: str, trace_id: int, output_dir: str) -> Dict[str, Any]:
    """CatBoost 실행"""
    try:
        from catboost import CatBoostClassifier
        from sklearn.metrics import accuracy_score, f1_score

        logger.info("Running CatBoost")
        X_train, X_test, y_train, y_test = load_data(data_path, trace_id)

        # 모델 설정
        model = CatBoostClassifier(
            iterations=500,
            depth=6,
            learning_rate=0.1,
            l2_leaf_reg=3.0,
            random_state=42,
            verbose=False,
            early_stopping_rounds=20,
        )

        # 훈련
        train_start = time.time()
        model.fit(X_train, y_train, eval_set=(X_test, y_test), use_best_model=True)
        training_time = time.time() - train_start

        # 예측
        inference_start = time.time()
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)
        inference_time = time.time() - inference_start

        accuracy = accuracy_score(y_test, y_pred)
        f1_macro = f1_score(y_test, y_pred, average="macro")
        confidence = np.mean(np.max(y_proba, axis=1))

        results = {
            "model_type": "catboost",
            "accuracy": float(accuracy),
            "f1_macro": float(f1_macro),
            "confidence": float(confidence),
            "training_time": training_time,
            "inference_time": inference_time,
            "throughput": len(X_test) / inference_time,
            "num_features": X_train.shape[1],
            "num_classes": len(np.unique(y_train)),
            "tree_count": model.tree_count_,
            "feature_importance": model.feature_importances_.tolist(),
        }

        # 결과 저장
        os.makedirs(output_dir, exist_ok=True)
        with open(f"{output_dir}/catboost_results.json", "w") as f:
            json.dump(results, f, indent=2)

        logger.info(
            f"CatBoost completed - Accuracy: {accuracy:.4f}, Time: {training_time:.2f}s"
        )
        return results

    except ImportError:
        logger.warning("CatBoost not available, skipping")
        return {"model_type": "catboost", "error": "CatBoost not installed"}
    except Exception as e:
        logger.error(f"CatBoost failed: {e}")
        return {"model_type": "catboost", "error": str(e)}


class ParallelBaselineRunner:
    """병렬 Baseline 실행기"""

    def __init__(self, max_workers: int = None):
        self.max_workers = max_workers or min(4, cpu_count())
        logger.info(f"Using {self.max_workers} parallel workers")

    def run_all_parallel(
        self,
        data_path: str,
        trace_id: int,
        output_dir: str,
        mpce_results_path: str = None,
    ) -> Dict[str, Any]:
        """모든 baseline을 병렬로 실행"""

        logger.info("Starting parallel baseline execution")
        start_time = time.time()

        # 실행할 모델들과 함수 매핑
        models = {
            "sklearn_gbdt": run_sklearn_gbdt,
            "xgboost": run_xgboost,
            "lightgbm": run_lightgbm,
            "catboost": run_catboost,
        }

        # 출력 디렉토리 생성
        os.makedirs(output_dir, exist_ok=True)

        # 병렬 실행
        all_results = {}
        completed_count = 0

        with ProcessPoolExecutor(max_workers=self.max_workers) as executor:
            # 모든 작업 제출
            future_to_model = {
                executor.submit(func, data_path, trace_id, output_dir): model_name
                for model_name, func in models.items()
            }

            # 결과 수집
            for future in as_completed(future_to_model):
                model_name = future_to_model[future]
                completed_count += 1

                try:
                    result = future.result()
                    all_results[model_name] = result

                    if "error" not in result:
                        logger.info(
                            f"✅ {model_name} completed ({completed_count}/{len(models)}) - "
                            f"Accuracy: {result.get('accuracy', 0):.4f}"
                        )
                    else:
                        logger.warning(f"❌ {model_name} failed: {result['error']}")

                except Exception as e:
                    logger.error(f"❌ {model_name} crashed: {e}")
                    all_results[model_name] = {
                        "model_type": model_name,
                        "error": str(e),
                    }

        total_time = time.time() - start_time
        logger.info(f"All baselines completed in {total_time:.2f} seconds")

        # MPCE 결과 추가 (순차 실행)
        if mpce_results_path and Path(mpce_results_path).exists():
            logger.info("Loading MPCE-Net results")
            mpce_results = self.load_mpce_results(mpce_results_path)
            all_results["mpce_net"] = mpce_results

        # 종합 분석 및 저장
        self.save_comprehensive_results(all_results, output_dir, total_time)

        return all_results

    def load_mpce_results(self, mpce_results_path: str) -> Dict[str, Any]:
        """MPCE 결과 로드"""
        with open(mpce_results_path, "r") as f:
            mpce_data = json.load(f)

        return {
            "model_type": "mpce_net",
            "accuracy": mpce_data["classification_metrics"]["accuracy"],
            "f1_macro": mpce_data["classification_metrics"]["f1_macro"],
            "confidence": mpce_data["classification_metrics"]["confidence"],
            "training_time": mpce_data.get("training_time", 0),
            "inference_time": mpce_data["performance_metrics"]["total_evaluation_time"],
            "throughput": mpce_data["performance_metrics"][
                "throughput_samples_per_sec"
            ],
            "num_features": len(
                mpce_data["explanation_metrics"]["feature_importance_scores"]
            ),
            "num_classes": len(
                set(
                    [
                        int(k.split("_")[1])
                        for k in mpce_data["classification_metrics"].keys()
                        if k.startswith("class_")
                    ]
                )
            ),
            # MPCE 고유 메트릭
            "mean_hit_time": mpce_data["mpce_metrics"]["mean_hit_time"],
            "hit_rate": mpce_data["mpce_metrics"]["hit_rate"],
            "mean_coalition_size": mpce_data["mpce_metrics"]["mean_coalition_size"],
            "sufficiency_pass_rate": mpce_data["verification_results"][
                "sufficiency_pass_rate"
            ],
            "necessity_drop_rate": mpce_data["verification_results"][
                "necessity_drop_rate"
            ],
        }

    def save_comprehensive_results(
        self, all_results: Dict[str, Any], output_dir: str, total_time: float
    ):
        """종합 결과 저장 및 분석"""
        logger.info("Generating comprehensive analysis")

        # 성공한 모델만 필터링
        valid_results = {k: v for k, v in all_results.items() if "error" not in v}

        # 순위 분석
        rankings = self.generate_rankings(valid_results)

        # 비교 테이블 생성
        comparison_table = self.create_comparison_table(valid_results)

        # 종합 리포트
        comprehensive_report = {
            "execution_info": {
                "total_execution_time": total_time,
                "models_attempted": len(all_results),
                "models_successful": len(valid_results),
                "parallel_workers": self.max_workers,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            "results": all_results,
            "rankings": rankings,
            "comparison_table": comparison_table,
            "summary": {
                "best_accuracy": (
                    max(valid_results.items(), key=lambda x: x[1].get("accuracy", 0))[0]
                    if valid_results
                    else None
                ),
                "best_f1": (
                    max(valid_results.items(), key=lambda x: x[1].get("f1_macro", 0))[0]
                    if valid_results
                    else None
                ),
                "fastest_training": (
                    min(
                        valid_results.items(),
                        key=lambda x: x[1].get("training_time", float("inf")),
                    )[0]
                    if valid_results
                    else None
                ),
                "fastest_inference": (
                    min(
                        valid_results.items(),
                        key=lambda x: x[1].get("inference_time", float("inf")),
                    )[0]
                    if valid_results
                    else None
                ),
            },
        }

        # JSON 저장
        with open(f"{output_dir}/comprehensive_results.json", "w") as f:
            json.dump(comprehensive_report, f, indent=2, default=str)

        # CSV 테이블 저장
        pd.DataFrame(comparison_table).to_csv(
            f"{output_dir}/comparison_table.csv", index=False
        )

        # 마크다운 리포트 생성
        self.generate_markdown_report(
            comprehensive_report, f"{output_dir}/comparison_report.md"
        )

        logger.info(f"Comprehensive results saved to {output_dir}")

    def generate_rankings(self, results: Dict[str, Dict]) -> Dict[str, List]:
        """메트릭별 순위 생성"""
        metrics = ["accuracy", "f1_macro", "training_time", "inference_time"]
        rankings = {}

        for metric in metrics:
            values = {name: res.get(metric, 0) for name, res in results.items()}
            # 시간은 낮을수록 좋음
            reverse = metric not in ["training_time", "inference_time"]
            sorted_models = sorted(values.items(), key=lambda x: x[1], reverse=reverse)
            rankings[metric] = [(model, value) for model, value in sorted_models]

        return rankings

    def create_comparison_table(self, results: Dict[str, Dict]) -> List[Dict]:
        """비교 테이블 생성"""
        table = []
        for model_name, result in results.items():
            row = {
                "Model": model_name,
                "Accuracy": f"{result.get('accuracy', 0):.4f}",
                "F1-Macro": f"{result.get('f1_macro', 0):.4f}",
                "Confidence": f"{result.get('confidence', 0):.4f}",
                "Train Time (s)": f"{result.get('training_time', 0):.2f}",
                "Inference Time (s)": f"{result.get('inference_time', 0):.4f}",
                "Throughput (samples/s)": f"{result.get('throughput', 0):.1f}",
            }

            # MPCE 고유 메트릭
            if "mean_hit_time" in result:
                row["Hit-time"] = f"{result['mean_hit_time']:.2f}"
                row["Hit Rate"] = f"{result['hit_rate']:.3f}"
                row["Coalition Size"] = f"{result['mean_coalition_size']:.1f}"

            table.append(row)

        return table

    def generate_markdown_report(self, report: Dict, output_path: str):
        """마크다운 리포트 생성"""
        md_content = f"""# MPCE-Net vs GBDT Baselines Comparison

## Execution Summary
- **Total Time**: {report['execution_info']['total_execution_time']:.2f} seconds
- **Models Tested**: {report['execution_info']['models_successful']}/{report['execution_info']['models_attempted']} successful
- **Parallel Workers**: {report['execution_info']['parallel_workers']}
- **Timestamp**: {report['execution_info']['timestamp']}

## Performance Rankings

### Best Accuracy
**{report['summary']['best_accuracy']}** - {report['results'][report['summary']['best_accuracy']]['accuracy']:.4f}

### Best F1-Score  
**{report['summary']['best_f1']}** - {report['results'][report['summary']['best_f1']]['f1_macro']:.4f}

### Fastest Training
**{report['summary']['fastest_training']}** - {report['results'][report['summary']['fastest_training']]['training_time']:.2f}s

### Fastest Inference
**{report['summary']['fastest_inference']}** - {report['results'][report['summary']['fastest_inference']]['inference_time']:.4f}s

## Detailed Comparison Table

"""
        # 테이블 추가
        df = pd.DataFrame(report["comparison_table"])
        md_content += df.to_markdown(index=False)

        with open(output_path, "w") as f:
            f.write(md_content)


def main():
    parser = argparse.ArgumentParser(description="Parallel GBDT Baseline Runner")
    parser.add_argument("--data_path", default="data/datasets/cicids2017/processed")
    parser.add_argument("--trace_id", type=int, default=0)
    parser.add_argument("--output_dir", default="outputs/baseline_results")
    parser.add_argument("--mpce_results", help="Path to MPCE results JSON")
    parser.add_argument("--max_workers", type=int, help="Max parallel workers")

    args = parser.parse_args()

    # 병렬 실행기 생성
    runner = ParallelBaselineRunner(max_workers=args.max_workers)

    # 모든 baseline 병렬 실행
    logger.info("🚀 Starting parallel baseline comparison")
    results = runner.run_all_parallel(
        args.data_path, args.trace_id, args.output_dir, args.mpce_results
    )

    # 결과 요약 출력
    print("\n" + "=" * 80)
    print("🎯 PARALLEL BASELINE COMPARISON COMPLETED")
    print("=" * 80)

    valid_results = {k: v for k, v in results.items() if "error" not in v}
    for model, result in valid_results.items():
        print(
            f"{model:15s} - Accuracy: {result.get('accuracy', 0):.4f}, "
            f"F1: {result.get('f1_macro', 0):.4f}, "
            f"Train: {result.get('training_time', 0):.1f}s"
        )

    print(f"\n📁 Results saved to: {args.output_dir}")
    print(f"📊 View detailed comparison: {args.output_dir}/comparison_report.md")


if __name__ == "__main__":
    main()
