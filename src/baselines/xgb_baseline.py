"""
XGBoost Baseline Experiment for MPCE-Net Comparison

네트워크 트래픽 분류에서 MPCE-Net과 XGBoost 성능 비교를 위한 baseline 코드
"""

import numpy as np
import pandas as pd
from pathlib import Path
import json
import time
import logging
from typing import Dict, Any, Tuple, Optional
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb

logger = logging.getLogger(__name__)


class XGBoostBaseline:
    """
    XGBoost baseline for network traffic classification.

    MPCE-Net과 동일한 데이터셋과 평가 메트릭을 사용하여 공정한 비교 제공.
    """

    def __init__(
        self, random_state: int = 42, n_jobs: int = -1, early_stopping_rounds: int = 50
    ):
        """
        Args:
            random_state: 재현성을 위한 랜덤 시드
            n_jobs: 병렬 처리 코어 수
            early_stopping_rounds: 조기 종료 라운드
        """
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.early_stopping_rounds = early_stopping_rounds

        # 모델과 메타데이터
        self.model = None
        self.label_encoder = LabelEncoder()
        self.feature_names = None
        self.class_names = None

        # 실험 결과
        self.training_history = {}
        self.feature_importance = None

    def load_mpce_data(
        self, data_path: str, trace_id: int = 0
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        MPCE-Net에서 사용한 동일한 데이터를 로드합니다.

        Args:
            data_path: 데이터 디렉토리 경로
            trace_id: 사용할 trace ID (0-4)

        Returns:
            X_train, X_test, y_train, y_test
        """
        logger.info(f"Loading MPCE data from trace {trace_id}")

        base_path = Path(data_path)
        trace_dir = base_path / f"trace_{trace_id}"

        # 데이터 로드
        X_train = pd.read_csv(trace_dir / "X_train.csv").values
        X_test = pd.read_csv(trace_dir / "X_test.csv").values
        y_train = np.load(trace_dir / "y_train.npy")
        y_test = np.load(trace_dir / "y_test.npy")

        # 메타데이터 로드
        with open(trace_dir / "trace_info.json", "r") as f:
            trace_info = json.load(f)

        # 특징명 로드 (가능한 경우)
        metadata_path = base_path / "dataset_metadata.json"
        if metadata_path.exists():
            with open(metadata_path, "r") as f:
                metadata = json.load(f)
            self.feature_names = metadata["dataset_info"]["feature_names"]
            self.class_names = metadata["dataset_info"]["class_names"]

        logger.info(f"Data loaded: Train={X_train.shape}, Test={X_test.shape}")
        logger.info(f"Classes: {len(np.unique(y_train))}, Features: {X_train.shape[1]}")

        return X_train, X_test, y_train, y_test

    def get_default_params(self) -> Dict[str, Any]:
        """XGBoost 기본 하이퍼파라미터 반환"""
        return {
            "objective": "multi:softprob",
            "eval_metric": "mlogloss",
            "random_state": self.random_state,
            "n_jobs": self.n_jobs,
            # 기본 파라미터
            "n_estimators": 1000,
            "max_depth": 6,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            # 정규화
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            # 기타
            "verbosity": 1,
            "tree_method": "hist",
        }

    def get_tuning_grid(self) -> Dict[str, list]:
        """하이퍼파라미터 튜닝을 위한 그리드 반환"""
        return {
            "n_estimators": [500, 1000, 1500],
            "max_depth": [4, 6, 8, 10],
            "learning_rate": [0.05, 0.1, 0.2],
            "subsample": [0.7, 0.8, 0.9],
            "colsample_bytree": [0.7, 0.8, 0.9],
            "reg_alpha": [0, 0.1, 0.5],
            "reg_lambda": [0.5, 1.0, 2.0],
        }

    def train_with_validation(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        params: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        검증 세트를 사용한 학습 (조기 종료 포함)

        Args:
            X_train: 훈련 특징
            y_train: 훈련 라벨
            X_val: 검증 특징
            y_val: 검증 라벨
            params: 하이퍼파라미터 (None이면 기본값 사용)
        """
        if params is None:
            params = self.get_default_params()

        logger.info("Training XGBoost with validation")

        # XGBoost 데이터 형식으로 변환
        dtrain = xgb.DMatrix(X_train, label=y_train)
        dval = xgb.DMatrix(X_val, label=y_val)

        # 평가 리스트
        eval_list = [(dtrain, "train"), (dval, "eval")]

        # 학습 시작
        start_time = time.time()

        evals_result = {}
        self.model = xgb.train(
            params,
            dtrain,
            num_boost_round=params.get("n_estimators", 1000),
            evals=eval_list,
            early_stopping_rounds=self.early_stopping_rounds,
            evals_result=evals_result,
            verbose_eval=100,
        )

        training_time = time.time() - start_time

        # 훈련 기록 저장
        self.training_history = {
            "training_time": training_time,
            "best_iteration": self.model.best_iteration,
            "best_score": self.model.best_score,
            "evals_result": evals_result,
            "params": params,
        }

        logger.info(f"Training completed in {training_time:.2f}s")
        logger.info(f"Best iteration: {self.model.best_iteration}")
        logger.info(f"Best validation score: {self.model.best_score:.4f}")

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        예측 수행

        Args:
            X: 입력 특징

        Returns:
            predictions, probabilities
        """
        if self.model is None:
            raise ValueError("Model not trained yet")

        dtest = xgb.DMatrix(X)

        # 확률 예측
        probabilities = self.model.predict(dtest)

        # 클래스 예측
        predictions = np.argmax(probabilities, axis=1)

        return predictions, probabilities

    def evaluate(
        self, X_test: np.ndarray, y_test: np.ndarray, detailed: bool = True
    ) -> Dict[str, Any]:
        """
        모델 평가

        Args:
            X_test: 테스트 특징
            y_test: 테스트 라벨
            detailed: 상세 평가 여부

        Returns:
            평가 결과 딕셔너리
        """
        logger.info("Evaluating XGBoost model")

        # 예측 수행
        start_time = time.time()
        y_pred, y_proba = self.predict(X_test)
        inference_time = time.time() - start_time

        # 기본 메트릭
        accuracy = accuracy_score(y_test, y_pred)
        f1_macro = f1_score(y_test, y_pred, average="macro")
        f1_weighted = f1_score(y_test, y_pred, average="weighted")

        # 결과 딕셔너리
        results = {
            "classification_metrics": {
                "accuracy": float(accuracy),
                "f1_macro": float(f1_macro),
                "f1_weighted": float(f1_weighted),
                "confidence": float(np.mean(np.max(y_proba, axis=1))),
            },
            "performance_metrics": {
                "inference_time": inference_time,
                "throughput_samples_per_sec": len(X_test) / inference_time,
                "mean_inference_time_per_sample": inference_time / len(X_test),
            },
            "model_info": {
                "model_type": "xgboost",
                "num_features": X_test.shape[1],
                "num_classes": len(np.unique(y_test)),
                "num_trees": self.model.best_iteration,
                "training_time": self.training_history.get("training_time", 0),
            },
        }

        if detailed:
            # 클래스별 정확도
            for class_idx in np.unique(y_test):
                class_mask = y_test == class_idx
                if np.sum(class_mask) > 0:
                    class_acc = accuracy_score(y_test[class_mask], y_pred[class_mask])
                    results["classification_metrics"][f"class_{class_idx}_accuracy"] = (
                        float(class_acc)
                    )

            # 분류 리포트
            if self.class_names:
                target_names = self.class_names
            else:
                target_names = [f"Class_{i}" for i in range(len(np.unique(y_test)))]

            class_report = classification_report(
                y_test, y_pred, target_names=target_names, output_dict=True
            )
            results["classification_report"] = class_report

            # 혼동 행렬
            conf_matrix = confusion_matrix(y_test, y_pred)
            results["confusion_matrix"] = conf_matrix.tolist()

        logger.info(f"Evaluation completed: Accuracy={accuracy:.4f}, F1={f1_macro:.4f}")

        return results

    def get_feature_importance(self, importance_type: str = "gain") -> Dict[str, float]:
        """
        특징 중요도 반환

        Args:
            importance_type: 중요도 타입 ('weight', 'gain', 'cover')

        Returns:
            특징명: 중요도 딕셔너리
        """
        if self.model is None:
            raise ValueError("Model not trained yet")

        # XGBoost 특징 중요도
        importance_scores = self.model.get_score(importance_type=importance_type)

        # 특징명 매핑
        if self.feature_names:
            feature_importance = {}
            for i, feature_name in enumerate(self.feature_names):
                feature_key = f"f{i}"
                if feature_key in importance_scores:
                    feature_importance[feature_name] = importance_scores[feature_key]
                else:
                    feature_importance[feature_name] = 0.0
        else:
            feature_importance = importance_scores

        # 정규화
        total_importance = sum(feature_importance.values())
        if total_importance > 0:
            feature_importance = {
                k: v / total_importance for k, v in feature_importance.items()
            }

        return feature_importance

    def run_hyperparameter_tuning(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        cv_folds: int = 3,
        n_iter: int = 20,
    ) -> Dict[str, Any]:
        """
        하이퍼파라미터 튜닝 수행

        Args:
            X_train: 훈련 특징
            y_train: 훈련 라벨
            cv_folds: 교차 검증 폴드 수
            n_iter: 탐색할 조합 수

        Returns:
            최적 파라미터와 점수
        """
        logger.info(f"Starting hyperparameter tuning with {cv_folds}-fold CV")

        # 베이스 모델
        xgb_model = xgb.XGBClassifier(
            objective="multi:softprob",
            eval_metric="mlogloss",
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )

        # 그리드 정의
        param_grid = self.get_tuning_grid()

        # 랜덤 서치 (그리드가 너무 클 경우)
        from sklearn.model_selection import RandomizedSearchCV

        search = RandomizedSearchCV(
            xgb_model,
            param_grid,
            n_iter=n_iter,
            cv=StratifiedKFold(
                n_splits=cv_folds, shuffle=True, random_state=self.random_state
            ),
            scoring="accuracy",
            n_jobs=self.n_jobs,
            verbose=1,
            random_state=self.random_state,
        )

        # 튜닝 실행
        search.fit(X_train, y_train)

        logger.info(f"Best CV score: {search.best_score_:.4f}")
        logger.info(f"Best parameters: {search.best_params_}")

        return {
            "best_params": search.best_params_,
            "best_score": search.best_score_,
            "cv_results": search.cv_results_,
        }

    def save_results(self, results: Dict[str, Any], output_path: str) -> None:
        """결과 저장"""
        output_dir = Path(output_path)
        output_dir.mkdir(parents=True, exist_ok=True)

        # 결과 저장
        with open(output_dir / "xgboost_results.json", "w") as f:
            json.dump(results, f, indent=2, default=str)

        # 특징 중요도 저장
        if self.model:
            feature_importance = self.get_feature_importance()
            with open(output_dir / "feature_importance.json", "w") as f:
                json.dump(feature_importance, f, indent=2)

        # 모델 저장
        if self.model:
            self.model.save_model(str(output_dir / "xgboost_model.json"))

        logger.info(f"Results saved to {output_path}")


def main():
    """XGBoost baseline 실행 예시"""
    import argparse

    parser = argparse.ArgumentParser(
        description="XGBoost Baseline for MPCE-Net Comparison"
    )
    parser.add_argument("--data_path", default="data/datasets/cicids2017/processed")
    parser.add_argument("--trace_id", type=int, default=0)
    parser.add_argument("--output_dir", default="outputs/baseline_results/xgboost")
    parser.add_argument("--tune_hyperparams", action="store_true")
    parser.add_argument("--cv_folds", type=int, default=3)

    args = parser.parse_args()

    # 로깅 설정
    logging.basicConfig(level=logging.INFO)

    # XGBoost 실험 실행
    baseline = XGBoostBaseline()

    # 데이터 로드
    X_train, X_test, y_train, y_test = baseline.load_mpce_data(
        args.data_path, args.trace_id
    )

    # 하이퍼파라미터 튜닝 (선택적)
    if args.tune_hyperparams:
        logger.info("Running hyperparameter tuning...")
        tuning_results = baseline.run_hyperparameter_tuning(
            X_train, y_train, args.cv_folds
        )
        best_params = tuning_results["best_params"]
    else:
        best_params = baseline.get_default_params()

    # 훈련/검증 분할
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )

    # 모델 훈련
    baseline.train_with_validation(X_tr, y_tr, X_val, y_val, best_params)

    # 평가
    results = baseline.evaluate(X_test, y_test, detailed=True)

    # 결과 저장
    baseline.save_results(results, args.output_dir)

    # 결과 출력
    print("\n" + "=" * 50)
    print("XGBoost Baseline Results")
    print("=" * 50)
    print(f"Accuracy: {results['classification_metrics']['accuracy']:.4f}")
    print(f"F1-Score (macro): {results['classification_metrics']['f1_macro']:.4f}")
    print(f"Training time: {results['model_info']['training_time']:.2f}s")
    print(f"Inference time: {results['performance_metrics']['inference_time']:.4f}s")


if __name__ == "__main__":
    main()
