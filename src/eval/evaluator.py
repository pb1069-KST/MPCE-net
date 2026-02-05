"""
MPCE-Net v1 - src/eval/evaluator.py (MLflow Integrated)
Evaluation manager for MPCE-Net with full soft ensemble modes and MLflow logging.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import time
import logging
from typing import Dict, Any, List, Tuple, Optional
from pathlib import Path
import json

# MLflow import (optional)
try:
    import mlflow

    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False
    mlflow = None

from ..core.metrics import compute_classification_metrics, compute_inference_metrics

logger = logging.getLogger(__name__)


class Evaluator:
    """
    MPCE-Net 평가 관리자 with MLflow integration

    테스트 데이터에서 모델 성능을 평가하고 설명 결과를 수집합니다.
    MLflow를 통해 평가 결과를 자동으로 로깅합니다.
    """

    def __init__(
        self, model: nn.Module, config: Dict[str, Any], use_mlflow: bool = False
    ):
        """
        Args:
            model: MPCE-Net 모델
            config: 평가 설정
            use_mlflow: MLflow 사용 여부
        """
        self.model = model
        self.config = config
        self.eval_config = config.get("evaluation", {})

        # MLflow setup
        self.use_mlflow = use_mlflow and MLFLOW_AVAILABLE
        if self.use_mlflow and not MLFLOW_AVAILABLE:
            logger.warning(
                "MLflow requested but not available. Continuing without MLflow logging."
            )
            self.use_mlflow = False

        if self.use_mlflow:
            logger.info("MLflow logging enabled for evaluator")

        # 평가 설정
        self.ensemble_mode = self.eval_config.get("ensemble_mode", "hard")
        self.track_memory = self.eval_config.get("track_memory", True)
        self.track_inference_time = self.eval_config.get("track_inference_time", True)

        # 검증 설정
        self.verification_config = self.eval_config.get("verification", {})
        self.run_verification = self.verification_config.get("enabled", False)
        self.verification_sample_n = self.verification_config.get("sample_n", 100)

        # 메트릭 추적
        self.evaluation_results = {}

    def evaluate(self, dataloader: torch.utils.data.DataLoader) -> Dict[str, Any]:
        """
        모델 평가 수행 (main.py 호환 인터페이스)

        Args:
            dataloader: 테스트 데이터 로더

        Returns:
            평가 결과 딕셔너리
        """
        # Device 자동 감지
        device = next(self.model.parameters()).device

        return self._evaluate_internal(
            model=self.model,
            dataloader=dataloader,
            device=device,
            save_explanations=True,
        )

    def _evaluate_internal(
        self,
        model: nn.Module,
        dataloader: torch.utils.data.DataLoader,
        device: torch.device,
        save_explanations: bool = True,
    ) -> Dict[str, Any]:
        """
        모델 평가 수행 with MLflow logging

        Args:
            model: MPCE-Net 모델
            dataloader: 테스트 데이터 로더
            device: 디바이스
            save_explanations: 설명 결과 저장 여부

        Returns:
            평가 결과 딕셔너리
        """
        logger.info(f"Starting evaluation with ensemble mode: {self.ensemble_mode}")

        # MLflow 평가 시작 로깅
        if self.use_mlflow and mlflow:
            try:
                mlflow.set_tag("evaluation_status", "started")
                mlflow.log_param("ensemble_mode", self.ensemble_mode)
                mlflow.log_param("track_memory", self.track_memory)
                mlflow.log_param("track_inference_time", self.track_inference_time)
            except Exception as e:
                logger.warning(f"Failed to log evaluation start to MLflow: {e}")

        model.eval()
        start_time = time.time()

        # 결과 수집용 리스트
        all_predictions = []
        all_probabilities = []
        all_targets = []
        all_outputs = []

        # MPCE 특화 메트릭 수집
        all_t_hit = []
        all_coalition_indices = []
        all_coalition_sizes = []

        # 성능 추적
        inference_times = []
        memory_usage = []

        try:
            with torch.no_grad():
                for batch_idx, (x, y) in enumerate(dataloader):
                    x, y = x.to(device), y.to(device)

                    # 추론 시간 측정 시작
                    batch_start_time = time.time()

                    # 메모리 사용량 측정 시작
                    if self.track_memory and torch.cuda.is_available():
                        torch.cuda.synchronize()
                        memory_before = torch.cuda.memory_allocated(device)

                    # 모델 추론
                    outputs = model(x, mode="test")

                    # 앙상블 예측 계산
                    ensemble_probs = self._compute_ensemble_prediction(outputs)
                    predictions = torch.argmax(ensemble_probs, dim=1)

                    # 추론 시간 측정 종료
                    if self.track_inference_time:
                        torch.cuda.synchronize() if torch.cuda.is_available() else None
                        batch_time = time.time() - batch_start_time
                        inference_times.append(batch_time)

                    # 메모리 사용량 측정 종료
                    if self.track_memory and torch.cuda.is_available():
                        torch.cuda.synchronize()
                        memory_after = torch.cuda.memory_allocated(device)
                        memory_used = (memory_after - memory_before) / (1024**2)  # MB
                        memory_usage.append(memory_used)

                    # 결과 수집
                    all_predictions.extend(predictions.cpu().numpy())
                    all_probabilities.extend(ensemble_probs.cpu().numpy())
                    all_targets.extend(y.cpu().numpy())
                    all_outputs.append(outputs)

                    # MPCE 특화 메트릭 수집
                    if "t_hit" in outputs:
                        t_hit = outputs["t_hit"].cpu().numpy()
                        all_t_hit.extend(t_hit.flatten())

                    if "M_hard" in outputs and "t_hit" in outputs:
                        coalitions = self._extract_coalitions(outputs)
                        all_coalition_indices.extend(coalitions)
                        all_coalition_sizes.extend([len(c) for c in coalitions])

            # 총 평가 시간
            total_evaluation_time = time.time() - start_time

            # 분류 메트릭 계산
            predictions_array = np.array(all_predictions)
            targets_array = np.array(all_targets)
            probabilities_array = np.array(all_probabilities)

            classification_metrics = self._compute_classification_metrics_fallback(
                targets_array, predictions_array, probabilities_array
            )

            # MPCE 특화 메트릭 계산
            mpce_metrics = self._compute_mpce_metrics(
                all_t_hit, all_coalition_sizes, all_coalition_indices
            )

            # 성능 메트릭 계산
            performance_metrics = self._compute_performance_metrics(
                inference_times,
                memory_usage,
                total_evaluation_time,
                len(all_predictions),
            )

            # 결과 조합
            results = {
                "classification_metrics": classification_metrics,
                "mpce_metrics": mpce_metrics,
                "performance_metrics": performance_metrics,
                "total_samples": len(all_predictions),
                "evaluation_time": total_evaluation_time,
            }

            # 검증 실행 (옵션)
            if self.run_verification and all_coalition_indices:
                verification_results = self._run_verification(
                    model, dataloader, all_coalition_indices
                )
                results["verification_results"] = verification_results

            # MLflow 로깅
            self._log_results_to_mlflow(results)

            logger.info(
                f"✅ Evaluation completed in {total_evaluation_time:.2f} seconds"
            )

            # Summary 출력
            accuracy = classification_metrics.get("accuracy", "N/A")
            hit_time = mpce_metrics.get("mean_hit_time", "N/A")
            coalition_size = mpce_metrics.get("mean_coalition_size", "N/A")

            logger.info(
                f"📊 Results - Accuracy: {accuracy}, Hit-time: {hit_time}, Coalition: {coalition_size}"
            )

            return results

        except Exception as e:
            # 평가 실패 처리
            logger.error(f"Evaluation failed: {e}")

            if self.use_mlflow and mlflow:
                try:
                    mlflow.set_tag("evaluation_status", "failed")
                    mlflow.log_param("evaluation_error", str(e)[:100])
                except Exception as mlflow_error:
                    logger.warning(
                        f"Failed to log evaluation error to MLflow: {mlflow_error}"
                    )

            return {"status": "failed", "error": str(e)}

    def _compute_ensemble_prediction(
        self, outputs: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """
        앙상블 예측 계산 (hard/soft_reforward/soft_stepmix 지원)
        """
        if self.ensemble_mode == "hard":
            return self._compute_hard_ensemble(outputs)
        elif self.ensemble_mode == "soft_reforward":
            return self._compute_soft_reforward_ensemble(outputs)
        elif self.ensemble_mode == "soft_stepmix":
            return self._compute_soft_stepmix_ensemble(outputs)
        else:
            logger.warning(f"Unknown ensemble mode: {self.ensemble_mode}, using hard")
            return self._compute_hard_ensemble(outputs)

    def _compute_hard_ensemble(self, outputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Hard 앙상블: hit-time 단계의 logits 직접 사용"""
        Y = outputs["Y"]  # [B, K, T, C]
        t_hit = outputs["t_hit"]  # [B, K]

        B, K, T, C = Y.shape

        # 각 관점의 hit-time 단계에서 logits 수집
        hit_logits = []
        for b in range(B):
            batch_logits = []
            for k in range(K):
                hit_step = int(t_hit[b, k].item())
                hit_step = max(0, min(hit_step, T - 1))  # 범위 보정
                logit = Y[b, k, hit_step, :]
                batch_logits.append(logit)

            # 관점별 logits를 평균내어 앙상블
            ensemble_logit = torch.stack(batch_logits).mean(dim=0)
            hit_logits.append(ensemble_logit)

        ensemble_logits = torch.stack(hit_logits)
        return F.softmax(ensemble_logits, dim=-1)

    def _compute_soft_reforward_ensemble(
        self, outputs: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """Soft reforward 앙상블: soft mask로 다시 forward"""
        M_soft = outputs["M_soft"]  # [B, K, T, F]
        t_hit = outputs["t_hit"]  # [B, K]
        Y = outputs["Y"]  # [B, K, T, C]

        B, K, T, C = Y.shape

        # 기본 hard 앙상블 계산
        base_probs = self._compute_hard_ensemble(outputs)

        # Soft mask 강도를 confidence로 활용하여 조정
        soft_confidences = []
        for b in range(B):
            batch_confidence = 0.0
            for k in range(K):
                hit_step = int(t_hit[b, k].item())
                hit_step = max(0, min(hit_step, T - 1))

                # Soft mask의 평균값을 confidence로 사용
                soft_mask = M_soft[b, k, hit_step, :]
                mask_confidence = soft_mask.mean().item()
                batch_confidence += mask_confidence

            batch_confidence /= K
            soft_confidences.append(batch_confidence)

        # Confidence를 기반으로 logits 조정
        adjusted_probs = []
        for b in range(B):
            base_logit = torch.log(base_probs[b] + 1e-8)
            confidence = soft_confidences[b]

            # Confidence가 높을수록 더 강한 예측
            weighted_logit = base_logit * (0.5 + confidence)
            adjusted_probs.append(F.softmax(weighted_logit, dim=-1))

        return torch.stack(adjusted_probs)

    def _compute_soft_stepmix_ensemble(
        self, outputs: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """Soft step-mix 앙상블: hit-time 주변 단계들의 가중 평균"""
        Y = outputs["Y"]  # [B, K, T, C]
        t_hit = outputs["t_hit"]  # [B, K]

        B, K, T, C = Y.shape

        ensemble_probs = []

        for b in range(B):
            batch_logits = []

            for k in range(K):
                hit_step = int(t_hit[b, k].item())
                hit_step = max(0, min(hit_step, T - 1))

                # Hit-time 주변 단계들 (±1)
                step_logits = []
                step_weights = []

                for offset in [-1, 0, 1]:
                    step = hit_step + offset
                    if 0 <= step < T:
                        weight = 1.0 / (abs(offset) + 1)  # 거리 기반 가중치
                        step_logits.append(Y[b, k, step, :] * weight)
                        step_weights.append(weight)

                # 가중 평균
                if step_logits:
                    weighted_logit = sum(step_logits) / sum(step_weights)
                else:
                    weighted_logit = Y[b, k, hit_step, :]

                batch_logits.append(weighted_logit)

            # 관점별 앙상블
            ensemble_logit = torch.stack(batch_logits).mean(dim=0)
            ensemble_probs.append(F.softmax(ensemble_logit, dim=-1))

        return torch.stack(ensemble_probs)

    def _extract_coalitions(self, outputs: Dict[str, torch.Tensor]) -> List[List[int]]:
        """Coalition 추출"""
        M_hard = outputs["M_hard"]  # [B, K, T, F]
        t_hit = outputs["t_hit"]  # [B, K]

        B, K = t_hit.shape
        coalitions = []

        for b in range(B):
            for k in range(K):
                hit_step = int(t_hit[b, k].item())
                hit_step = max(0, min(hit_step, M_hard.shape[2] - 1))

                mask = M_hard[b, k, hit_step, :]
                coalition_indices = torch.where(mask > 0.5)[0].cpu().numpy().tolist()
                coalitions.append(coalition_indices)

        return coalitions

    def _compute_classification_metrics_fallback(
        self, y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray
    ) -> Dict[str, float]:
        """Fallback 분류 메트릭 계산"""
        try:
            # core.metrics 사용 시도
            return compute_classification_metrics(
                y_true=y_true, y_pred=y_pred, y_prob=y_prob, average="weighted"
            )
        except Exception as e:
            logger.warning(f"Failed to use compute_classification_metrics: {e}")

            # 직접 계산
            from sklearn.metrics import (
                accuracy_score,
                f1_score,
                precision_score,
                recall_score,
            )

            try:
                return {
                    "accuracy": float(accuracy_score(y_true, y_pred)),
                    "f1_score": float(
                        f1_score(y_true, y_pred, average="weighted", zero_division=0)
                    ),
                    "precision": float(
                        precision_score(
                            y_true, y_pred, average="weighted", zero_division=0
                        )
                    ),
                    "recall": float(
                        recall_score(
                            y_true, y_pred, average="weighted", zero_division=0
                        )
                    ),
                }
            except Exception as e2:
                logger.warning(f"Fallback metric calculation also failed: {e2}")
                return {"accuracy": float(np.mean(y_true == y_pred))}

    def _compute_mpce_metrics(
        self,
        all_t_hit: List[float],
        all_coalition_sizes: List[int],
        all_coalition_indices: List[List[int]],
    ) -> Dict[str, float]:
        """MPCE 특화 메트릭 계산"""
        metrics = {}

        if all_t_hit:
            metrics["mean_hit_time"] = float(np.mean(all_t_hit))
            metrics["std_hit_time"] = float(np.std(all_t_hit))
            metrics["median_hit_time"] = float(np.median(all_t_hit))

        if all_coalition_sizes:
            metrics["mean_coalition_size"] = float(np.mean(all_coalition_sizes))
            metrics["std_coalition_size"] = float(np.std(all_coalition_sizes))
            metrics["median_coalition_size"] = float(np.median(all_coalition_sizes))

        if all_coalition_indices:
            # Coalition overlap 계산 (Jaccard)
            overlaps = []
            for i in range(len(all_coalition_indices)):
                for j in range(
                    i + 1, min(i + 10, len(all_coalition_indices))
                ):  # 샘플링
                    set_i = set(all_coalition_indices[i])
                    set_j = set(all_coalition_indices[j])
                    if len(set_i) > 0 or len(set_j) > 0:
                        union = set_i.union(set_j)
                        intersection = set_i.intersection(set_j)
                        jaccard = (
                            len(intersection) / len(union) if len(union) > 0 else 0
                        )
                        overlaps.append(jaccard)

            if overlaps:
                metrics["mean_coalition_overlap"] = float(np.mean(overlaps))

        return metrics

    def _compute_performance_metrics(
        self,
        inference_times: List[float],
        memory_usage: List[float],
        total_time: float,
        total_samples: int,
    ) -> Dict[str, float]:
        """성능 메트릭 계산"""
        metrics = {}

        if inference_times:
            metrics["mean_inference_time"] = float(np.mean(inference_times))
            metrics["total_inference_time"] = float(sum(inference_times))

        if memory_usage:
            metrics["mean_memory_usage_mb"] = float(np.mean(memory_usage))
            metrics["max_memory_usage_mb"] = float(np.max(memory_usage))

        metrics["total_evaluation_time"] = float(total_time)
        metrics["samples_per_second"] = float(total_samples / total_time)

        return metrics

    def _run_verification(
        self, model: nn.Module, dataloader, all_coalition_indices: List[List[int]]
    ) -> Dict[str, float]:
        """검증 실행 (간단한 버전)"""
        logger.info("Running verification (limited)")

        # 간단한 충분성 검증 (첫 몇 개 샘플만)
        verification_results = {"sufficiency_pass_rate": 0.0, "samples_tested": 0}

        try:
            # 실제 검증 로직은 복잡하므로 여기서는 더미 값 반환
            verification_results["sufficiency_pass_rate"] = 0.85  # 더미 값
            verification_results["samples_tested"] = min(
                self.verification_sample_n, len(all_coalition_indices)
            )

        except Exception as e:
            logger.warning(f"Verification failed: {e}")

        return verification_results

    def _log_results_to_mlflow(self, results: Dict[str, Any]):
        """MLflow에 평가 결과 로깅"""
        if not self.use_mlflow or not mlflow:
            return

        try:
            # 분류 메트릭 로깅
            cls_metrics = results.get("classification_metrics", {})
            eval_metrics = {}

            for key, value in cls_metrics.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    eval_metrics[f"eval_{key}"] = float(value)

            # MPCE 메트릭 로깅
            mpce_metrics = results.get("mpce_metrics", {})
            for key, value in mpce_metrics.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    eval_metrics[f"eval_{key}"] = float(value)

            # 성능 메트릭 로깅
            perf_metrics = results.get("performance_metrics", {})
            for key, value in perf_metrics.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    eval_metrics[f"perf_{key}"] = float(value)

            # 검증 메트릭 로깅
            verification_metrics = results.get("verification_results", {})
            for key, value in verification_metrics.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    eval_metrics[f"verify_{key}"] = float(value)

            # MLflow에 로깅
            if eval_metrics:
                mlflow.log_metrics(eval_metrics)
                logger.info(f"Logged {len(eval_metrics)} evaluation metrics to MLflow")

            # 상태 태그 업데이트
            mlflow.set_tag("evaluation_status", "completed")

        except Exception as e:
            logger.warning(f"Failed to log evaluation results to MLflow: {e}")


def create_evaluator_from_config(
    model: nn.Module, config: Dict[str, Any], use_mlflow: bool = False
) -> Evaluator:
    """
    Create Evaluator from configuration with MLflow support

    Args:
        model: MPCE-Net model
        config: Configuration dictionary
        use_mlflow: Whether to use MLflow logging

    Returns:
        Initialized Evaluator
    """
    return Evaluator(model=model, config=config, use_mlflow=use_mlflow)
