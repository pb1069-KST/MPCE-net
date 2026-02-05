#!/usr/bin/env python3
"""
MPCE-Net v1 Hyperparameter Sweep Runner (GPU Pool Management + MLflow)

GPU 작업 풀 관리로 동적 할당하는 대규모 하이퍼파라미터 최적화 시스템
- 16개 동시 실행 (GPU당 4개씩)
- 작업 완료 시 즉시 다음 작업 할당
- GPU 사용률 최적화
- MLflow 실험 추적
"""

import os
import sys
import json
import yaml
import time
import queue
import logging
import argparse
import itertools
import threading
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Tuple, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
import subprocess
import signal
import psutil
from dataclasses import dataclass, asdict

# MLflow 추가
import mlflow
import mlflow.pytorch

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@dataclass
class ExperimentConfig:
    """단일 실험 설정"""

    exp_id: str
    config_overrides: Dict[str, Any]
    output_dir: str
    base_config: str
    priority: int = 0  # 0=highest priority


@dataclass
class ExperimentResult:
    """실험 결과"""

    exp_id: str
    status: str  # success, failed, timeout, killed
    gpu_id: int
    accuracy: Optional[float] = None
    f1_score: Optional[float] = None
    hit_time: Optional[float] = None
    coalition_size: Optional[float] = None
    runtime: Optional[float] = None
    error_message: Optional[str] = None
    config_overrides: Optional[Dict[str, Any]] = None


class GPUWorker(threading.Thread):
    """GPU 작업자 스레드"""

    def __init__(
        self,
        gpu_id: int,
        work_queue: queue.Queue,
        result_queue: queue.Queue,
        runner: "HyperparameterSweepRunner",
    ):
        super().__init__(daemon=True)
        self.gpu_id = gpu_id
        self.work_queue = work_queue
        self.result_queue = result_queue
        self.runner = runner
        self.current_experiment = None
        self.stop_flag = False

    def run(self):
        """작업자 실행 루프"""
        logger.info(f"🟢 GPU {self.gpu_id} worker started")

        while not self.stop_flag:
            try:
                # 작업 대기 (타임아웃으로 주기적 체크)
                experiment = self.work_queue.get(timeout=5)

                if experiment is None:  # 종료 신호
                    break

                self.current_experiment = experiment
                logger.debug(f"GPU {self.gpu_id} processing {experiment.exp_id}")

                # 실험 실행
                result = self.runner.run_single_experiment(experiment, self.gpu_id)

                # 결과 전달
                self.result_queue.put(result)
                self.work_queue.task_done()

                self.current_experiment = None

            except queue.Empty:
                continue  # 타임아웃, 계속 대기
            except Exception as e:
                logger.error(f"GPU {self.gpu_id} worker error: {e}")
                if self.current_experiment:
                    error_result = ExperimentResult(
                        exp_id=self.current_experiment.exp_id,
                        status="failed",
                        gpu_id=self.gpu_id,
                        error_message=str(e),
                        config_overrides=self.current_experiment.config_overrides,
                    )
                    self.result_queue.put(error_result)
                    self.work_queue.task_done()

        logger.info(f"🔴 GPU {self.gpu_id} worker stopped")

    def stop(self):
        """작업자 중지"""
        self.stop_flag = True


class HyperparameterSweepRunner:
    """GPU 풀 관리 하이퍼파라미터 sweep 실행기"""

    def __init__(
        self,
        sweep_config_path: str,
        base_config: str = "configs/base.yaml",
        gpus: List[int] = None,
        workers_per_gpu: int = 4,
        timeout_minutes: int = 90,
        mlflow_tracking_uri: str = "http://163.152.219.200:5000",
        experiment_name: str = "BUJ_MPCE_sweep",
    ):
        """
        Args:
            sweep_config_path: Sweep 설정 파일 경로
            base_config: 베이스 설정 파일
            gpus: 사용할 GPU ID 리스트 (기본: [0,1,2,3])
            workers_per_gpu: GPU당 동시 실행 수 (기본: 4)
            timeout_minutes: 실험 타임아웃 (분)
            mlflow_tracking_uri: MLflow 서버 주소
            experiment_name: MLflow 실험 이름
        """
        self.sweep_config_path = sweep_config_path
        self.base_config = base_config
        self.gpus = gpus or [0, 1, 2, 3]
        self.workers_per_gpu = workers_per_gpu
        self.total_workers = len(self.gpus) * workers_per_gpu
        self.timeout_seconds = timeout_minutes * 60

        # MLflow 설정
        self.mlflow_tracking_uri = mlflow_tracking_uri
        self.experiment_name = experiment_name
        self.mlflow_experiment_id = None

        # MLflow 초기화
        self._setup_mlflow()

        # GPU 설정 검증
        self._validate_gpu_setup()

        # 작업 관리
        self.work_queue = queue.Queue()
        self.result_queue = queue.Queue()
        self.workers = []

        # 진행 상황 추적
        self.completed_count = 0
        self.failed_count = 0
        self.total_experiments = 0
        self.start_time = None
        self.output_base = None

        # GPU 사용 추적
        self.gpu_usage = {gpu_id: 0 for gpu_id in self.gpus}
        self.gpu_lock = threading.Lock()

    def _setup_mlflow(self):
        """MLflow 설정 및 실험 생성"""
        try:
            # MLflow tracking URI 설정
            mlflow.set_tracking_uri(self.mlflow_tracking_uri)
            logger.info(f"MLflow tracking URI set to: {self.mlflow_tracking_uri}")

            # 실험 생성 또는 기존 실험 사용
            try:
                experiment = mlflow.set_experiment(self.experiment_name)
                self.mlflow_experiment_id = experiment.experiment_id
                logger.info(
                    f"Using MLflow experiment: {self.experiment_name} (ID: {self.mlflow_experiment_id})"
                )
            except Exception as e:
                logger.warning(f"Failed to set MLflow experiment: {e}")
                self.mlflow_experiment_id = None

        except Exception as e:
            logger.error(f"Failed to setup MLflow: {e}")
            logger.warning("Continuing without MLflow logging")
            self.mlflow_experiment_id = None

    def _validate_gpu_setup(self):
        """GPU 설정 검증 및 조정"""
        import torch

        if not torch.cuda.is_available():
            logger.warning("CUDA not available, switching to CPU-only mode")
            self.gpus = [0]  # CPU를 위한 가상 GPU ID
            self.workers_per_gpu = 1
            self.total_workers = 1
            return

        available_gpus = torch.cuda.device_count()
        logger.info(f"Available GPUs: {available_gpus}")

        # 요청된 GPU들이 실제로 존재하는지 확인
        valid_gpus = [gpu_id for gpu_id in self.gpus if gpu_id < available_gpus]

        if len(valid_gpus) != len(self.gpus):
            invalid_gpus = [gpu_id for gpu_id in self.gpus if gpu_id >= available_gpus]
            logger.warning(
                f"Invalid GPU IDs: {invalid_gpus}, using available GPUs: {valid_gpus}"
            )

            if not valid_gpus:
                # 모든 요청 GPU가 무효한 경우 사용 가능한 모든 GPU 사용
                valid_gpus = list(range(available_gpus))
                logger.info(f"Using all available GPUs: {valid_gpus}")

        # GPU 설정 업데이트
        old_total_workers = self.total_workers
        self.gpus = valid_gpus
        self.total_workers = len(self.gpus) * self.workers_per_gpu

        if self.total_workers != old_total_workers:
            logger.info(f"Adjusted workers: {old_total_workers} → {self.total_workers}")

        # GPU 사용 추적 업데이트
        self.gpu_usage = {gpu_id: 0 for gpu_id in self.gpus}

    def get_available_gpu(self) -> int:
        """사용 가능한 GPU 반환 (라운드로빈)"""
        with self.gpu_lock:
            # 가장 적게 사용된 GPU 선택
            min_usage = min(self.gpu_usage.values())
            for gpu_id in self.gpus:
                if self.gpu_usage[gpu_id] == min_usage:
                    self.gpu_usage[gpu_id] += 1
                    return gpu_id
        return self.gpus[0]  # fallback

    def release_gpu(self, gpu_id: int):
        """GPU 사용 완료 표시"""
        with self.gpu_lock:
            if gpu_id in self.gpu_usage:
                self.gpu_usage[gpu_id] = max(0, self.gpu_usage[gpu_id] - 1)

    def load_sweep_config(self) -> Dict[str, Any]:
        """Sweep 설정 로드"""
        logger.info(f"Loading sweep config from: {self.sweep_config_path}")

        with open(self.sweep_config_path, "r") as f:
            if self.sweep_config_path.endswith(
                ".yaml"
            ) or self.sweep_config_path.endswith(".yml"):
                config = yaml.safe_load(f)
            else:
                config = json.load(f)

        return config

    def generate_parameter_combinations(
        self, sweep_config: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """파라미터 조합 생성"""
        logger.info("Generating parameter combinations...")

        # 파라미터 그리드 추출
        param_grids = {}

        for param_path, values in sweep_config.get("parameters", {}).items():
            if isinstance(values, list):
                param_grids[param_path] = values
            elif isinstance(values, dict):
                # 범위 형태: {min: 0.1, max: 1.0, step: 0.1}
                if "min" in values and "max" in values:
                    min_val = values["min"]
                    max_val = values["max"]
                    step = values.get("step", 0.1)

                    if (
                        isinstance(min_val, int)
                        and isinstance(max_val, int)
                        and isinstance(step, int)
                    ):
                        param_grids[param_path] = list(
                            range(min_val, max_val + 1, step)
                        )
                    else:
                        import numpy as np

                        param_grids[param_path] = np.arange(
                            min_val, max_val + step / 2, step
                        ).tolist()
                else:
                    param_grids[param_path] = [values]  # 단일값
            else:
                param_grids[param_path] = [values]  # 단일값

        # Cartesian product로 모든 조합 생성
        param_names = list(param_grids.keys())
        param_values = list(param_grids.values())

        combinations = []
        for combo in itertools.product(*param_values):
            param_dict = dict(zip(param_names, combo))
            combinations.append(param_dict)

        logger.info(f"Generated {len(combinations)} parameter combinations")

        # 우선순위 기반 정렬 (중요한 파라미터 조합 먼저)
        combinations = self._prioritize_combinations(combinations, sweep_config)

        return combinations

    def _prioritize_combinations(
        self, combinations: List[Dict[str, Any]], sweep_config: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """조합 우선순위 정렬"""

        # 우선순위 파라미터 정의 (성능 영향도 기준)
        priority_params = {
            "model.K": [4, 8, 2, 16],  # 중간값 우선
            "model.T": [8, 16, 4, 2],  # 중간값 우선
            "training.lambda_hit": [0.1, 0.05, 0.2, 0.01, 0.5],  # 기본값 우선
            "training.delta": [1.0, 0.8, 1.5, 0.5, 2.0],  # 기본값 우선
        }

        def calculate_priority(combo):
            priority = 0
            for param, preferred_order in priority_params.items():
                if param in combo:
                    try:
                        idx = preferred_order.index(combo[param])
                        priority += idx  # 낮은 인덱스가 높은 우선순위
                    except ValueError:
                        priority += 10  # 선호하지 않는 값은 낮은 우선순위
            return priority

        combinations.sort(key=calculate_priority)
        return combinations

    def create_experiments(
        self, combinations: List[Dict[str, Any]], sweep_config: Dict[str, Any]
    ) -> List[ExperimentConfig]:
        """실험 설정 생성"""
        logger.info("Creating experiment configurations...")

        experiments = []
        output_base = sweep_config.get("output_dir", "outputs/hyperparam_sweep")

        # 타임스탬프 기반 출력 디렉토리
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_base = Path(f"{output_base}_{timestamp}")
        self.output_base.mkdir(parents=True, exist_ok=True)

        # 고정 파라미터 추출
        fixed_params = sweep_config.get("fixed_parameters", {})

        for i, combo in enumerate(combinations):
            exp_id = f"exp_{i:04d}"
            exp_output_dir = self.output_base / exp_id

            # 가변 파라미터와 고정 파라미터 결합
            all_overrides = {**fixed_params, **combo}

            experiment = ExperimentConfig(
                exp_id=exp_id,
                config_overrides=all_overrides,
                output_dir=str(exp_output_dir),
                base_config=self.base_config,
            )

            experiments.append(experiment)

        logger.info(f"Created {len(experiments)} experiments")
        logger.info(f"Fixed parameters applied: {list(fixed_params.keys())}")
        return experiments

    def run_single_experiment(
        self, experiment: ExperimentConfig, gpu_id: int
    ) -> ExperimentResult:
        """단일 실험 실행"""
        start_time = time.time()
        mlflow_run_id = None

        try:
            # MLflow run 시작
            if self.mlflow_experiment_id:
                try:
                    mlflow_run = mlflow.start_run(
                        experiment_id=self.mlflow_experiment_id,
                        run_name=f"{experiment.exp_id}_GPU{gpu_id}",
                    )
                    mlflow_run_id = mlflow_run.info.run_id

                    # 실험 메타데이터 로깅
                    mlflow.set_tags(
                        {
                            "exp_id": experiment.exp_id,
                            "gpu_id": gpu_id,
                            "model.architecture": "MPCE-Net",
                            "sweep_timestamp": datetime.now().isoformat(),
                            "status": "running",
                        }
                    )

                    # 모든 하이퍼파라미터 로깅
                    params_to_log = {}
                    for key, value in experiment.config_overrides.items():
                        # MLflow 파라미터 이름 제한 (alphanumeric + . _ -)
                        clean_key = key.replace("/", "_").replace(" ", "_")
                        params_to_log[clean_key] = str(value)

                    mlflow.log_params(params_to_log)

                    logger.debug(
                        f"Started MLflow run {mlflow_run_id} for {experiment.exp_id}"
                    )

                except Exception as e:
                    logger.warning(f"Failed to start MLflow run: {e}")
                    mlflow_run_id = None

            # Override 문자열 생성
            override_args = []
            for key, value in experiment.config_overrides.items():
                override_args.extend(["--override", f"{key}={value}"])

            # 명령어 구성
            cmd = [
                "python",
                "main.py",
                "--config",
                experiment.base_config,
                "--mode",
                "both",  # 학습 + 평가
                "--output_dir",
                experiment.output_dir,
                "--device",
                "cuda:0",  # 환경에서 보이는 첫 번째 GPU 사용
            ] + override_args

            # 환경 변수 설정 (특정 GPU만 보이게)
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)  # 물리적 GPU ID

            # CUDA 디버깅 및 안정성 설정
            env["CUDA_LAUNCH_BLOCKING"] = "1"  # 동기 실행으로 디버깅
            env["TORCH_USE_CUDA_DSA"] = "1"  # Device-side assertions 활성화
            env["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

            # 추가 안전성 설정
            env["PYTHONHASHSEED"] = "42"  # Python hash seed 고정
            env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"  # 재현 가능성

            # MLflow 환경 변수도 전달
            if self.mlflow_experiment_id:
                env["MLFLOW_TRACKING_URI"] = self.mlflow_tracking_uri
                env["MLFLOW_EXPERIMENT_ID"] = str(self.mlflow_experiment_id)
                if mlflow_run_id:
                    env["MLFLOW_RUN_ID"] = mlflow_run_id

            # 프로세스 실행
            logger.debug(f"Running {experiment.exp_id} on GPU {gpu_id}")

            process = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                env=env,
                cwd=os.getcwd(),
            )

            runtime = time.time() - start_time

            if process.returncode == 0:
                # 성공: 결과 파싱
                result = self._parse_experiment_output(
                    experiment, process.stdout, runtime, gpu_id
                )

                # MLflow에 최종 결과 로깅
                if self.mlflow_experiment_id and mlflow_run_id:
                    try:
                        metrics_to_log = {
                            "final_accuracy": result.accuracy,
                            "final_f1_score": result.f1_score,
                            "mean_hit_time": result.hit_time,
                            "mean_coalition_size": result.coalition_size,
                            "total_runtime_minutes": runtime / 60,
                            "gpu_id": gpu_id,
                        }

                        # None 값 제거
                        metrics_to_log = {
                            k: v for k, v in metrics_to_log.items() if v is not None
                        }

                        mlflow.log_metrics(metrics_to_log)
                        mlflow.set_tag("status", "success")

                        # 결과 파일들을 artifact로 저장
                        results_file = Path(experiment.output_dir) / "results.json"
                        if results_file.exists():
                            mlflow.log_artifact(str(results_file), "results")

                        config_file = Path(experiment.output_dir) / "config.yaml"
                        if config_file.exists():
                            mlflow.log_artifact(str(config_file), "configs")

                    except Exception as e:
                        logger.warning(f"Failed to log MLflow metrics: {e}")

            else:
                # 실패
                result = ExperimentResult(
                    exp_id=experiment.exp_id,
                    status="failed",
                    gpu_id=gpu_id,
                    runtime=runtime,
                    error_message=(
                        process.stderr[-500:] if process.stderr else "Unknown error"
                    ),
                    config_overrides=experiment.config_overrides,
                )

                # MLflow에 실패 로깅
                if self.mlflow_experiment_id and mlflow_run_id:
                    try:
                        mlflow.set_tag("status", "failed")
                        mlflow.log_metric("total_runtime_minutes", runtime / 60)
                        mlflow.log_param("error_message", result.error_message[:100])
                    except Exception as e:
                        logger.warning(f"Failed to log MLflow failure: {e}")

        except subprocess.TimeoutExpired:
            runtime = time.time() - start_time
            result = ExperimentResult(
                exp_id=experiment.exp_id,
                status="timeout",
                gpu_id=gpu_id,
                runtime=runtime,
                error_message=f"Timeout after {self.timeout_seconds}s",
                config_overrides=experiment.config_overrides,
            )

            # MLflow에 타임아웃 로깅
            if self.mlflow_experiment_id and mlflow_run_id:
                try:
                    mlflow.set_tag("status", "timeout")
                    mlflow.log_metric("total_runtime_minutes", runtime / 60)
                except Exception as e:
                    logger.warning(f"Failed to log MLflow timeout: {e}")

        except Exception as e:
            runtime = time.time() - start_time
            result = ExperimentResult(
                exp_id=experiment.exp_id,
                status="failed",
                gpu_id=gpu_id,
                runtime=runtime,
                error_message=str(e),
                config_overrides=experiment.config_overrides,
            )

            # MLflow에 에러 로깅
            if self.mlflow_experiment_id and mlflow_run_id:
                try:
                    mlflow.set_tag("status", "error")
                    mlflow.log_metric("total_runtime_minutes", runtime / 60)
                    mlflow.log_param("error_message", str(e)[:100])
                except Exception as e:
                    logger.warning(f"Failed to log MLflow error: {e}")

        finally:
            # MLflow run 종료
            if self.mlflow_experiment_id and mlflow_run_id:
                try:
                    mlflow.end_run()
                except Exception as e:
                    logger.warning(f"Failed to end MLflow run: {e}")

        return result

    def _parse_experiment_output(
        self, experiment: ExperimentConfig, stdout: str, runtime: float, gpu_id: int
    ) -> ExperimentResult:
        """실험 출력에서 결과 파싱"""

        # 결과 파일에서 직접 로드 시도
        results_file = Path(experiment.output_dir) / "results.json"

        if results_file.exists():
            try:
                with open(results_file, "r") as f:
                    results_data = json.load(f)

                cls_metrics = results_data.get("classification_metrics", {})
                mpce_metrics = results_data.get("mpce_metrics", {})

                return ExperimentResult(
                    exp_id=experiment.exp_id,
                    status="success",
                    gpu_id=gpu_id,
                    accuracy=cls_metrics.get("accuracy"),
                    f1_score=cls_metrics.get("f1_score") or cls_metrics.get("f1_macro"),
                    hit_time=mpce_metrics.get("mean_hit_time"),
                    coalition_size=mpce_metrics.get("mean_coalition_size"),
                    runtime=runtime,
                    config_overrides=experiment.config_overrides,
                )

            except Exception as e:
                logger.warning(
                    f"Failed to parse results file for {experiment.exp_id}: {e}"
                )

        # Fallback: stdout 파싱
        accuracy = None
        hit_time = None
        coalition_size = None

        for line in stdout.split("\n"):
            if "Accuracy:" in line:
                try:
                    accuracy = float(line.split("Accuracy:")[1].strip().split()[0])
                except:
                    pass
            if "Hit-time:" in line:
                try:
                    hit_time = float(line.split("Hit-time:")[1].strip().split()[0])
                except:
                    pass
            if "Coalition:" in line or "Coalition size:" in line:
                try:
                    coalition_size = float(line.split(":")[1].strip().split()[0])
                except:
                    pass

        return ExperimentResult(
            exp_id=experiment.exp_id,
            status="success" if accuracy is not None else "failed",
            gpu_id=gpu_id,
            accuracy=accuracy,
            hit_time=hit_time,
            coalition_size=coalition_size,
            runtime=runtime,
            error_message="Could not parse metrics" if accuracy is None else None,
            config_overrides=experiment.config_overrides,
        )

    def start_workers(self):
        """GPU 작업자들 시작"""
        logger.info(
            f"Starting {self.total_workers} workers ({self.workers_per_gpu} per GPU)"
        )

        for gpu_id in self.gpus:
            for worker_idx in range(self.workers_per_gpu):
                worker = GPUWorker(gpu_id, self.work_queue, self.result_queue, self)
                worker.start()
                self.workers.append(worker)
                logger.debug(f"Started worker {len(self.workers)} for GPU {gpu_id}")

        logger.info(f"✅ All {len(self.workers)} workers started")

    def stop_workers(self):
        """GPU 작업자들 중지"""
        logger.info("Stopping all workers...")

        # 모든 작업자에게 종료 신호 전송
        for _ in self.workers:
            self.work_queue.put(None)

        # 작업자들이 종료될 때까지 대기
        for worker in self.workers:
            worker.stop()
            worker.join(timeout=10)

        logger.info("✅ All workers stopped")

    def run_sweep(self, sweep_config: Dict[str, Any]) -> List[ExperimentResult]:
        """전체 sweep 실행"""
        logger.info("🚀 Starting hyperparameter sweep with GPU pool management")
        self.start_time = time.time()

        # 실험 생성
        combinations = self.generate_parameter_combinations(sweep_config)

        # 최대 실험 수 제한 (옵션)
        max_experiments = sweep_config.get("max_experiments")
        if max_experiments and len(combinations) > max_experiments:
            combinations = combinations[:max_experiments]
            logger.info(f"Limited to {max_experiments} experiments")

        experiments = self.create_experiments(combinations, sweep_config)
        self.total_experiments = len(experiments)

        # Sweep 정보 저장
        sweep_info = {
            "start_time": datetime.now().isoformat(),
            "total_experiments": self.total_experiments,
            "total_workers": self.total_workers,
            "workers_per_gpu": self.workers_per_gpu,
            "gpus": self.gpus,
            "timeout_minutes": self.timeout_seconds // 60,
            "sweep_config": sweep_config,
        }

        with open(self.output_base / "sweep_info.json", "w") as f:
            json.dump(sweep_info, f, indent=2)

        # 작업자 시작
        self.start_workers()

        try:
            # 모든 실험을 작업 큐에 추가
            logger.info(f"Adding {self.total_experiments} experiments to work queue")
            for experiment in experiments:
                self.work_queue.put(experiment)

            # 결과 수집
            logger.info(
                f"Running experiments with {self.total_workers} parallel workers"
            )
            all_results = []

            # 결과 수집 루프
            while len(all_results) < self.total_experiments:
                try:
                    result = self.result_queue.get(timeout=30)
                    all_results.append(result)

                    if result.status == "success":
                        self.completed_count += 1
                        logger.info(
                            f"✅ {result.exp_id} completed on GPU {result.gpu_id} "
                            f"({self.completed_count}/{self.total_experiments}) - "
                            f"Accuracy: {result.accuracy:.4f}"
                            if result.accuracy
                            else "N/A"
                        )
                    else:
                        self.failed_count += 1
                        logger.warning(
                            f"❌ {result.exp_id} failed on GPU {result.gpu_id} "
                            f"({self.failed_count} total failures) - {result.error_message}"
                        )

                    # 진행 상황 업데이트
                    self._update_progress_file(all_results)

                except queue.Empty:
                    logger.debug("Waiting for results...")
                    continue

        finally:
            # 작업자 중지
            self.stop_workers()

        total_time = time.time() - self.start_time

        # 최종 결과 저장
        self._save_final_results(all_results, total_time)

        logger.info(f"🎯 Sweep completed in {total_time/3600:.1f} hours")
        logger.info(
            f"✅ Success: {self.completed_count}, ❌ Failed: {self.failed_count}"
        )

        return all_results

    def _update_progress_file(self, results: List[ExperimentResult]) -> None:
        """진행 상황 파일 업데이트"""
        # GPU별 통계
        gpu_stats = {}
        for gpu_id in self.gpus:
            gpu_results = [r for r in results if r.gpu_id == gpu_id]
            gpu_stats[f"gpu_{gpu_id}"] = {
                "completed": len([r for r in gpu_results if r.status == "success"]),
                "failed": len([r for r in gpu_results if r.status != "success"]),
                "total_assigned": len(gpu_results),
            }

        progress = {
            "completed": len([r for r in results if r.status == "success"]),
            "failed": len([r for r in results if r.status != "success"]),
            "total": self.total_experiments,
            "elapsed_time": time.time() - self.start_time if self.start_time else 0,
            "gpu_stats": gpu_stats,
            "latest_results": [asdict(r) for r in results[-10:]],  # 최근 10개
        }

        with open(self.output_base / "progress.json", "w") as f:
            json.dump(progress, f, indent=2)

    def _save_final_results(
        self, results: List[ExperimentResult], total_time: float
    ) -> None:
        """최종 결과 저장 및 분석"""
        logger.info("Saving final results and analysis...")

        # 원시 결과 저장
        raw_results = [asdict(r) for r in results]
        with open(self.output_base / "raw_results.json", "w") as f:
            json.dump(raw_results, f, indent=2)

        # 성공한 실험만 필터링
        successful_results = [
            r for r in results if r.status == "success" and r.accuracy is not None
        ]

        if not successful_results:
            logger.warning("No successful experiments to analyze!")
            return

        # 최고 성능 실험 찾기
        best_accuracy = max(successful_results, key=lambda x: x.accuracy)
        best_f1 = max(successful_results, key=lambda x: x.f1_score or 0)

        # GPU 효율성 분석
        gpu_efficiency = {}
        for gpu_id in self.gpus:
            gpu_results = [r for r in results if r.gpu_id == gpu_id]
            if gpu_results:
                gpu_efficiency[f"gpu_{gpu_id}"] = {
                    "total_experiments": len(gpu_results),
                    "success_rate": len(
                        [r for r in gpu_results if r.status == "success"]
                    )
                    / len(gpu_results),
                    "avg_runtime": sum(r.runtime for r in gpu_results if r.runtime)
                    / len(gpu_results),
                }

        # 성능 분석
        analysis = {
            "summary": {
                "total_experiments": len(results),
                "successful_experiments": len(successful_results),
                "success_rate": len(successful_results) / len(results),
                "total_runtime_hours": total_time / 3600,
                "avg_experiment_time_minutes": (total_time / len(results)) / 60,
                "total_workers": self.total_workers,
                "workers_per_gpu": self.workers_per_gpu,
            },
            "gpu_efficiency": gpu_efficiency,
            "best_results": {
                "best_accuracy": {
                    "exp_id": best_accuracy.exp_id,
                    "accuracy": best_accuracy.accuracy,
                    "gpu_id": best_accuracy.gpu_id,
                    "config": best_accuracy.config_overrides,
                },
                "best_f1": {
                    "exp_id": best_f1.exp_id,
                    "f1_score": best_f1.f1_score,
                    "gpu_id": best_f1.gpu_id,
                    "config": best_f1.config_overrides,
                },
            },
            "performance_statistics": {
                "accuracy": {
                    "mean": sum(r.accuracy for r in successful_results)
                    / len(successful_results),
                    "max": max(r.accuracy for r in successful_results),
                    "min": min(r.accuracy for r in successful_results),
                }
            },
        }

        # 분석 결과 저장
        with open(self.output_base / "analysis.json", "w") as f:
            json.dump(analysis, f, indent=2)

        # 마크다운 리포트 생성
        self._generate_markdown_report(analysis, successful_results)

        logger.info(
            f"🏆 Best accuracy: {best_accuracy.accuracy:.4f} (exp: {best_accuracy.exp_id}, GPU: {best_accuracy.gpu_id})"
        )
        logger.info(f"📊 Results saved to: {self.output_base}")

    def _generate_markdown_report(
        self, analysis: Dict, results: List[ExperimentResult]
    ) -> None:
        """마크다운 보고서 생성"""

        report = f"""# MPCE-Net Hyperparameter Sweep Results (GPU Pool Management)

## Summary
- **Total Experiments**: {analysis['summary']['total_experiments']}
- **Successful**: {analysis['summary']['successful_experiments']} ({analysis['summary']['success_rate']*100:.1f}%)
- **Total Runtime**: {analysis['summary']['total_runtime_hours']:.1f} hours
- **Avg. per Experiment**: {analysis['summary']['avg_experiment_time_minutes']:.1f} minutes
- **Total Workers**: {analysis['summary']['total_workers']} ({analysis['summary']['workers_per_gpu']} per GPU)

## GPU Efficiency
"""

        for gpu_key, gpu_stats in analysis["gpu_efficiency"].items():
            report += f"- **{gpu_key.upper()}**: {gpu_stats['total_experiments']} experiments, "
            report += f"{gpu_stats['success_rate']*100:.1f}% success, "
            report += f"{gpu_stats['avg_runtime']:.1f}min avg\n"

        report += f"""
## Best Results

### Best Accuracy: {analysis['best_results']['best_accuracy']['accuracy']:.4f} (GPU {analysis['best_results']['best_accuracy']['gpu_id']})
```yaml
{yaml.dump(analysis['best_results']['best_accuracy']['config'], indent=2)}
```

### Best F1 Score: {analysis['best_results']['best_f1']['f1_score']:.4f} (GPU {analysis['best_results']['best_f1']['gpu_id']})
```yaml
{yaml.dump(analysis['best_results']['best_f1']['config'], indent=2)}
```

## Performance Statistics
- **Mean Accuracy**: {analysis['performance_statistics']['accuracy']['mean']:.4f}
- **Max Accuracy**: {analysis['performance_statistics']['accuracy']['max']:.4f}
- **Min Accuracy**: {analysis['performance_statistics']['accuracy']['min']:.4f}

## Top 10 Results
"""

        # Top 10 결과 추가
        top_results = sorted(results, key=lambda x: x.accuracy or 0, reverse=True)[:10]

        report += "\n| Rank | Exp ID | GPU | Accuracy | Hit-time | Coalition Size | Config |\n"
        report += (
            "|------|--------|-----|----------|----------|----------------|--------|\n"
        )

        for i, result in enumerate(top_results, 1):
            config_str = (
                str(result.config_overrides)[:40] + "..."
                if len(str(result.config_overrides)) > 40
                else str(result.config_overrides)
            )
            report += f"| {i} | {result.exp_id} | {result.gpu_id} | {result.accuracy:.4f} | {result.hit_time:.2f} | {result.coalition_size:.1f} | {config_str} |\n"

        with open(self.output_base / "report.md", "w") as f:
            f.write(report)


def main():
    """메인 함수"""
    parser = argparse.ArgumentParser(
        description="MPCE-Net Hyperparameter Sweep Runner (GPU Pool + MLflow)"
    )

    parser.add_argument(
        "sweep_config", help="Path to sweep configuration file (YAML/JSON)"
    )
    parser.add_argument(
        "--base_config", default="configs/base.yaml", help="Base configuration file"
    )
    parser.add_argument(
        "--gpus",
        type=str,
        default="0,1,2,3",
        help="Comma-separated GPU IDs (default: '0,1,2,3')",
    )
    parser.add_argument(
        "--workers_per_gpu",
        type=int,
        default=4,
        help="Number of workers per GPU (default: 4)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=90,
        help="Timeout per experiment in minutes (default: 90)",
    )
    parser.add_argument(
        "--mlflow_uri",
        type=str,
        default="http://163.152.219.200:5000",
        help="MLflow tracking server URI (default: http://163.152.219.200:5000)",
    )
    parser.add_argument(
        "--experiment_name",
        type=str,
        default="BUJ_MPCE_sweep",
        help="MLflow experiment name (default: BUJ_MPCE_sweep)",
    )
    parser.add_argument(
        "--dry_run", action="store_true", help="Show configuration and exit"
    )

    args = parser.parse_args()

    # GPU 목록 파싱
    gpus = [int(x.strip()) for x in args.gpus.split(",")]
    total_workers = len(gpus) * args.workers_per_gpu

    # Sweep runner 생성
    runner = HyperparameterSweepRunner(
        sweep_config_path=args.sweep_config,
        base_config=args.base_config,
        gpus=gpus,
        workers_per_gpu=args.workers_per_gpu,
        timeout_minutes=args.timeout,
        mlflow_tracking_uri=args.mlflow_uri,
        experiment_name=args.experiment_name,
    )

    # Sweep 설정 로드
    sweep_config = runner.load_sweep_config()

    if args.dry_run:
        # 설정만 출력하고 종료
        combinations = runner.generate_parameter_combinations(sweep_config)
        print(f"📊 Configuration Summary")
        print(f"  Total parameter combinations: {len(combinations)}")
        print(f"  GPUs: {gpus}")
        print(f"  Workers per GPU: {args.workers_per_gpu}")
        print(f"  Total workers: {total_workers}")
        print(f"  Estimated parallel efficiency: {total_workers}x")
        print(f"  Timeout per experiment: {args.timeout} minutes")
        print(f"  MLflow tracking URI: {args.mlflow_uri}")
        print(f"  MLflow experiment: {args.experiment_name}")

        if len(combinations) > 0:
            estimated_time_hours = (len(combinations) * args.timeout) / (
                total_workers * 60
            )
            print(f"  Estimated total time: {estimated_time_hours:.1f} hours")
        return

    # Sweep 실행
    try:
        results = runner.run_sweep(sweep_config)
        logger.info("🎉 Hyperparameter sweep completed successfully!")
        logger.info(
            f"🔗 View results at: {args.mlflow_uri}/#/experiments/{runner.mlflow_experiment_id}"
        )

    except KeyboardInterrupt:
        logger.info("🛑 Sweep interrupted by user")
        runner.stop_workers()
        sys.exit(1)
    except Exception as e:
        logger.error(f"💥 Sweep failed: {e}")
        runner.stop_workers()
        sys.exit(1)


if __name__ == "__main__":
    main()
