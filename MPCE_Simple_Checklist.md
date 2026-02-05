# 🚀 MPCE-Net v1 단순화된 구현 체크리스트

## 📊 전체 진행률: 0/48 (0%)

---

## 🔥 Phase 1: 핵심 인프라 (1주차)

**Progress: 0/12 (0%)**

### Core Utilities (필수 기반)

- [o] `src/core/seed.py` - 재현 가능한 실험을 위한 시드 고정
- [o] `src/core/device.py` - GPU/CPU 장치 관리
- [o] `src/core/logger.py` - 실험 로깅 시스템
- [o] `src/core/metrics.py` - 평가 메트릭 (정확도, F1, hit-time 등)

### Configuration System

- [o] `src/config/loader.py` - YAML 설정 로딩 및 검증
- [o] `configs/base.yaml` - 완전한 기본 설정 파일
- [o] `configs/experiments.yaml` - 실험별 설정

### Data Pipeline

- [o] `src/data/dataset.py` - 테이블 데이터용 PyTorch Dataset
- [o] `src/data/datamodule.py` - 데이터 로더 및 전처리 관리

### Basic Setup

- [o] `requirements.txt` 패키지 설치
- [o] `./setup.sh` 실행으로 환경 설정
- [o] 더미 데이터로 기본 로딩 테스트

**1주차 목표**: 기본 인프라가 작동하고 설정 파일을 로드할 수 있음

---

## 🧠 Phase 2: 모델 아키텍처 (2주차)

**Progress: 0/10 (0%)**

### Building Blocks

- [o] `src/models/blocks.py` - Gated-MLP 기본 블록
- [o] `src/models/selector.py` - 특징 점수 생성 (Hs=32, 5층)
- [o] `src/models/backbone.py` - 분류 수행 (Hb=64, 6층)
- [o] `src/models/subset_builder.py` - ST-TopK 마스크 생성

### Main Model

- [o] `src/models/mpce_net.py` - 메인 MPCE-Net 모델
- [o] 12개 shape assertion 구현 (디버깅용)
- [o] Hit-time 감지 로직
- [o] Coalition 증거 추출

### Loss Functions

- [ ] `src/losses/loss_cls.py` - 분류 손실
- [ ] `src/losses/loss_hit.py` - Hit-time 손실
- [ ] `src/losses/loss_div.py` - 다양성 손실 (엔트로피 + 자카드)
- [ ] `src/losses/loss_total.py` - 통합 손실

**2주차 목표**: 전체 모델 forward pass가 작동하고 손실이 계산됨

---

## 🏋️ Phase 3: 학습 & 평가 (3주차)

**Progress: 0/8 (0%)**

### Training Pipeline

- [o] `src/train/trainer.py` - 학습 루프 관리자
- [o] 체크포인트 저장/로드
- [o] 진행률 추적 및 로깅
- [o] 그래디언트 클리핑 및 혼합 정밀도

### Evaluation Pipeline

- [o] `src/eval/evaluator.py` - 평가 루프 관리자
- [o] 테스트 앙상블 모드 (hard, soft_reforward, soft_stepmix)
- [o] 성능 메트릭 수집
- [o] 메모리 및 추론 시간 추적

### Integration

- [o] `main.py` - 단일 실험 실행기
- [o] 명령행 인수 파싱 및 검증

**3주차 목표**: 엔드투엔드 학습 및 평가가 더미 데이터에서 작동

---

## 🧪 Phase 4: 핵심 실험 (4-5주차)

**Progress: 0/8 (0%)**

### Experiment Scripts

- [o] `src/experiments/benchmark.py` - 4개 데이터셋 벤치마크
- [o] `src/experiments/verification.py` - 충분성/필요성 검증
- [o] `src/experiments/ablation.py` - 손실 구성요소 제거 실험
- [o] `src/experiments/analysis.py` - Coalition 및 hit-time 분석

### Experiment Runner

- [o] `run_experiments.py` - 통합 실험 실행기
- [o] 벤치마크, 제거, 검증 모드 지원
- [o] 결과 수집 및 리포트 생성
- [o] 통계적 유의성 검정

**4-5주차 목표**: 모든 핵심 실험이 자동으로 실행되고 결과가 생성됨

---

## 📊 Phase 5: XAI 비교 (6주차)

**Progress: 0/4 (0%)**

### Baseline Methods

- [ ] LIME 래퍼 구현 (`src/baselines/`)
- [ ] SHAP 래퍼 구현
- [ ] 통합 XAI 비교 프레임워크
- [ ] 정성적 및 정량적 비교 리포트

**6주차 목표**: MPCE-Net이 기존 XAI 방법들과 비교됨

---

## 🧪 Phase 6: 테스트 & 검증 (7주차)

**Progress: 0/6 (0%)**

### Testing

- [ ] `tests/test_models.py` - 모델 구성요소 테스트
- [ ] `tests/test_losses.py` - 손실 함수 테스트
- [ ] `tests/test_experiments.py` - 통합 실험 테스트
- [ ] 더미 데이터로 모든 파이프라인 검증
- [ ] 성능 회귀 테스트
- [ ] 메모리 누수 감지

**7주차 목표**: 모든 구성요소가 검증되고 안정적으로 작동

---

## 📚 Documentation (Optional)

**Progress: 0/2 (0%)**

- [ ] `README.md` - 프로젝트 개요 완성
- [ ] `docs/EXPERIMENT_GUIDE.md` - 실험 실행 가이드

---

## 🎯 핵심 마일스톤

### 마일스톤 1: "Hello World" (1주 말)

- [ ] `python main.py --config configs/base.yaml` 에러 없이 실행
- [ ] 더미 데이터로 forward pass 완료

### 마일스톤 2: "Training Works" (2주 말)

- [ ] 모델이 10 에포크 학습 완료
- [ ] 체크포인트 저장/로드 작동
- [ ] 손실이 감소하는 것 확인

### 마일스톤 3: "Experiments Work" (4주 말)

- [ ] 충분성 테스트가 의미있는 결과 생성 (>90% 성능)
- [ ] 제거 연구가 구성요소별 영향 측정
- [ ] 4개 데이터셋에서 벤치마크 완료

### 마일스톤 4: "Publication Ready" (7주 말)

- [ ] 모든 실험 결과 자동 생성
- [ ] XAI 비교가 MPCE 장점 입증
- [ ] 통계적 유의성 확인

---

## 📋 이번 주 TODO (1주차 집중)

### 🔥 오늘 시작 (2-3시간)

1. [ ] **환경 설정**: `cd mpce-net-simple && ./setup.sh`
2. [ ] **첫 구현**: `src/core/seed.py` (가장 간단)
3. [ ] **테스트**: `python -c "from src.core.seed import set_seed; set_seed(42)"`

### 📅 이번 주 계획

- **월**: `src/core/seed.py` + `src/core/device.py`
- **화**: `src/core/logger.py` + `src/config/loader.py`
- **수**: `configs/base.yaml` + `src/data/dataset.py`
- **목**: `src/models/blocks.py` + `src/models/selector.py`
- **금**: 주간 통합 테스트 + 다음 주 계획

### ✅ 1주차 성공 기준

```bash
python main.py --config configs/base.yaml --mode test
# 결과: "Config loaded successfully, dummy forward pass completed"
```

---

## 🚨 중요 참고사항

### 구현 순서 (의존성 순서)

1. **Core utilities** → 모든 것의 기반
2. **Config system** → 실험 실행에 필수
3. **Data pipeline** → 모델 테스트에 필요
4. **Model blocks** → 복잡한 모델의 구성요소
5. **Complete model** → 전체 시스템 통합

### 각 파일 구현 팁

- **프롬프트 먼저 읽기**: 각 파일에 상세한 구현 가이드 있음
- **작은 단위로 테스트**: 함수 하나씩 검증
- **더미 데이터 사용**: 실제 데이터 전에 랜덤 데이터로 테스트
- **assert 추가**: 예상 결과와 실제 결과 비교

### 막힐 때 전략

1. **프롬프트 재독**: 구체적인 구현 방향 제시됨
2. **간단한 버전부터**: 복잡한 기능은 나중에
3. **비슷한 파일 참조**: 패턴 학습
4. **구체적 질문**: "X에서 Y 에러 발생" 형태로

---

## 📈 진행률 추적

**매일 업데이트하세요:**

### 1주차 진행률

- **1일차**: **_/12 인프라 항목 완료 (_**%)
- **2일차**: **_/12 인프라 항목 완료 (_**%)
- **3일차**: **_/12 인프라 항목 완료 (_**%)
- **4일차**: **_/12 인프라 항목 완료 (_**%)
- **5일차**: **_/12 인프라 항목 완료 (_**%)

**전체 진행률**: **_/48 항목 완료 (_**%)

---

## 🎯 현재 포커스

**지금 당장 해야 할 일:**

1. `cd mpce-net-simple`
2. `./setup.sh` 실행
3. `src/core/seed.py` 파일 열기
4. 프롬프트 읽고 구현 시작! 🚀

**단순화된 구조의 장점:**

- ✅ **19개 디렉토리만** (기존 105개 → 82% 감소)
- ✅ **48개 파일만** (기존 99개 → 51% 감소)
- ✅ **노트북 제거** - 코드에 집중
- ✅ **도커 제거** - 로컬 개발에 집중
- ✅ **통합된 실험 실행기** - 복잡성 감소
- ✅ **핵심 기능만** - 필수 요소에 집중
