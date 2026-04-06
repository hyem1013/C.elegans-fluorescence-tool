# 실험 스크립트 개요

`src/` 아래 번호는 대략적인 실험 흐름 순서를 반영합니다.

## 1) Inventory

- `00_inventory/00_merge_inventory.py`: 메타데이터와 이미지 목록 정리

## 2) Labeling

- `01_labeling/01_auto_label_from_name.py`: 파일명 기반 자동 라벨 추정
- `01_labeling/01_map_images_v1.py`: 초기 이미지-라벨 매핑 버전
- `01_labeling/01_map_images_6ohda.py`: 6-OHDA 케이스용 매핑 버전

## 3) Split

- `02_splits/02_split_by_folder_label.py`: 폴더 라벨 기준 데이터 분할

## 4) Inference

- `04_inference/04_test_auto.py`: 기본 추론 테스트
- `04_inference/04_test_addlearn_6ohda.py`: 6-OHDA 추가학습 모델 추론 테스트

## 5) QC / Mask

- `05_qc/05_qc_mask_manual30.py`: 수동 마스크 기준 실험
- `05_qc/05_qc_mask_auto_best.py`: 최종 체크포인트 선정을 위한 메인 자동 마스크/QC 파이프라인
- `05_qc/05_qc_mask_addlearn_6ohda.py`: 6-OHDA 추가학습 실험
- `05_qc/05_qc_mask_auto_prior.py`: prior 기반 보정 실험
- `05_qc/05_qc_mask_addlearn_30pct.py`: 30% ROI 실험

## 6) Evaluation

- `06_evaluation/06_compare_manual_tool_reports.py`: 수동 정량 엑셀과 툴 산출 엑셀을 비교해 스크리닝 지표를 계산

## 최종 선택

- 최종 체크포인트: `best_unet.pt`
- 선택 기준이 된 실험: `05_qc/05_qc_mask_auto_best.py`
