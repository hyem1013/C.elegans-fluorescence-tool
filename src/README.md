# Experiments Overview

파일명 앞의 숫자는 실험 흐름 순서를 의미합니다.

## 1) Inventory
- 00_merge_inventory.py: 제각각 흩어진 메타/이미지 목록 합치기

## 2) Labeling
- 01_auto_label_from_name.py: 파일명 기반 자동 라벨링
- 01_map_images_v1.py: 이미지 매핑(기본 버전)
- 01_map_images_6ohda.py: 6-OHDA 케이스 매핑

## 3) Split
- 02_split_by_folder_label.py: 폴더별 라벨 기준 분할

## 4) QC / Mask
- 05_qc_mask_manual30.py: 수동 마스크 30장 테스트
- 05_qc_mask_auto_best.py: 박스+QC 저장 자동화, 최종 best_unet.pt 생성
- 05_qc_mask_addlearn_6ohda.py: 6-OHDA 추가 학습 시도
- 05_qc_mask_auto_prior.py: prior 기반 보정 시도
- 05_qc_mask_addlearn_30pct.py: 6-OHDA 과검출 방지용 30%만 ROI 시도

## 5) Inference
- 04_test_auto.py: 기본 자동 추론 테스트
- 04_test_addlearn_6ohda.py: 6-OHDA 추가학습 모델 테스트

## Final Choice
- 최종 모델: best_unet.pt (05_qc_mask_auto_best.py 결과)
