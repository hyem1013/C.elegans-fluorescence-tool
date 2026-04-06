# C. elegans BZ555 도파민성 뉴런 형광 정량 1차 스크리닝 도구 (Web + Reporting)

본 프로젝트는 **C. elegans BZ555 도파민성 뉴런 형광 이미지를 대상으로**,  
랩에서 사용하던 **수동 정량의 계산 축을 최대한 맞춰**  
**자동 정량 + QC 검증 + Excel 리포트 생성**까지 수행하는  
**FastAPI 기반 웹 도구 프로토타입**입니다.

실험자는 **이미지 폴더만 업로드**하면,  
정량 결과와 통계, 플롯, QC 오버레이를  
**1차 스크리닝 및 내부 검토용 초안 형태**로 확인하고 다운로드할 수 있습니다.

> 현재 단계에서 이 도구는 **최종 정량을 완전히 대체하는 도구**라기보다,  
> **후보를 빠르게 선별하고 결과 방향성을 확인하는 1차 스크리닝 도구**로 설명하는 것이 적절합니다.

---

## Why

기존 수동 정량은 다음과 같은 한계가 있었습니다.

- 이미지 수가 많을수록 **시간 소요가 큼**
- 실험자·날짜에 따라 **ROI 기준이 달라 재현성 저하**
- 특히 **6-OHDA 처리 샘플**에서는  
  도파민성 뉴런이 부분적으로 소실되어 ROI 설정이 매우 주관적

이 도구는 이러한 문제를 줄이기 위해  
아래와 같은 **표준화된 자동 워크플로우**를 제공합니다.

**Upload → Grouping/Bulk apply → Quantify → Report → Download**

---

## What it does

- 하나의 실험 폴더 업로드 (여러 그룹 폴더 지원)
- 폴더/파일명 기반 **자동 그룹 인식**
- **Bulk apply 기능**으로 그룹 라벨을 한 번에 수정
- **U-Net 기반 세그멘테이션**을 이용한 ROI 자동 추출
- QC 오버레이 이미지 생성 (정량 신뢰성 검증)
- **Excel 리포트(result.xlsx)**, **QC 압축파일(qc.zip)**, **플롯 이미지** 자동 생성
- 웹 UI에서 결과 확인 후 다운로드

---

## 🖥️ Web Interface

### Step 1. Folder Upload
<img width="946" height="856" alt="Pasted Graphic 9" src="https://github.com/user-attachments/assets/b758fdcf-23b3-40bd-bb98-531a251645d3" />

- 실험 폴더 선택 시 자동으로 다음 단계로 이동
- Chrome 사용 권장 (Safari는 폴더 업로드 제한 가능)

---

### Step 2. Grouping Review & Bulk Apply
<img width="946" height="856" alt="Pasted Graphic 12" src="https://github.com/user-attachments/assets/66fc3fc8-9f15-4ea8-969e-c8fb703147eb" />

- 폴더/파일명 기반 자동 그룹 인식
- 그룹별 이미지 개수 요약 제공
- **Bulk apply 기능**으로 다수 파일의 그룹 라벨을 한 번에 수정
- Control / 6-OHDA / Levodopa / Treatment 기준 유지

---

### Step 3. Analysis Complete
<img width="1063" height="958" alt="Pasted Graphic 15" src="https://github.com/user-attachments/assets/189081a1-1045-4197-8f83-4de85cc03d07" />

- Run ID 기반 결과 관리
- Excel / QC 파일 즉시 다운로드
- 전체 분석 진행률 및 소요 시간 표시

---

## 실험 타입 자동 인식 (WT vs RNAi)

업로드된 그룹명을 기반으로 실험 타입을 자동 판별합니다.

### ✔ WT 실험
- Control / 6-OHDA / Levodopa / Treatment
- 필요 시 Other 그룹 추가 가능

### ✔ RNAi 실험
- E.V* 또는 daf-16* 그룹이 감지되면 RNAi 모드 활성화
- 지원 예시:
  - E.V, E.V(6), E.V(L), E.V(Treat)
  - daf-16, daf-16(6), daf-16(L), daf-16(Treat)

> `Other` 그룹은 Bulk apply를 통해 커스텀 라벨로 지정 가능하며,  
> 리포트 및 플롯 생성 시 자동 포함됩니다.

---

## 결과 리포팅 (Excel + Plots)

모든 결과는 실행(run) 단위로 아래 경로에 저장됩니다.

```text
results/result_YYYY-MM-DD/
  ├─ result_YYYY-MM-DD.xlsx
  ├─ qc_YYYY-MM-DD.zip
  └─ plots/
       ├─ boxplot.png
       ├─ bar_fluorescence.png
       ├─ bar_recovery_wt.png
       └─ bar_recovery_rnai.png

static/
uploads/   # generated
outputs/   # generated
results/   # generated
```

리포트에는 그룹별 summary, 통계, percent of control, 플롯이 함께 정리됩니다.

---

## 수동 정량과의 대응

현재 리포팅 코드는 랩실 수동 엑셀에서 사용하던 정량 축과 같은 방향으로 계산합니다.

- `corrected_intensity = head_intden - bg_intden`
- 그룹 요약 통계: `mean`, `std`, `SEM`
- `PercentOfControl = mean(group) / mean(control) * 100`
- WT 비교는 `6-OHDA` 기준
- 유의성 계산은 양측 Student t-test (`equal_var=True`)

즉, **계산 방식은 랩실 수동 정량과 맞추고**,  
**그래프는 Excel chart 대신 Python/Matplotlib로 다시 그리는 구조**입니다.

따라서 "그래프 그림이 완전히 같다"보다  
"그래프를 만드는 기준 지표와 비교 구조가 같다"라고 설명하는 것이 정확합니다.

관련 코드:

- [c_elegans_web/core/reporting.py](/C:/Users/jin/Desktop/헬스케어/c.elegans/c_elegans_web/core/reporting.py#L177)
- [c_elegans_web/core/reporting.py](/C:/Users/jin/Desktop/헬스케어/c.elegans/c_elegans_web/core/reporting.py#L270)
- [c_elegans_web/core/reporting.py](/C:/Users/jin/Desktop/헬스케어/c.elegans/c_elegans_web/core/reporting.py#L339)
- [c_elegans_web/core/reporting.py](/C:/Users/jin/Desktop/헬스케어/c.elegans/c_elegans_web/core/reporting.py#L438)

---

## 평가 지표

이 프로젝트는 **절대값이 완전히 동일한 최종 정량 툴**이라기보다,  
**수동 정량 대비 방향성과 상대 순서를 얼마나 잘 유지하는지**로 평가하는 것이 적절합니다.

현재 2차/4차 대응 파일 기준으로 README에 적을 수 있는 스크리닝 지표는 다음과 같습니다.

- control 대비 방향성 일치율: `6/6 = 100%`
- `6-OHDA` 대비 rescue 방향성 일치율: `3/4 = 75%`
- non-control 그룹 간 pairwise rank 일치율: `5/6 = 83.3%`
- baseline 대비 유의성 일치율 (`p < 0.05`): `5/6 = 83.3%`

이 수치는 다음처럼 해석할 수 있습니다.

- control 대비 증가/감소 방향은 안정적으로 유지됨
- 후보군 사이 상대적 순서도 대부분 유지됨
- 일부 케이스에서는 그룹 간 순서가 뒤집힌 경우가 있어 최종 정량 대체라고 말하긴 어려움
- 따라서 현재 단계에서는 **1차 후보 선별 도구**로 설명하는 것이 적절함

비교 지표를 다시 계산할 수 있도록 아래 스크립트를 추가했습니다.

- [src/06_evaluation/06_compare_manual_tool_reports.py](/C:/Users/jin/Desktop/헬스케어/c.elegans/src/06_evaluation/06_compare_manual_tool_reports.py)

예시:

```bash
python src/06_evaluation/06_compare_manual_tool_reports.py \
  --pair path/to/manual_round2.xlsx path/to/tool_round2.xlsx \
  --pair path/to/manual_round4.xlsx path/to/tool_round4.xlsx
```

---

## 한계

현재 이 저장소는 아래 한계를 명확히 적는 편이 맞습니다.

- ROI 품질은 모델 성능과 이미지 품질에 영향을 받음
- 그룹 파싱은 review 단계에서 수동 수정이 필요할 수 있음
- QC overlay 확인 없이 결과를 바로 신뢰하면 안 됨
- 입력 이미지셋이 달라지면 percent 값과 p-value도 달라질 수 있음
- 아직 publication-grade 최종 정량 파이프라인으로 검증된 상태는 아님

권장 표현:

> 최종 생물학적 해석 전 단계에서, 1차 스크리닝과 리포트 초안 생성에 적합한 도구

---

## 실험 스크립트 정리

실험 단계별 스크립트 흐름과 파일명 규칙은 [src/README.md](/C:/Users/jin/Desktop/헬스케어/c.elegans/src/README.md)에 정리했습니다.
