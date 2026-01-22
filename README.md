# C. elegans BZ555 도파민성 뉴런 형광 정량 자동화 도구 (Web + Reporting)

본 프로젝트는 **C. elegans BZ555 도파민성 뉴런 형광 이미지를 대상으로**,  
랩에서 사용하던 **ImageJ 수기 정량 기준을 그대로 재현**하여  
**자동 정량 + QC 검증 + Excel 리포트 생성**까지 한 번에 수행하는  
**FastAPI 기반 웹 도구**입니다.

실험자는 **이미지 폴더만 업로드**하면,  
정량 결과와 통계, 플롯, QC 오버레이를  
**논문·랩미팅에 바로 사용할 수 있는 형태**로 다운로드할 수 있습니다.

---

## Why

기존 ImageJ 기반 수기 정량은 다음과 같은 한계가 있었습니다.

- 이미지 수가 많을수록 **시간 소요가 큼**
- 실험자·날짜에 따라 **ROI 기준이 달라 재현성 저하**
- 특히 **6-OHDA 처리 샘플**에서는  
  도파민성 뉴런이 부분적으로 소실되어 ROI 설정이 매우 주관적

이 도구는 이러한 문제를 해결하기 위해  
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
       ├─ bar.png
       ├─ box.png
       └─ recovery.png

  static/
  uploads/   # generated
  outputs/   # generated
  results/   # generated

---

## 실험 스크립트 정리

실험 단계별 스크립트 흐름과 파일명 규칙은 `src/README.md`에 정리했습니다.
