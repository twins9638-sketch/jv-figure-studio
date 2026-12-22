# 📊 JV Figure Studio

24/7 클라우드(모바일·외부 PC) 및 로컬 Windows PC에서 모두 동작하는 **페로브스카이트/태양전지 J-V & 4패널 박스플롯 스타일 편집기**입니다.

## 주요 기능
- **파일/폴더 업로드**: `.csv`, Excel(`.xlsx`, `.xls`) 여러 파일 또는 측정 폴더 전체 `.zip` 드래그-앤-드롭 업로드 (메모리 임시 처리, 서버 미저장)
- **자동 이름 분석 & 키워드 매핑 규칙**:
  - `[그룹명]_셀...` 패턴 자동 분류
  - `"이 키워드가 들어간 파일 → 내가 원하는 카테고리명"` 규칙표 직접 지정 (쉼표 `,` = AND 조건, 매칭된 파일만 필터링 가능)
- **6종 내장 Publication Style 프리셋**: Nature/Science Clean, ACS/Adv. Mater./Joule (Boxed), OriginPro Classic, Cell/iScience Minimal, Presentation Bold, Grayscale Print-Safe
- **고해상도 내보내기**: 300/600 dpi PNG, 텍스트 편집 가능 SVG (PowerPoint/Illustrator/Inkscape), PDF, 통합 Excel (`.xlsx`) & CSV

## ☁️ Streamlit Community Cloud 무료 24시간 배포 (3단계)
1. 이 폴더(`jv_figure_studio`)의 파일들을 GitHub 새 저장소(**Private 권장**)에 Push 합니다.
2. [https://share.streamlit.io](https://share.streamlit.io) 에 GitHub 계정으로 로그인 → **Create app** 클릭.
3. 저장소 선택 → Main file path: `app.py` → **Deploy!** 클릭 (약 1–2분 후 `https://<내앱이름>.streamlit.app` 주소 생성 → PC·모바일에서 24시간 접속 가능).

## 💻 Windows 로컬 실행
`run_jv_editor.bat` 더블클릭 → 브라우저 자동 실행.
