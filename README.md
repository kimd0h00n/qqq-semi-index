# QQQ · 글로벌·한국 반도체 공포·탐욕 지수 모바일 앱 (자동 갱신 배포 패키지)

별도 서버 비용이나 유료 API 키 없이 **GitHub Pages + GitHub Actions**만으로 매일 자동 갱신되는 모바일 웹 앱을 5분 만에 배포할 수 있습니다.

## 포함된 파일
- `index.html` : QQQ + 반도체(SOXX·삼성전자·SK하이닉스) 통합 모바일 웹 앱 (`data.json` 자동 로드 지원)
- `scripts/update_data.py` : Yahoo Finance + FRED에서 10년치 일간 시세, 5분봉, 8개 지표를 수집해 `data.json` 생성
- `.github/workflows/update_data.yml` : 평일 한국 장 마감(15:40 KST) & 미국 장 마감(06:30 KST) 직후 자동 실행
- `requirements.txt` : 파이썬 라이브러리 목록

## 5분 무료 배포 방법
1. **GitHub 새 저장소(Repository) 생성**: GitHub에서 Public 저장소를 하나 만듭니다 (예: `qqq-semi-index`).
2. **압축 해제 후 파일 업로드**: 이 ZIP 안의 모든 파일(`.github/workflows/update_data.yml`, `scripts/update_data.py`, `index.html`, `requirements.txt`)을 저장소 최상단에 그대로 업로드합니다.
3. **GitHub Actions 첫 실행**:
   - 저장소 상단 **Actions** 탭 → 왼쪽 **Update QQQ & Semiconductor Fear-Greed Data** 클릭 → **Run workflow** 버튼 클릭.
   - 약 1분 뒤 자동으로 최신 `data.json` 파일이 저장소에 생성됩니다. (이후부터는 매일 15:40 / 06:30 KST에 자동 갱신됩니다.)
4. **GitHub Pages 켜기**:
   - 저장소 **Settings → Pages** → Branch를 `main` / `/ (root)`로 선택 후 **Save**.
   - 1~2분 뒤 상단에 생성되는 `https://<아이디>.github.io/<저장소이름>/` 주소로 접속합니다.
5. **폰 홈 화면에 앱으로 추가**:
   - 아이폰 Safari: 하단 공유 버튼(□↑) → **홈 화면에 추가**
   - 안드로이드 Chrome: 우측 상단 메뉴(⋮) → **홈 화면에 추가 / 앱 설치**
