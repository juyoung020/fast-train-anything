# pointwise/AirfoilMesh (relevance: none)
Pointwise 상용 메싱 툴용 Glyph(Tcl/Tk) GUI 스크립트 한 개. NACA 4자리 익형을 만들거나 좌표 파일을 읽어(형식 자동 판별, 뾰족한 뒷전은 뭉툭하게 처리) 경계층 메시를 만든다.
메시 생성은 Pointwise 내부 `ExtrusionSolver` 를 부르는 게 전부다(`AirfoilMesh.glf` airfoilMesh 부분: NormalInitialStepSize·SpacingGrowthFactor·StopAtHeight). 고속화 기법이나 속도 주장은 없다.
출처: https://github.com/pointwise/AirfoilMesh/blob/c805cae5885d8c50993a3028c0f3e3e8cdede989/AirfoilMesh.glf
