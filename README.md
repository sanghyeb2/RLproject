# RLproject

2026년 강화학습 수업의 푸에르토리코 AI 프로젝트 최종 보관본입니다. PPO와 PUCT를 결합하고, 초반과 이후 라운드 및 선공·후공에 따른 정책 분리를 실험했습니다.

## 보관 내용

- [final_models](final_models): 마지막 홀드아웃 평가에 사용한 다섯 개발 단계의 모델 ZIP.
- [reports](reports): 보고서, 발표 PPT, PDF, 발표 대본.
- [최종 평가 결과](records/progression.md): 40개 시드, 상대 5종, 선후공 교대의 총 2,000판 비교 기록.
- [프로젝트 교훈](records/LESSONS_LEARNED.ko.md): 전체 설계 이후 알고리즘 내부의 조절 지점을 찾고 실험하는 원칙.
- [보관본 안내](records/README.ko.md): 원본 평가 기록, 소스 압축본, 파일 출처와 검증 내역.

## 모델과 소스 사용

모델은 다양성 PPO, 역할 PUCT, 초반 선후공 분기, 전 라운드 선후공 분기, 최종 split의 다섯 단계입니다. 각 ZIP은 따로 압축 해제해 사용합니다.

개발 소스와 실행 도구는 `records/source_snapshot.zip`에 보관했습니다. 실행하려면 소스를 복원하고 해당 소스의 의존성을 설치해야 합니다. 초반 분기 모델은 두 가중치를 함께 사용하며, 원래 로더의 절대 경로 참조를 확인해야 합니다. 자세한 내용은 보관본 안내를 참고하세요.

중간 학습 결과와 가상환경은 정리했습니다. 별도 평가 상대의 가중치는 포함하지 않으므로, 전체 평가를 재실행하려면 해당 상대 모델이 추가로 필요합니다.

대회 기반 저장소: [PuertoRico AI Competition](https://github.com/dae-hany/PuertoRico_AI_Competition). 기존 라이선스는 [LICENSE](LICENSE)에 보존했습니다.
