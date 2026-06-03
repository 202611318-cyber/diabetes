import streamlit as st
import pandas as pd
import joblib

# 모델과 스케일러 로드
# 파일명은 실제 저장한 이름으로 변경하세요.
log_model_eng = joblib.load("diabetes.pkl")
scaler = joblib.load("diabetes_scaler.pkl")

st.title("당뇨병 발병 예측")

st.write("환자 정보를 입력하세요.")

# 사용자 입력
preg = st.number_input("임신 횟수", min_value=0, value=0)
glucose = st.number_input("혈당", min_value=0.0, value=100.0)
bp = st.number_input("혈압", min_value=0.0, value=70.0)
skin = st.number_input("피부 두께", min_value=0.0, value=20.0)
insulin = st.number_input("인슐린", min_value=0.0, value=80.0)
bmi = st.number_input("BMI", min_value=0.0, value=25.0)
dpf = st.number_input("가족력(당뇨 혈통 기능)", min_value=0.0, value=0.5)
age = st.number_input("나이", min_value=0, value=30)

if st.button("예측하기"):

    # 입력 데이터 생성
    input_data = pd.DataFrame(
        [[preg, glucose, bp, skin, insulin, bmi, dpf, age]],
        columns=[
            '임신횟수',
            '혈당',
            '혈압',
            '삼두근 피부 두께',
            '인슐린',
            'BMI',
            '당뇨 혈통 기능',
            '나이'
        ]
    )

    # 학습 시 사용한 컬럼 순서 유지
    input_data_for_scaling = input_data

    # 스케일링
    input_scaled = scaler.transform(input_data_for_scaling)

    # 예측
    predicted = log_model_eng.predict(input_scaled)
    prob = log_model_eng.predict_proba(input_scaled)

    # 결과 출력
    st.subheader("예측 결과")

    if predicted[0] == 1:
        st.error("당뇨병 발병 가능성이 있습니다.")
    else:
        st.success("정상으로 예측됩니다.")

    st.write(f"예측값: {predicted[0]}")
    st.write(f"정상 확률: {prob[0][0]:.2%}")
    st.write(f"당뇨 확률: {prob[0][1]:.2%}")

    st.progress(float(prob[0][1]))