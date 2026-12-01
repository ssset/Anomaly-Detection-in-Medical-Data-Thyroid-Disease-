import streamlit as st
from predictor import ThyroidDetector
from utils.exceptions import MissingPatientFeatures, PatientDataException

st.set_page_config(page_title='Thyroid Anomaly Detector', page_icon='🩺', layout='centered')
st.title('🩺 Детектор аномалий щитовидной железы')

@st.cache_resource
def load_predictor():
    return ThyroidDetector('models/thyroid_detector.pkl')

try:
    predictor = load_predictor()
    st.sidebar.success('Модель успешно загружена!')
except Exception as e:  # noqa: BLE001
    st.error(f'Ошибка загрузки модели: {e}')
    st.stop()


with st.form('patient_data'):
    st.subheader("👤 Демографические данные")
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input('Возраст (лет)', min_value=0, max_value=120, value=45)
    with col2:
        sex = st.selectbox('Пол', options=[0, 1], format_func=lambda x: 'Мужской' if x==0 else 'Женский')

    st.subheader('🧪 Лабораторные анализы')
    col3, col4 = st.columns(2)
    with col3:
        tsh = st.number_input('TSH', min_value=0.0, max_value=600.0, value=2.0, step=0.1)
        tt4 = st.number_input('TT4', min_value=0.0, max_value=600.0, value=100.0, step=1.0)
    with col4:
        fti = st.number_input('FTI', min_value=0.0, max_value=600.0, value=100.0, step=1.0)
        t4u = st.number_input('T4U', min_value=0.0, max_value=600.0, value=100.0, step=1.0)

    st.subheader('📋 Анамнез')
    col5, col6 = st.columns(2)
    with col5:
        on_thyroxine = st.checkbox('Принимают тироксин')
        sick = st.checkbox('Болен сейчас')
    with col6:
        pregnant = st.checkbox('Беременна')
        thyroid_surgery = st.checkbox('Операция на щитовидной железе')

    submit = st.form_submit_button("🔬 Анализировать", use_container_width=True)

if submit:
    input_data = {
        'age': age, 'sex': sex, 'TSH': tsh, 'TT4': tt4, 'FTI': fti,
        'T4U': t4u, 'on thyroxine': int(on_thyroxine), 'sick': int(sick),
        'pregnant': int(pregnant), 'thyroid surgery': int(thyroid_surgery)
    }

    try:
        result = predictor.predict_single(input_data)
        final_z_score = result['final_z_score']
        prob = result['probability']

        st.divider()
        st.subheader('Результат анализа')
        if final_z_score > 1.573:
            st.error('🚨 **ВЫСОКИЙ РИСК АНОМАЛИИ**')
        else:
            st.success('✅ **ПОКАЗАТЕЛИ В ПРЕДЕЛАХ НОРМЫ**')
        
        st.write(f'Уверенность модели: **{prob:.2%}**')

        st.progress(float(prob))

        with st.expander('Детальные скоры моделей (Z-score)'):
            st.write('Z-score показывает, на сколько стандартных отклонений пациент отличается от нормы (> 1.5 - подозрительно).')

            for m, z in result['z_scores'].items():
                if z > 1.573:
                    st.write(f"🔴 **{m.upper()}**: `{z:.2f}` (Отклонение)")
                else:
                    st.write(f"🟢 **{m.upper()}**: `{z:.2f}` (Норма)")
            
            st.divider()            
            st.write(f'Итоговый z-score: `{result['final_z_score']:.2f}`')

    except MissingPatientFeatures as e:
        st.warning(f'Ошибка в данных пациента ({e})')
    except ValueError:
        st.warning('Неверный формат данных!')
    except PatientDataException:
        st.warning('Произошла непредвиденная ошибка!')
