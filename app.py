import streamlit as st
import pandas as pd
import numpy as np
import lightgbm as lgb
import plotly.graph_objects as go

# 页面基本配置
st.set_page_config(
    page_title="临床死亡风险预测系统",
    page_icon="🏥",
    layout="wide"
)

# 1. 加载模型函数
@st.cache_resource
def load_model():
    # 确保您的模型文件名为 best_lgb_model.txt 且位于脚本同级目录
    try:
        model = lgb.Booster(model_file='best_lgb_model.txt')
        return model
    except Exception as e:
        st.error(f"模型加载失败，请检查模型文件路径。错误信息: {e}")
        return None

model = load_model()

# 2. 侧边栏：患者特征输入
st.sidebar.header("📝 患者临床指标输入")
st.sidebar.markdown("请根据患者入ICU后的实际数据进行录入")

def user_input_features():
    # --- 评分与一般资料 ---
    st.sidebar.subheader("评分与一般资料")
    apsiii = st.sidebar.slider('APS III 评分', 0, 300, 60)
    age = st.sidebar.number_input('年龄', 18, 110, 65)
    cerebro_dis = st.sidebar.selectbox('合并脑血管疾病', ['否', '是'])
    
    # --- 生命体征 (下划线已替换为空格) ---
    st.sidebar.subheader("生命体征 (平均值)")
    rr_mean = st.sidebar.slider('呼吸频率 (RR mean)', 10, 50, 20)
    spo2_mean = st.sidebar.slider('血氧饱和度 (SpO2 mean)', 50, 100, 95)
    sbp_mean = st.sidebar.slider('收缩压 (SBP mean)', 50, 200, 110)
    temp_mean = st.sidebar.slider('体温 (Temperature mean)', 34.0, 42.0, 37.0)
    
    # --- 实验室检查 (下划线已替换为空格) ---
    st.sidebar.subheader("实验室检查")
    aniongap_max = st.sidebar.number_input('最大阴离子间隙 (Aniongap max)', 0.0, 50.0, 15.0)
    bun_max = st.sidebar.number_input('最高血尿素氮 (Bun max)', 0, 200, 30)
    sodium_max = st.sidebar.number_input('最高血钠 (Sodium max)', 100, 180, 140)
    glucose_min = st.sidebar.number_input('最低血糖 (Glucose min)', 0, 500, 100)
    bicarbonate_min = st.sidebar.number_input('最低碳酸氢盐 (Bicarbonate min)', 0, 50, 20)
    
    # --- 治疗干预 ---
    st.sidebar.subheader("治疗干预")
    vaso = st.sidebar.selectbox('使用血管加压素', ['否', '是'])
    crrt = st.sidebar.selectbox('使用 CRRT', ['否', '是'])
    sedation = st.sidebar.selectbox('使用镇静镇痛药物', ['否', '是'])

    # 将用户输入封装为字典 (Key 必须与训练时的特征名严格一致)
    # 注意：此处字典的 Key 依然保持模型所需的下划线格式，但在界面展示时已处理
    data = {
        'Age': age, 
        'Cerebrovascular_disease': 1 if cerebro_dis == '是' else 0,
        'SBP_mean': sbp_mean, 
        'RR_mean': rr_mean, 
        'Temperature_mean': temp_mean,
        'SpO2_mean': spo2_mean, 
        'Glucose_min': glucose_min, 
        'Aniongap_max': aniongap_max,
        'Bicarbonate_min': bicarbonate_min, 
        'Bun_max': bun_max, 
        'Sodium_max': sodium_max,
        'Vasopressin': 1 if vaso == '是' else 0, 
        'CRRT': 1 if crrt == '是' else 0,
        'Sedation': 1 if sedation == '是' else 0, 
        'APSIII': apsiii
    }
    features = pd.DataFrame(data, index=[0])
    return features

input_df = user_input_features()

# 3. 主界面布局
st.title("🏥 脓毒症患者住院死亡风险预测")
st.markdown("基于 **LightGBM** 模型开发")
st.markdown("---")

if model is not None:
    left_column, right_column = st.columns([1, 1.2])

    with left_column:
        st.subheader("👤 当前患者特征数据")
        # 对展示的 DataFrame 进行格式化处理：替换下划线并首字母大写
        display_df = input_df.copy().T
        display_df.index = [i.replace('_', ' ') for i in display_df.index]
        st.table(display_df.rename(columns={0: '当前输入值'}))

    with right_column:
        st.subheader("🔮 模型预测结果")
        # 执行模型预测
        prediction_prob = model.predict(input_df)[0]
        
        # 绘制风险仪表盘
        fig = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = prediction_prob * 100,
            number = {'suffix': "%", 'font': {'size': 50}},
            title = {'text': "预测住院死亡风险", 'font': {'size': 24}},
            gauge = {
                'axis': {'range': [0, 100], 'tickwidth': 1},
                'bar': {'color': "rgba(0,0,0,0.6)"},
                'steps' : [
                    {'range': [0, 30], 'color': "#2ecc71"}, # 绿色
                    {'range': [30, 70], 'color': "#f1c40f"}, # 黄色
                    {'range': [70, 100], 'color': "#e74c3c"}], # 红色
                'threshold': {'line': {'color': "black", 'width': 4}, 'thickness': 0.75, 'value': 50}
            }
        ))
        fig.update_layout(height=450, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig, use_container_width=True)
        
        # 结果解读建议
        if prediction_prob > 0.5:
            st.error(f"**高风险提示**：根据模型预测，该患者住院死亡风险较高（{prediction_prob:.1%}）。建议密切监测临床指标。")
        else:
            st.success(f"**低风险参考**：模型预测该患者住院死亡风险较低（{prediction_prob:.1%}）。")

else:
    st.warning("请确保根目录中包含训练好的模型文件 'best_lgb_model.txt'。")

st.markdown("---")
st.caption("免责声明：预测结果仅供临床科研参考，不构成任何形式的医疗建议。具体的医疗决策应由临床医师结合患者实际情况做出。")
