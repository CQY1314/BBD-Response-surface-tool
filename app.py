import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import plotly.graph_objects as go

st.set_page_config(page_title="BBD响应面工具", layout="wide")
st.title("🧪 BBD三因素响应面分析工具")

# ========== 1. 输入因素名称与水平 ==========
st.subheader("1. 设置三个实验因素")
col1, col2, col3 = st.columns(3)
with col1:
    nameA = st.text_input("因素A名称", value="阿拉伯木聚糖添加浓度")
    A_low = st.number_input("A 低水平(-1)", value=10.0)
    A_mid = st.number_input("A 中水平(0)", value=15.0)
    A_high = st.number_input("A 高水平(+1)", value=20.0)
with col2:
    nameB = st.text_input("因素B名称", value="木聚糖酶添加量")
    B_low = st.number_input("B 低水平(-1)", value=50.0)
    B_mid = st.number_input("B 中水平(0)", value=75.0)
    B_high = st.number_input("B 高水平(+1)", value=100.0)
with col3:
    nameC = st.text_input("因素C名称", value="酶水解温度")
    C_low = st.number_input("C 低水平(-1)", value=40.0)
    C_mid = st.number_input("C 中水平(0)", value=50.0)
    C_high = st.number_input("C 高水平(+1)", value=60.0)

# ========== 重点！！和论文表2试验1~17一一对应的BBD编码矩阵 ==========
bbd_code = np.array([
    [0,  1,  1],
    [1, -1,  0],
    [0,  0,  0],
    [0,  0,  0],
    [-1, 0, -1],
    [-1, 1,  0],
    [0, -1,  1],
    [0,  1, -1],
    [1,  0, -1],
    [1,  0,  1],
    [0,  0,  0],
    [0,  0,  0],
    [1,  1,  0],
    [0,  0,  0],
    [-1,-1,  0],
    [-1, 0,  1],
    [0, -1, -1],
])

# ========== 2. 输入17组响应值 ==========
st.subheader("2. 填入17组实验响应值（得率/指标）")
y_list = []
row_num = 0
for i in range(6):
    c = st.columns(3)
    for j in range(3):
        if row_num < 17:
            val = c[j].number_input(f"实验{row_num+1}", value=20.0, key=f"y{row_num}")
            y_list.append(val)
            row_num += 1

# 组装数据集
df = pd.DataFrame(bbd_code, columns=[nameA, nameB, nameC])
df["响应值Y"] = y_list
st.dataframe(df, use_container_width=True)

run_btn = st.button("✅ 开始拟合模型、计算最优条件、绘制响应面")
if run_btn:
    X_code = bbd_code
    y = np.array(y_list)

    # 二次多项式回归
    poly = PolynomialFeatures(degree=2, include_bias=True)
    X_poly = poly.fit_transform(X_code)
    model = LinearRegression()
    model.fit(X_poly, y)
    y_pred = model.predict(X_poly)
    r2 = r2_score(y, y_pred)

    st.subheader("📊 模型结果")
    st.write(f"决定系数 R² = {r2:.4f}")
    st.write("回归方程系数：")
    coef_names = poly.get_feature_names_out([nameA, nameB, nameC])
    coef_df = pd.DataFrame({"项":coef_names, "系数":model.coef_})
    st.dataframe(coef_df, use_container_width=True)

    # 【修复后的编码转真实值函数】
    def code2real(code_val, low, high):
        # 编码：-1 -> low，+1 -> high，0 -> mid
        mid = (low + high)/2
        step = (high - low)/2
        return mid + code_val * step

    # 网格寻优找编码最优值
    n_grid = 40
    a_grid = np.linspace(-1, 1, n_grid)
    b_grid = np.linspace(-1, 1, n_grid)
    c_grid = np.linspace(-1, 1, n_grid)
    best_y = -np.inf
    best_code = [0,0,0]
    for a in a_grid:
        for b in b_grid:
            for c in c_grid:
                x_in = poly.transform(np.array([[a,b,c]]))
                pred_y = model.predict(x_in)[0]
                if pred_y > best_y:
                    best_y = pred_y
                    best_code = [a,b,c]
    # 编码转真实数值
    A_opt = code2real(best_code[0], A_low, A_high)
    B_opt = code2real(best_code[1], B_low, B_high)
    C_opt = code2real(best_code[2], C_low, C_high)
    st.success(f"🌟 预测最优条件：\n{nameA} = {A_opt:.3f}\n{nameB} = {B_opt:.3f}\n{nameC} = {C_opt:.3f}\n预测响应值Y = {best_y:.3f}")

      # ========== 绘制2张3D响应曲面图 ==========
    # 图1：编码坐标轴（-1 ~ +1）
    st.subheader("📈 图1：编码空间响应面（C固定0水平）")
    aa, bb = np.meshgrid(np.linspace(-1,1,30), np.linspace(-1,1,30))
    cc = np.zeros_like(aa)
    grid_code = np.stack([aa, bb, cc], axis=-1).reshape(-1,3)
    grid_poly = poly.transform(grid_code)
    z_pred = model.predict(grid_poly).reshape(aa.shape)
    fig_code = go.Figure(data=[go.Surface(x=aa, y=bb, z=z_pred, colorscale="Viridis")])
    fig_code.update_layout(
        scene = {
            "xaxis":{"title":nameA+"(编码)", "tickvals":[-1,0,1]},
            "yaxis":{"title":nameB+"(编码)", "tickvals":[-1,0,1]},
            "zaxis":{"title":"得率/%"}
        },
        width=700, height=550
    )
    st.plotly_chart(fig_code, use_container_width=True)

    # 图2：真实物理量坐标轴（和论文图片一样！）
    st.subheader("📈 图2：真实值响应面（C固定中心水平50℃）")
    def code2real_arr(code_arr, low, high):
        mid = (low+high)/2
        step = (high-low)/2
        return mid + code_arr * step
    A_real = code2real_arr(aa, A_low, A_high)
    B_real = code2real_arr(bb, B_low, B_high)
    fig_real = go.Figure(data=[go.Surface(x=A_real, y=B_real, z=z_pred, colorscale="Viridis")])
    fig_real.update_layout(
        scene = {
            "xaxis":{"title":f"{nameA}/(g/L)"},
            "yaxis":{"title":f"{nameB}/(U/g)"},
            "zaxis":{"title":"得率/%"}
        },
        width=700, height=550
    )
    st.plotly_chart(fig_real, use_container_width=True)

