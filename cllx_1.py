import streamlit as st
import sympy as sp
import numpy as np
import plotly.graph_objects as go

# ==========================================
# 1. 核心计算模块 (V3: 全局平衡法支持任意弹簧与超静定)
# ==========================================
def solve_beam(L, E, I, supports, loads):
    x = sp.Symbol('x')
    C3, C4 = sp.symbols('C3 C4')
    symbols_to_solve = [C3, C4]
    q_x = 0
    equations = []

    # 1. 叠加用户外力荷载
    for load in loads:
        if load['type'] == '集中力 (F)':
            q_x += load['value'] * sp.SingularityFunction(x, load['loc'], -1)
        elif load['type'] == '集中力偶 (M)':
            q_x += load['value'] * sp.SingularityFunction(x, load['loc'], -2)
        elif load['type'] == '均布荷载 (q)':
            q_x += load['value'] * (sp.SingularityFunction(x, load['start'], 0) - sp.SingularityFunction(x, load['end'], 0))
        elif load['type'] == '线性分布荷载 (三角)':
            slope = load['value'] / (load['end'] - load['start'])
            q_x += slope * sp.SingularityFunction(x, load['start'], 1)
            q_x -= slope * sp.SingularityFunction(x, load['end'], 1)
            q_x -= load['value'] * sp.SingularityFunction(x, load['end'], 0)

    # 2. 叠加支座反力并准备约束条件 (假设未知反力均为向下/顺时针的正向)
    for i, sup in enumerate(supports):
        loc = sup['loc']
        if sup['type'] == '铰支座 (固定/滑动)':
            R_i = sp.Symbol(f'R_{i}')
            symbols_to_solve.append(R_i)
            q_x += R_i * sp.SingularityFunction(x, loc, -1)
            sup['eq_vars'] = {'y': 0}
            
        elif sup['type'] == '固支座':
            R_i = sp.Symbol(f'R_{i}')
            M_i = sp.Symbol(f'M_{i}')
            symbols_to_solve.extend([R_i, M_i])
            q_x += R_i * sp.SingularityFunction(x, loc, -1) + M_i * sp.SingularityFunction(x, loc, -2)
            sup['eq_vars'] = {'y': 0, 'theta': 0}
            
        elif sup['type'] == '线弹簧支座':
            R_i = sp.Symbol(f'R_{i}')
            symbols_to_solve.append(R_i)
            q_x += R_i * sp.SingularityFunction(x, loc, -1)
            # 变形协调：向下位移 y 导致向上的弹簧弹力 -k*y，所以向下受力 R_i = -k*y -> y = -R_i/k
            sup['eq_vars'] = {'y_expr': - R_i / sup['k']}
            
        elif sup['type'] == '角弹簧支座':
            M_i = sp.Symbol(f'M_{i}')
            symbols_to_solve.append(M_i)
            q_x += M_i * sp.SingularityFunction(x, loc, -2)
            sup['eq_vars'] = {'theta_expr': - M_i / sup['k']}

    # 3. 连续积分 (C1=0, C2=0，由全局平衡接管)
    V_expr = sp.integrate(q_x, x)
    M_expr = sp.integrate(V_expr, x)
    theta_EI_expr = sp.integrate(M_expr, x) + C3
    y_EI_expr = sp.integrate(theta_EI_expr, x) + C4
    EI = E * I

    # 4. 填充支座约束方程
    for sup in supports:
        loc = sup['loc']
        if 'y' in sup['eq_vars']:
            equations.append(sp.Eq(y_EI_expr.subs(x, loc) / EI, sup['eq_vars']['y']))
        if 'theta' in sup['eq_vars']:
            equations.append(sp.Eq(theta_EI_expr.subs(x, loc) / EI, sup['eq_vars']['theta']))
        if 'y_expr' in sup['eq_vars']:
            equations.append(sp.Eq(y_EI_expr.subs(x, loc) / EI, sup['eq_vars']['y_expr']))
        if 'theta_expr' in sup['eq_vars']:
            equations.append(sp.Eq(theta_EI_expr.subs(x, loc) / EI, sup['eq_vars']['theta_expr']))

    # 5. 全局平衡方程 (代替 V(0) 和 M(0) 的边界条件)
    # 在梁的极远处，全梁受力必须平衡
    x_eval = 2 * L
    equations.append(sp.Eq(V_expr.subs(x, x_eval), 0))
    equations.append(sp.Eq(M_expr.subs(x, x_eval), 0))

    # 求解庞大的符号方程组
    constants = sp.solve(equations, symbols_to_solve)
    
    # 极端情况处理：机构不稳（方程无解）
    if not constants:
        raise ValueError("结构几何可变（支座不足），无法求解！请增加支座。")

    # 回代出最终方程
    V_final = V_expr.subs(constants)
    M_final = M_expr.subs(constants)
    y_final = y_EI_expr.subs(constants) / EI
    
    return V_final, M_final, y_final, x

# ==========================================
# 2. Web UI 界面构建 (V3: 动态状态管理)
# ==========================================
st.set_page_config(page_title="梁变形智能计算器", layout="wide")
st.title("📐 梁的内力变形计算与强度校核 (终极版)")

# 初始化 Session State，用于持久化存储动态添加的荷载和支座
if 'supports' not in st.session_state:
    # 默认给一个简支梁的设定作为初始展示
    st.session_state.supports = [{'type': '铰支座 (固定/滑动)', 'loc': 0.0, 'k': 0}, {'type': '铰支座 (固定/滑动)', 'loc': 10.0, 'k': 0}]
if 'loads' not in st.session_state:
    st.session_state.loads = [{'type': '集中力 (F)', 'value': 1000.0, 'loc': 5.0}]

with st.sidebar:
    st.header("1. 梁与截面参数")
    L = st.number_input("梁的长度 L (m)", value=10.0, step=1.0)
    E = st.number_input("弹性模量 E (Pa)", value=2e11, format="%.1e")
    I_z = st.number_input("截面惯性矩 Iz (m^4)", value=1e-4, format="%.1e")
    W_z = st.number_input("抗弯截面系数 Wz (m^3)", value=1e-3, format="%.1e")
    allowable_stress = st.number_input("许用应力 [σ] (MPa)", value=160.0) * 1e6
    allowable_deflection = st.number_input("许用挠度 [w] (mm)", value=20.0) / 1000.0
    
    st.markdown("---")
    st.header("2. 任意支座配置")
    with st.expander("➕ 添加新支座", expanded=True):
        s_type = st.selectbox("支座类型", ["铰支座 (固定/滑动)", "固支座", "线弹簧支座", "角弹簧支座"])
        s_loc = st.number_input("支座位置 a (m)", value=0.0, max_value=float(L))
        s_k = 0.0
        if "弹簧" in s_type:
            s_k = st.number_input("弹簧刚度 k", value=1e6, format="%.1e")
        if st.button("确认添加支座"):
            st.session_state.supports.append({'type': s_type, 'loc': s_loc, 'k': s_k})
            st.rerun()
            
    # 展示当前支座列表并提供清空按钮
    for i, sup in enumerate(st.session_state.supports):
        st.caption(f"🛡️ {sup['type']} @ {sup['loc']}m" + (f" (k={sup['k']:.1e})" if sup['k']>0 else ""))
    if st.button("🗑️ 清空所有支座"):
        st.session_state.supports = []
        st.rerun()

    st.markdown("---")
    st.header("3. 任意荷载配置")
    with st.expander("➕ 添加新荷载", expanded=True):
        l_type = st.selectbox("荷载类型", ["集中力 (F)", "均布荷载 (q)", "线性分布荷载 (三角)", "集中力偶 (M)"])
        if l_type == "集中力 (F)":
            l_val = st.number_input("力大小 (N) [向下为正]", value=1000.0)
            l_loc = st.number_input("作用位置 (m) ", value=L/2)
            if st.button("确认添加荷载 "):
                st.session_state.loads.append({'type': l_type, 'value': l_val, 'loc': l_loc})
                st.rerun()
        elif l_type == "均布荷载 (q)":
            l_val = st.number_input("集度 (N/m) [向下为正]", value=500.0)
            l_start = st.number_input("起点 (m) ", value=0.0)
            l_end = st.number_input("终点 (m) ", value=L)
            if st.button("确认添加荷载 "):
                st.session_state.loads.append({'type': l_type, 'value': l_val, 'start': l_start, 'end': l_end})
                st.rerun()
        elif l_type == "线性分布荷载 (三角)":
            l_val = st.number_input("最大集度 (N/m)", value=500.0)
            l_start = st.number_input(" 起点 (m)", value=0.0)
            l_end = st.number_input(" 终点 (m)", value=L)
            if st.button("确认添加荷载 "):
                st.session_state.loads.append({'type': l_type, 'value': l_val, 'start': l_start, 'end': l_end})
                st.rerun()
        elif l_type == "集中力偶 (M)":
            l_val = st.number_input("力偶大小 (N·m)", value=1000.0)
            l_loc = st.number_input("作用位置 (m)  ", value=L/2)
            if st.button("确认添加荷载 "):
                st.session_state.loads.append({'type': l_type, 'value': l_val, 'loc': l_loc})
                st.rerun()
                
    for i, load in enumerate(st.session_state.loads):
        if 'loc' in load:
            st.caption(f"⬇️ {load['type']} | {load['value']} @ {load['loc']}m")
        else:
            st.caption(f"⬇️ {load['type']} | {load['value']} [{load['start']}m -> {load['end']}m]")
    if st.button("🗑️ 清空所有荷载"):
        st.session_state.loads = []
        st.rerun()

# --- 主界面计算与绘图 ---
st.info("提示：请在左侧边栏配置梁的支座和荷载。支持超静定结构和弹簧组合！配置完成后点击下方按钮计算。")

if st.button("🚀 执行解析与图表绘制", type="primary", use_container_width=True):
    if len(st.session_state.supports) == 0:
        st.error("计算失败：当前梁没有配置任何支座，无法保持平衡！请至少添加支座。")
    else:
        try:
            with st.spinner("SymPy 符号引擎正在构建方程组..."):
                V_sym, M_sym, y_sym, x_sym = solve_beam(L, E, I_z, st.session_state.supports, st.session_state.loads)
            
            x_vals = np.linspace(0, L, 500)
            V_func = sp.lambdify(x_sym, V_sym, modules=['numpy', 'sympy'])
            M_func = sp.lambdify(x_sym, M_sym, modules=['numpy', 'sympy'])
            y_func = sp.lambdify(x_sym, y_sym, modules=['numpy', 'sympy'])
            
            V_vals = np.ones_like(x_vals) * V_func(x_vals) if np.isscalar(V_func(x_vals)) else V_func(x_vals)
            M_vals = np.ones_like(x_vals) * M_func(x_vals) if np.isscalar(M_func(x_vals)) else M_func(x_vals)
            y_vals = np.ones_like(x_vals) * y_func(x_vals) if np.isscalar(y_func(x_vals)) else y_func(x_vals)
            
            st.subheader("📊 内力与变形图")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                fig_V = go.Figure(go.Scatter(x=x_vals, y=V_vals, fill='tozeroy', marker_color='orange'))
                fig_V.update_layout(title="剪力图 (Fs-x)", xaxis_title="x (m)", yaxis_title="剪力 Fs (N)")
                st.plotly_chart(fig_V, use_container_width=True)
                
            with col2:
                fig_M = go.Figure(go.Scatter(x=x_vals, y=M_vals, fill='tozeroy', marker_color='royalblue'))
                fig_M.update_layout(title="弯矩图 (M-x)", xaxis_title="x (m)", yaxis_title="弯矩 M (N·m)")
                st.plotly_chart(fig_M, use_container_width=True)
                
            with col3:
                fig_y = go.Figure(go.Scatter(x=x_vals, y=y_vals, line=dict(color='firebrick', width=3)))
                fig_y.update_layout(title="挠曲线图 (w-x)", xaxis_title="x (m)", yaxis_title="挠度 w (m)")
                fig_y.update_yaxes(autorange="reversed")
                st.plotly_chart(fig_y, use_container_width=True)
                
            st.subheader("🛡️ 强度与刚度校核报告")
            max_M = float(np.max(np.abs(M_vals)))
            max_w = float(np.max(np.abs(y_vals)))
            max_stress = max_M / W_z
            
            col_chk1, col_chk2 = st.columns(2)
            with col_chk1:
                st.markdown("#### 正应力强度校核")
                st.write(rf"最大弯矩 $|M_{{max}}| = {max_M:.2f}$ N·m")
                st.write(rf"最大正应力 $\sigma_{{max}} = \frac{{M_{{max}}}}{{W_z}} = {max_stress/1e6:.2f}$ MPa")
                if max_stress <= allowable_stress:
                    st.success(rf"✅ 满足强度要求 ($\sigma_{{max}} \le [\sigma]$)")
                else:
                    st.error(rf"❌ 不满足强度要求 ($\sigma_{{max}} > [\sigma]$)")
                    
            with col_chk2:
                st.markdown("#### 变形刚度校核")
                st.write(rf"最大挠度 $|w_{{max}}| = {max_w * 1000:.2f}$ mm")
                if max_w <= allowable_deflection:
                    st.success(rf"✅ 满足刚度要求 ($w_{{max}} \le [w]$)")
                else:
                    st.error(rf"❌ 不满足刚度要求 ($w_{{max}} > [w]$)")

        except ValueError as ve:
            st.error(f"力学计算异常: {ve}")
        except Exception as e:
            st.error(f"代码执行异常: {e} | 请检查是否将支座或荷载放在了梁长之外。")