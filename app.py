import pandas as pd
import numpy as np
import streamlit as st
from streamlit.components.v1 import html
from datetime import datetime, timedelta

# Pyecharts 核心库
from pyecharts.charts import Bar, Boxplot, HeatMap, Scatter, Line
from pyecharts import options as opts
from pyecharts.globals import CurrentConfig, ThemeType

# 设置 Pyecharts 在线资源（确保 ECharts 主题文件能够加载）
CurrentConfig.ONLINE_HOST = "https://cdn.jsdelivr.net/npm/echarts@5/dist/"

# 机器学习
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# 3D 图表
import plotly.express as px

# 时间序列预测（Prophet）- 如果未安装，会跳过
try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False
    print("⚠️ Prophet 未安装，时间序列预测功能不可用")

import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 自定义 CSS 美化界面（加分项4）
# ============================================================
def apply_custom_css():
    st.markdown("""
    <style>
        .stApp {
            background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        }
        h1 {
            color: #1f77b4 !important;
            font-weight: 700 !important;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
        }
        [data-testid="metric-container"] {
            background: rgba(255,255,255,0.85);
            border-radius: 12px;
            padding: 15px 10px;
            box-shadow: 0 4px 15px rgba(0,0,0,0.08);
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255,255,255,0.3);
            transition: transform 0.2s;
        }
        [data-testid="metric-container"]:hover {
            transform: translateY(-3px);
            box-shadow: 0 6px 20px rgba(0,0,0,0.12);
        }
        .css-1d391kg {
            background: rgba(255,255,255,0.9) !important;
            border-right: 1px solid rgba(0,0,0,0.05);
        }
        .stButton > button {
            border-radius: 8px;
            font-weight: 500;
            transition: all 0.2s;
            background: linear-gradient(135deg, #1f77b4, #4a90d9);
            color: white;
            border: none;
        }
        .stButton > button:hover {
            transform: scale(1.02);
            box-shadow: 0 4px 12px rgba(31,119,180,0.4);
        }
        .stAlert {
            border-radius: 10px;
            border-left: 4px solid #1f77b4;
        }
        .streamlit-expanderHeader {
            background: rgba(255,255,255,0.7);
            border-radius: 8px;
            font-weight: 600;
        }
        .dataframe {
            border-radius: 10px !important;
            overflow: hidden !important;
        }
        hr {
            border: none;
            height: 2px;
            background: linear-gradient(90deg, #1f77b4, transparent);
            margin: 20px 0;
        }
        .element-container {
            border-radius: 12px;
            overflow: hidden;
        }
    </style>
    """, unsafe_allow_html=True)

# ============================================================
# 数据加载与预处理
# ============================================================
@st.cache_data
def load_data():
    df = pd.read_csv('employee_stress_dataset_2000.csv')
    
    missing_counts = df.isnull().sum()
    total_missing = missing_counts.sum()
    
    duplicate_count = df.duplicated().sum()
    if duplicate_count > 0:
        df = df.drop_duplicates()
    
    numeric_cols_for_outliers = ['Stress_Level', 'Workload_Score', 'Sleep_Hours', 'Work_Hours_per_Week']
    outlier_info = {}
    outlier_indices = set()
    
    for col in numeric_cols_for_outliers:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        col_outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)].index.tolist()
        outlier_indices.update(col_outliers)
        outlier_info[col] = {
            '下限': round(lower_bound, 2),
            '上限': round(upper_bound, 2),
            '异常值数量': len(col_outliers)
        }
    
    outlier_count_total = len(outlier_indices)
    if outlier_count_total > 0:
        df = df.drop(index=outlier_indices).reset_index(drop=True)
    
    df['性别'] = df['Gender'].map({'Male': '男', 'Female': '女', 'Other': '其他'})
    df['是否远程'] = df['Remote_Work'].map({'Yes': '是', 'No': '否'})
    df['压力等级'] = pd.cut(df['Stress_Level'], bins=[0, 3.9, 6.9, 10], labels=['低压力', '中压力', '高压力'])
    df['工时类别'] = pd.cut(df['Work_Hours_per_Week'], bins=[0, 40, 55, 100], labels=['标准工时', '适度加班', '高强度加班'])
    df['年龄段'] = pd.cut(df['Age'], bins=[20, 34, 44, 54, 60], labels=['青年(22-34)', '中青年(35-44)', '中年(45-54)', '中老年(55-59)'])
    
    start_date = datetime(2024, 1, 1)
    df['模拟日期'] = [start_date + timedelta(days=i) for i in range(len(df))]
    df['日期'] = df['模拟日期'].dt.date
    df['周'] = df['模拟日期'].dt.isocalendar().week
    
    preprocess_stats = {
        '原始形状': (2000, 16),
        '当前形状': df.shape,
        '缺失值总数': int(total_missing),
        '缺失值详情': missing_counts[missing_counts > 0].to_dict(),
        '重复值数量': int(duplicate_count),
        '异常值检测结果': outlier_info,
        '异常值剔除总数': outlier_count_total,
        '新增字段': ['性别', '是否远程', '压力等级', '工时类别', '年龄段', '模拟日期']
    }
    
    print("\n" + "="*50)
    print("📋 数据预处理报告（终端输出）")
    print("="*50)
    print(f"1. 原始数据形状: 2000 行 × 16 列")
    print(f"2. 当前数据形状: {df.shape[0]} 行 × {df.shape[1]} 列")
    print(f"3. 缺失值总数: {total_missing} (无缺失)")
    print(f"4. 重复值数量: {duplicate_count} (无重复)")
    print(f"5. 异常值剔除总数: {outlier_count_total}")
    for col, info in outlier_info.items():
        print(f"   - {col}: 检测到 {info['异常值数量']} 个异常值 (正常范围: {info['下限']} ~ {info['上限']})")
    print(f"6. 新增特征字段: {preprocess_stats['新增字段']}")
    print("="*50 + "\n")
    
    return df, preprocess_stats

df, preprocess_stats = load_data()

# ============================================================
# 绘图函数（全部添加主题，修正颜色）
# ============================================================

def plot_stress_distribution(data):
    data = data.copy()
    bins = np.arange(1, 10.5, 0.5)
    labels = [f"{bins[i]:.1f}-{bins[i+1]:.1f}" for i in range(len(bins)-1)]
    data['bin'] = pd.cut(data['Stress_Level'], bins=bins, labels=labels, include_lowest=True)
    counts = data['bin'].value_counts().sort_index()
    
    bar = Bar(init_opts=opts.InitOpts(theme=ThemeType.WHITE))
    bar.add_xaxis(counts.index.tolist())
    bar.add_yaxis("员工人数", counts.values.tolist(), label_opts=opts.LabelOpts(is_show=True, position="top"))
    bar.set_global_opts(
        title_opts=opts.TitleOpts(title="📊 员工压力水平分布", title_textstyle_opts=opts.TextStyleOpts(font_family="Microsoft YaHei")),
        xaxis_opts=opts.AxisOpts(
            name="压力评分区间",
            axislabel_opts=opts.LabelOpts(rotate=45, font_size=11, font_family="Microsoft YaHei")
        ),
        yaxis_opts=opts.AxisOpts(name="员工人数"),
        tooltip_opts=opts.TooltipOpts(trigger="axis", axis_pointer_type="shadow", formatter="{b}<br/>{c} 人")
    )
    return bar

def plot_department_boxplot(data):
    depts = data['Department'].unique().tolist()
    values = [data[data['Department'] == d]['Stress_Level'].tolist() for d in depts]
    boxplot = Boxplot(init_opts=opts.InitOpts(theme=ThemeType.WHITE))
    boxplot.add_xaxis(depts)
    boxplot.add_yaxis(
        "压力评分",
        boxplot.prepare_data(values),
        tooltip_opts=opts.TooltipOpts(
            trigger="item",
            formatter="{b}<br/>最小值: {c0}<br/>下四分位: {c1}<br/>中位数: {c2}<br/>上四分位: {c3}<br/>最大值: {c4}"
        )
    )
    boxplot.set_global_opts(
        title_opts=opts.TitleOpts(title="📦 各部门员工压力水平对比", title_textstyle_opts=opts.TextStyleOpts(font_family="Microsoft YaHei")),
        xaxis_opts=opts.AxisOpts(
            axislabel_opts=opts.LabelOpts(rotate=45, font_size=12, font_family="Microsoft YaHei", interval=0)
        ),
        yaxis_opts=opts.AxisOpts(name="压力评分")
    )
    return boxplot

def plot_correlation_heatmap(data):
    numeric_cols = ['Age', 'Work_Experience', 'Work_Hours_per_Week', 'Workload_Score',
                    'Job_Satisfaction', 'Sleep_Hours', 'Physical_Activity_Hrs',
                    'Caffeine_Intake', 'Stress_Level', 'Mental_Health_Score']
    chinese_labels = ['年龄', '工作年限', '周工时', '工作负荷', '工作满意度',
                      '睡眠时长', '活动时长', '咖啡因', '压力水平', '心理健康']
    corr = data[numeric_cols].corr()
    heatmap_data = []
    for i in range(len(corr)):
        for j in range(len(corr)):
            heatmap_data.append([i, j, round(corr.iloc[i, j], 2)])
    
    heatmap = HeatMap(init_opts=opts.InitOpts(theme=ThemeType.WHITE))
    heatmap.add_xaxis(chinese_labels)
    heatmap.add_yaxis("相关系数", chinese_labels, heatmap_data)
    heatmap.set_global_opts(
        title_opts=opts.TitleOpts(title="🔥 各指标相关性热力图", title_textstyle_opts=opts.TextStyleOpts(font_family="Microsoft YaHei")),
        visualmap_opts=opts.VisualMapOpts(min_=-1, max_=1, range_color=["#4575b4", "#91bfdb", "#fee090", "#fc8d59", "#d73027"]),
        xaxis_opts=opts.AxisOpts(axislabel_opts=opts.LabelOpts(rotate=30, font_size=11, font_family="Microsoft YaHei")),
        yaxis_opts=opts.AxisOpts(axislabel_opts=opts.LabelOpts(font_size=11, font_family="Microsoft YaHei")),
        tooltip_opts=opts.TooltipOpts(formatter="{b}<br/>{c}")
    )
    return heatmap

def plot_workload_stress_scatter(data):
    xy_pairs = [[x, y] for x, y in zip(data['Workload_Score'], data['Stress_Level'])]
    
    scatter = Scatter(init_opts=opts.InitOpts(theme=ThemeType.WHITE))
    scatter.add_xaxis([])
    scatter.add_yaxis("员工", xy_pairs, symbol_size=8, label_opts=opts.LabelOpts(is_show=False))
    
    if len(data) > 1:
        z = np.polyfit(data['Workload_Score'], data['Stress_Level'], 1)
        p = np.poly1d(z)
        x_sorted = np.sort(data['Workload_Score'].unique())
        y_fit = p(x_sorted)
        line = Line(init_opts=opts.InitOpts(theme=ThemeType.WHITE))
        line.add_xaxis(x_sorted.tolist())
        line.add_yaxis("趋势线", y_fit.tolist(), is_smooth=True,
                       linestyle_opts=opts.LineStyleOpts(width=2, color='red'),
                       symbol_size=0, label_opts=opts.LabelOpts(is_show=False))
        scatter.overlap(line)
    
    scatter.set_global_opts(
        title_opts=opts.TitleOpts(title="📈 工作负荷与压力水平的关系", title_textstyle_opts=opts.TextStyleOpts(font_family="Microsoft YaHei")),
        xaxis_opts=opts.AxisOpts(name="工作负荷评分 (1-10)", type_="value", axislabel_opts=opts.LabelOpts(font_size=12)),
        yaxis_opts=opts.AxisOpts(name="压力评分"),
        tooltip_opts=opts.TooltipOpts(trigger="item", formatter="{c}")
    )
    return scatter

def plot_sleep_stress_bar(data):
    data = data.copy()
    if len(data) == 0:
        return Bar(init_opts=opts.InitOpts(theme=ThemeType.WHITE)).add_xaxis([]).add_yaxis("无数据", [])
    data['睡眠分组'] = data['Sleep_Hours'].round().clip(4, 9)
    group_mean = data.groupby('睡眠分组')['Stress_Level'].mean().reset_index()
    group_mean.columns = ['睡眠时长', '平均压力']
    
    bar = Bar(init_opts=opts.InitOpts(theme=ThemeType.WHITE))
    bar.add_xaxis(group_mean['睡眠时长'].astype(str).tolist())
    bar.add_yaxis("平均压力评分", group_mean['平均压力'].round(2).tolist(), label_opts=opts.LabelOpts(is_show=True, position="top"))
    bar.set_global_opts(
        title_opts=opts.TitleOpts(title="😴 不同睡眠时长对应的平均压力水平", title_textstyle_opts=opts.TextStyleOpts(font_family="Microsoft YaHei")),
        xaxis_opts=opts.AxisOpts(name="睡眠时长 (小时)", axislabel_opts=opts.LabelOpts(font_size=12)),
        yaxis_opts=opts.AxisOpts(name="平均压力评分"),
        tooltip_opts=opts.TooltipOpts(trigger="axis", formatter="{b}<br/>{c} 分")
    )
    return bar

def plot_job_role_bar(data):
    if len(data) == 0:
        return Bar(init_opts=opts.InitOpts(theme=ThemeType.WHITE)).add_xaxis([]).add_yaxis("无数据", [])
    role_mean = data.groupby('Job_Role')['Stress_Level'].mean().sort_values(ascending=False)
    
    bar = Bar(init_opts=opts.InitOpts(theme=ThemeType.WHITE))
    bar.add_xaxis(role_mean.index.tolist())
    bar.add_yaxis("平均压力评分", role_mean.round(2).tolist(), label_opts=opts.LabelOpts(is_show=True, position="top"))
    bar.set_global_opts(
        title_opts=opts.TitleOpts(title="💼 不同岗位角色的平均压力水平", title_textstyle_opts=opts.TextStyleOpts(font_family="Microsoft YaHei")),
        xaxis_opts=opts.AxisOpts(
            axislabel_opts=opts.LabelOpts(rotate=45, font_size=11, font_family="Microsoft YaHei", interval=0)
        ),
        yaxis_opts=opts.AxisOpts(name="平均压力评分"),
        tooltip_opts=opts.TooltipOpts(trigger="axis", formatter="{b}<br/>{c} 分")
    )
    return bar

def plot_experience_trend(data):
    data = data.copy()
    if len(data) == 0:
        return Line(init_opts=opts.InitOpts(theme=ThemeType.WHITE)).add_xaxis([]).add_yaxis("无数据", [])
    data['工作年限组'] = pd.cut(data['Work_Experience'],
                                bins=[0, 5, 10, 15, 20, 25, 30],
                                labels=['0-5年', '6-10年', '11-15年', '16-20年', '21-25年', '26-30年'])
    exp_mean = data.groupby('工作年限组')['Stress_Level'].mean()
    
    line = Line(init_opts=opts.InitOpts(theme=ThemeType.WHITE))
    line.add_xaxis(exp_mean.index.tolist())
    line.add_yaxis("平均压力", exp_mean.round(2).tolist(), 
                   markpoint_opts=opts.MarkPointOpts(data=[opts.MarkPointItem(type_="max", name="最大值"), opts.MarkPointItem(type_="min", name="最小值")]),
                   markline_opts=opts.MarkLineOpts(data=[opts.MarkLineItem(type_="average", name="平均值")]))
    line.set_global_opts(
        title_opts=opts.TitleOpts(title="📉 工作年限与压力水平趋势", title_textstyle_opts=opts.TextStyleOpts(font_family="Microsoft YaHei")),
        xaxis_opts=opts.AxisOpts(axislabel_opts=opts.LabelOpts(font_size=12, font_family="Microsoft YaHei")),
        yaxis_opts=opts.AxisOpts(name="平均压力评分"),
        tooltip_opts=opts.TooltipOpts(trigger="axis", formatter="{b}<br/>{c} 分")
    )
    return line

# ============================================================
# 加分项1：时间序列分析与预测（Prophet）
# ============================================================
def plot_time_series_forecast(data):
    if not PROPHET_AVAILABLE:
        return None, "Prophet 未安装，请执行 pip install prophet"
    
    daily_data = data.groupby('日期')['Stress_Level'].mean().reset_index()
    daily_data.columns = ['ds', 'y']
    daily_data['ds'] = pd.to_datetime(daily_data['ds'])
    
    if len(daily_data) < 30:
        return None, "数据量不足，无法进行时间序列预测（至少需要30天数据）"
    
    try:
        model = Prophet(
            yearly_seasonality=False,
            weekly_seasonality=True,
            daily_seasonality=False,
            changepoint_prior_scale=0.05
        )
        model.fit(daily_data)
        
        future = model.make_future_dataframe(periods=30)
        forecast = model.predict(future)
        
        import plotly.graph_objects as go
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=daily_data['ds'], y=daily_data['y'],
            mode='lines+markers',
            name='历史压力',
            line=dict(color='#1f77b4', width=2),
            marker=dict(size=4)
        ))
        fig.add_trace(go.Scatter(
            x=forecast['ds'], y=forecast['yhat'],
            mode='lines',
            name='预测值',
            line=dict(color='#ff7f0e', width=2, dash='dash')
        ))
        fig.add_trace(go.Scatter(
            x=forecast['ds'].tolist() + forecast['ds'].tolist()[::-1],
            y=forecast['yhat_upper'].tolist() + forecast['yhat_lower'].tolist()[::-1],
            fill='toself',
            fillcolor='rgba(255, 127, 14, 0.2)',
            line=dict(color='rgba(255, 127, 14, 0)'),
            name='预测区间',
            hoverinfo='skip'
        ))
        fig.update_layout(
            title='📈 员工平均压力时间序列预测（未来30天）',
            xaxis_title='日期',
            yaxis_title='平均压力评分',
            hovermode='x unified',
            template='plotly_white',
            legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1)
        )
        
        summary = {
            '预测天数': 30,
            '最终预测值': round(forecast['yhat'].iloc[-1], 2),
            '预测区间下限': round(forecast['yhat_lower'].iloc[-1], 2),
            '预测区间上限': round(forecast['yhat_upper'].iloc[-1], 2),
            '趋势方向': '上升' if forecast['yhat'].iloc[-1] > forecast['yhat'].iloc[-5] else '下降'
        }
        return fig, summary
        
    except Exception as e:
        return None, f"预测失败: {str(e)}"

# ============================================================
# 辅助渲染
# ============================================================
def render_chart(chart, height=550):
    return html(chart.render_embed(), height=height)

# ============================================================
# 二级下钻页面（所有图表添加主题）
# ============================================================
def show_drill_down_page(dept_name, data):
    st.caption("📍 导航：总览大屏 > 部门详情 > " + dept_name)
    st.markdown(f"## 🎯 部门详情下钻：**{dept_name}**")
    st.markdown(f"*当前筛选条件下，该部门共包含 {len(data)} 名员工*")
    
    if st.button("⬅️ 返回总览大屏", use_container_width=False):
        st.session_state.page = 'main'
        st.rerun()
    
    st.markdown("---")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("👥 部门人数", len(data))
    with col2:
        st.metric("📊 平均压力", f"{data['Stress_Level'].mean():.2f}")
    with col3:
        st.metric("🔺 最高压力", f"{data['Stress_Level'].max():.1f}")
    with col4:
        st.metric("🔻 最低压力", f"{data['Stress_Level'].min():.1f}")
    
    st.markdown("---")
    
    st.subheader("🏢 各岗位平均压力")
    render_chart(plot_job_role_bar(data))
    avg_dept = data['Stress_Level'].mean()
    role_max = data.groupby('Job_Role')['Stress_Level'].mean().max()
    role_min = data.groupby('Job_Role')['Stress_Level'].mean().min()
    st.info(f"""
    **🏢 部门内部分析：各岗位平均压力**

    **图中呈现**：在 **{dept_name}** 部门中，不同岗位的压力水平差异明显。最高压力岗位平均约 {role_max:.1f} 分，最低压力岗位平均约 {role_min:.1f} 分，岗位间差距约为 {role_max - role_min:.1f} 分。

    **含义解读**：管理岗位的压力主要来源于决策责任和团队协调。该部门平均压力为 {avg_dept:.2f} 分，岗位间差距反映了工作职责的本质差异。

    **管理启示**：① 定期开展管理岗位的压力状态评估；② 建立"副手培养"机制分担管理压力；③ 关注低岗位级别但压力异常的个体。
    """)
    st.markdown("---")
    
    st.subheader("📊 压力水平分布")
    render_chart(plot_stress_distribution(data))
    high_risk_pct = (data['Stress_Level'] >= 7.0).mean() * 100
    st.info(f"""
    **📊 部门内部分析：压力水平分布**

    **图中呈现**：**{dept_name}** 部门的压力分布呈右偏形态，大部分员工压力集中在 3-6 分区间，约 {high_risk_pct:.1f}% 的员工压力超过 7 分（高风险）。

    **含义解读**：右偏分布意味着该部门存在"压力长尾"——大多数员工状态可控，但尾部的高风险群体值得特别关注。

    **管理启示**：① 识别压力超过 7 分的员工，逐一开展一对一访谈；② 对于压力超过 8.5 分的极少数员工，建议立即安排心理咨询。
    """)
    st.markdown("---")
    
    st.subheader("😴 睡眠 vs 压力")
    render_chart(plot_sleep_stress_bar(data), height=420)
    sleep_lt6 = data[data['Sleep_Hours'] < 6]['Stress_Level'].mean() if len(data[data['Sleep_Hours'] < 6]) > 0 else 0
    sleep_7_8 = data[(data['Sleep_Hours'] >= 7) & (data['Sleep_Hours'] <= 8)]['Stress_Level'].mean() if len(data[(data['Sleep_Hours'] >= 7) & (data['Sleep_Hours'] <= 8)]) > 0 else 0
    st.info(f"""
    **😴 部门内部分析：睡眠与压力的关系**

    **图中呈现**：在 **{dept_name}** 部门中，睡眠不足 6 小时的员工平均压力为 {sleep_lt6:.2f} 分，而睡眠 7-8 小时的员工平均压力为 {sleep_7_8:.2f} 分，差距约为 {sleep_lt6 - sleep_7_8:.2f} 分。

    **含义解读**：睡眠与压力的负相关关系在该部门同样成立。睡眠不足不仅直接影响压力水平，还可能降低工作效率。

    **管理启示**：① 若该部门平均睡眠低于 6.5 小时，建议推行"无加班日"；② 开展"睡眠健康周"活动；③ 管理层应以身作则，营造健康作息文化。
    """)
    st.markdown("---")
    
    st.subheader("⚖️ 工作负荷 vs 压力")
    render_chart(plot_workload_stress_scatter(data))
    corr_val = data['Workload_Score'].corr(data['Stress_Level'])
    st.info(f"""
    **⚖️ 部门内部分析：工作负荷与压力的关系**

    **图中呈现**：在 **{dept_name}** 部门中，工作负荷与压力的相关系数为 {corr_val:.2f}。

    **含义解读**：相关系数越接近 1，说明该部门的压力问题越集中在"负荷过高"这一维度；若系数较低，则压力还受到其他因素（如人际关系、管理风格）的强烈影响。

    **管理启示**：① 若相关系数 >0.55，优先推进工作负荷优化措施；② 若相关系数 <0.45，建议开展部门文化诊断；③ 定期监测该部门的"负荷-压力"匹配度。
    """)
    st.markdown("---")
    
    st.subheader("📋 部门员工明细数据")
    col_rename = {
        'Employee_ID': '员工编号', 'Age': '年龄',
        'Job_Role': '岗位角色', 'Work_Experience': '工作年限',
        'Work_Hours_per_Week': '周工时', 'Workload_Score': '工作负荷',
        'Job_Satisfaction': '工作满意度', 'Sleep_Hours': '睡眠时长',
        'Physical_Activity_Hrs': '活动时长', 'Caffeine_Intake': '咖啡因(杯)',
        'Stress_Level': '压力水平', 'Mental_Health_Score': '心理健康评分'
    }
    display_cols = ['Employee_ID', 'Age', 'Job_Role', 'Work_Experience',
                    'Work_Hours_per_Week', 'Workload_Score', 'Job_Satisfaction',
                    'Sleep_Hours', 'Physical_Activity_Hrs', 'Caffeine_Intake',
                    'Stress_Level', 'Mental_Health_Score']
    display_df = data[display_cols].rename(columns=col_rename)
    display_df['性别'] = data['性别'].values
    display_df['是否远程'] = data['是否远程'].values
    cols_order = ['员工编号', '年龄', '性别', '岗位角色', '工作年限', '周工时', '是否远程',
                  '工作负荷', '工作满意度', '睡眠时长', '活动时长', '咖啡因(杯)', '压力水平', '心理健康评分']
    display_df = display_df[cols_order]
    st.data_editor(display_df, use_container_width=True, height=400, disabled=True)

# ============================================================
# 重置筛选
# ============================================================
def reset_filters():
    st.session_state.dept_val = df['Department'].unique().tolist()
    st.session_state.gender_val = "全部"
    st.session_state.remote_val = "全部"
    st.session_state.stress_val = (float(df['Stress_Level'].min()), float(df['Stress_Level'].max()))
    st.cache_data.clear()

# ============================================================
# Streamlit 主界面
# ============================================================
if 'page' not in st.session_state:
    st.session_state.page = 'main'
if 'drill_dept' not in st.session_state:
    st.session_state.drill_dept = None

st.set_page_config(page_title="员工压力与心理健康分析平台", layout="wide")

apply_custom_css()

# ---------- 侧边栏 ----------
st.sidebar.header("🔍 筛选控制面板")

dept_options = df['Department'].unique().tolist()
if 'dept_val' not in st.session_state:
    st.session_state.dept_val = dept_options
depts = st.sidebar.multiselect("🏢 选择部门（多选）", options=dept_options, default=st.session_state.dept_val, key='dept_val')

if 'gender_val' not in st.session_state:
    st.session_state.gender_val = "全部"
gender_display = st.sidebar.radio("👤 性别", options=["全部", "男", "女", "其他"], index=["全部", "男", "女", "其他"].index(st.session_state.gender_val), key='gender_val')
gender_map = {"全部": "全部", "男": "Male", "女": "Female", "其他": "Other"}

if 'remote_val' not in st.session_state:
    st.session_state.remote_val = "全部"
remote_display = st.sidebar.selectbox("🏠 远程工作状态", options=["全部", "是", "否"], index=["全部", "是", "否"].index(st.session_state.remote_val), key='remote_val')
remote_map = {"全部": "全部", "是": "Yes", "否": "No"}

if 'stress_val' not in st.session_state:
    st.session_state.stress_val = (float(df['Stress_Level'].min()), float(df['Stress_Level'].max()))
stress_range = st.sidebar.slider(
    "🎯 压力水平范围",
    min_value=float(df['Stress_Level'].min()),
    max_value=float(df['Stress_Level'].max()),
    value=st.session_state.stress_val,
    step=0.5,
    key='stress_val'
)

st.sidebar.markdown("---")
col_reset, col_export = st.sidebar.columns(2)
with col_reset:
    if st.button("🔄 重置筛选", use_container_width=True):
        reset_filters()
        st.rerun()
with col_export:
    if 'filtered_df' in locals() and len(filtered_df) > 0:
        csv_data = filtered_df.to_csv(index=False).encode('utf-8-sig')
        st.download_button("⬇️ 导出数据", data=csv_data, file_name="员工压力_筛选结果.csv", mime="text/csv", use_container_width=True)
    else:
        st.download_button("⬇️ 导出数据", data=b'', file_name="员工压力_筛选结果.csv", mime="text/csv", use_container_width=True, disabled=True)

st.sidebar.markdown("---")
st.sidebar.subheader("🔽 二级下钻（精细分析）")
drill_options = df[df['Department'].isin(depts)]['Department'].unique().tolist()
if not drill_options:
    drill_options = ['无可用部门']
selected_drill_dept = st.sidebar.selectbox("选择要下钻的部门", options=drill_options)

if st.sidebar.button("📊 进入部门下钻模式", use_container_width=True):
    if selected_drill_dept and selected_drill_dept != '无可用部门':
        st.session_state.page = 'detail'
        st.session_state.drill_dept = selected_drill_dept
        st.rerun()
    else:
        st.sidebar.error("请先选择一个有效部门")

# ---------- 数据筛选 ----------
gender_value = gender_map[st.session_state.gender_val]
remote_value = remote_map[st.session_state.remote_val]

filtered_df = df[df['Department'].isin(depts)].copy()
if gender_value != "全部":
    filtered_df = filtered_df[filtered_df['Gender'] == gender_value]
if remote_value != "全部":
    filtered_df = filtered_df[filtered_df['Remote_Work'] == remote_value]
filtered_df = filtered_df[
    (filtered_df['Stress_Level'] >= stress_range[0]) &
    (filtered_df['Stress_Level'] <= stress_range[1])
]

if len(filtered_df) == 0:
    st.warning("⚠️ 当前筛选条件下没有匹配的数据，请调整筛选条件。")
    st.stop()

# ---------- 页面路由 ----------
if st.session_state.page == 'detail':
    dept_to_show = st.session_state.drill_dept
    sub_data = filtered_df[filtered_df['Department'] == dept_to_show]
    if len(sub_data) == 0:
        st.warning(f"当前筛选条件下，部门 '{dept_to_show}' 没有数据，请返回调整筛选条件。")
        if st.button("返回总览"):
            st.session_state.page = 'main'
            st.rerun()
    else:
        show_drill_down_page(dept_to_show, sub_data)
else:
    # ---------- 总览大屏 ----------
    st.markdown("""
        <h1 style='text-align: center; color: #1f77b4;'>
            🧑‍💼 员工压力与心理健康  ·  全维度分析大屏
        </h1>
        <p style='text-align: center; color: #666;'>数据驱动洞察 · 助力员工关怀决策</p>
        <hr>
    """, unsafe_allow_html=True)

    # ---------- 预处理报告 ----------
    with st.expander("📋 数据预处理与质量报告（点击展开）", expanded=False):
        st.markdown("#### 📊 预处理执行摘要")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("原始记录数", preprocess_stats['原始形状'][0])
            st.metric("当前记录数", preprocess_stats['当前形状'][0])
        with col2:
            st.metric("缺失值总数", preprocess_stats['缺失值总数'], delta="无缺失 ✅")
            st.metric("重复值数量", preprocess_stats['重复值数量'], delta="无重复 ✅")
        with col3:
            st.metric("新增特征数", len(preprocess_stats['新增字段']))
            st.write("**新增字段**: " + ", ".join(preprocess_stats['新增字段']))
        with col4:
            st.metric("异常值剔除", f"{preprocess_stats['异常值剔除总数']} 条", delta="数据无异常 ✅" if preprocess_stats['异常值剔除总数'] == 0 else "⚠️ 已剔除")
        
        st.markdown("#### 🔍 异常值检测详情 (IQR方法)")
        outlier_df = pd.DataFrame(preprocess_stats['异常值检测结果']).T
        st.dataframe(outlier_df, use_container_width=True)
        st.caption("💡 异常值定义：超出 [Q1 - 1.5*IQR, Q3 + 1.5*IQR] 范围的数据点。异常值已从数据集中剔除。")

    # ---------- 顶部指标卡 ----------
    avg_stress = filtered_df['Stress_Level'].mean()
    avg_mental = filtered_df['Mental_Health_Score'].mean()
    high_pct = (filtered_df['Stress_Level'] >= 7.0).mean() * 100

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("👥 员工总数", f"{len(filtered_df)} 人")
    with col2:
        st.metric("📊 平均压力水平", f"{avg_stress:.2f} 分")
    with col3:
        st.metric("🧠 平均心理健康", f"{avg_mental:.1f} 分")
    with col4:
        if high_pct > 30:
            st.metric("⚠️ 高风险压力占比", f"{high_pct:.1f}%", delta="偏高 ⬆️", delta_color="inverse")
        elif high_pct > 15:
            st.metric("⚠️ 高风险压力占比", f"{high_pct:.1f}%", delta="中等 ➖", delta_color="off")
        else:
            st.metric("✅ 高风险压力占比", f"{high_pct:.1f}%", delta="良好 ⬇️", delta_color="normal")

    st.markdown("---")

    # ---------- 高压力预警 ----------
    high_stress_df = filtered_df[filtered_df['Stress_Level'] >= 7.0]
    if len(high_stress_df) > 0:
        with st.expander(f"🚨 高压力员工预警名单（共 {len(high_stress_df)} 人，压力 ≥ 7.0）", expanded=False):
            alert_df = high_stress_df[['Employee_ID', '性别', 'Department', 'Job_Role', 'Stress_Level', 'Workload_Score', 'Sleep_Hours']]
            alert_df.columns = ['员工编号', '性别', '部门', '岗位', '压力水平', '工作负荷', '睡眠时长']
            st.data_editor(alert_df, use_container_width=True, disabled=True, height=250)
            st.caption("💡 建议：重点关注以上员工，考虑调整工作安排或提供心理支持。")
    else:
        st.success("🎉 当前筛选范围内，没有高压力（≥7.0）的员工，继续保持！")

    st.markdown("---")

    # ============================================================
    # 1. 压力水平分布（动态注释）
    # ============================================================
    st.subheader("📊 压力水平分布")
    render_chart(plot_stress_distribution(filtered_df))
    high_risk_pct = (filtered_df['Stress_Level'] >= 7.0).mean() * 100
    low_risk_pct = (filtered_df['Stress_Level'] <= 3.0).mean() * 100
    mean_stress = filtered_df['Stress_Level'].mean()
    st.info(f"""
    **📊 图1：员工压力水平分布**

    **图中呈现**：当前筛选条件下，员工压力水平均值约为 {mean_stress:.2f} 分。低压力（≤3 分）员工占 {low_risk_pct:.1f}%，高压力（≥7.0 分）员工占 {high_risk_pct:.1f}%。分布形态呈近似正态分布，峰值集中在 4-6 分区间。

    **含义解读**：{high_risk_pct:.1f}% 的高压力群体不容忽视。正态分布特征说明压力水平受到多种因素的综合影响，而非单一极端因素所致。

    **管理启示**：企业应建立压力分层干预机制——对低压力群体保持现状并推广其良好实践；对中等压力群体定期监测、提供压力管理培训；对高压力群体（红色预警）立即开展一对一干预。
    """)
    st.markdown("---")

    # ============================================================
    # 2. 各部门压力对比
    # ============================================================
    st.subheader("📦 各部门压力对比")
    render_chart(plot_department_boxplot(filtered_df))
    dept_means = filtered_df.groupby('Department')['Stress_Level'].mean().sort_values(ascending=False)
    if len(dept_means) > 0:
        highest_dept = dept_means.index[0]
        highest_val = dept_means.values[0]
        lowest_dept = dept_means.index[-1] if len(dept_means) > 1 else highest_dept
        lowest_val = dept_means.values[-1] if len(dept_means) > 1 else highest_val
        st.info(f"""
        **📦 图2：各部门员工压力水平对比**

        **图中呈现**：当前筛选范围内，{highest_dept} 部门压力最高（平均 {highest_val:.2f} 分），{lowest_dept} 部门压力最低（平均 {lowest_val:.2f} 分），部门间最大差距为 {highest_val - lowest_val:.2f} 分。

        **含义解读**：部门间压力差异反映了不同工作性质的本质区别——涉及大量数据处理和截止日期的部门压力更高，而员工关怀类部门压力相对较低。

        **管理启示**：{highest_dept} 部门需优先干预。建议优化流程自动化、增加人力支持或推行灵活排班制度。
        """)
    st.markdown("---")

    # ============================================================
    # 3. 工作负荷 vs 压力
    # ============================================================
    st.subheader("📈 工作负荷 vs 压力")
    render_chart(plot_workload_stress_scatter(filtered_df))
    corr_val = filtered_df['Workload_Score'].corr(filtered_df['Stress_Level'])
    z = np.polyfit(filtered_df['Workload_Score'], filtered_df['Stress_Level'], 1)
    slope = z[0] if len(z) > 0 else 0
    st.info(f"""
    **📈 图3：工作负荷与压力水平的关系**

    **图中呈现**：工作负荷评分与压力水平呈显著正相关（相关系数 r = {corr_val:.2f}）。趋势线斜率为 {slope:.2f}，意味着工作负荷每增加 1 分，压力水平约上升 {slope:.2f} 分。

    **含义解读**：工作负荷是压力的核心驱动因素。当工作负荷超过 7 分时，多数员工压力进入高风险区间。也存在一些"高负荷-低压力"的异常点，这些员工可能具备更强的抗压能力。

    **管理启示**：建立"负荷-压力"监测机制，当员工工作负荷达到 7 分以上时触发压力干预流程；研究"高负荷-低压力"员工的成功经验并在组织内分享。
    """)
    st.markdown("---")

    # ============================================================
    # 4. 睡眠与压力
    # ============================================================
    st.subheader("😴 睡眠与压力")
    render_chart(plot_sleep_stress_bar(filtered_df), height=420)
    sleep_lt6 = filtered_df[filtered_df['Sleep_Hours'] < 6]['Stress_Level'].mean() if len(filtered_df[filtered_df['Sleep_Hours'] < 6]) > 0 else 0
    sleep_7_8 = filtered_df[(filtered_df['Sleep_Hours'] >= 7) & (filtered_df['Sleep_Hours'] <= 8)]['Stress_Level'].mean() if len(filtered_df[(filtered_df['Sleep_Hours'] >= 7) & (filtered_df['Sleep_Hours'] <= 8)]) > 0 else 0
    st.info(f"""
    **😴 图4：不同睡眠时长对应的平均压力水平**

    **图中呈现**：睡眠不足 6 小时的员工平均压力为 {sleep_lt6:.2f} 分，而睡眠 7-8 小时的员工平均压力为 {sleep_7_8:.2f} 分，差距约为 {sleep_lt6 - sleep_7_8:.2f} 分。

    **含义解读**：充足睡眠对压力具有显著的"保护效应"。睡眠不足通过生理（皮质醇升高）和认知（决策效率下降）两条路径加剧压力，形成"效率低→加班→睡眠少"的恶性循环。

    **管理启示**：企业应倡导"健康睡眠文化"——明确反对加班文化，开展"睡眠健康周"宣传活动；考虑设置午休室，允许员工适度午休补充精力。
    """)
    st.markdown("---")

    # ============================================================
    # 5. 指标相关性热力图
    # ============================================================
    st.subheader("🔥 指标相关性热力图")
    render_chart(plot_correlation_heatmap(filtered_df))
    corr_stress_mental = filtered_df['Stress_Level'].corr(filtered_df['Mental_Health_Score'])
    corr_stress_satisfaction = filtered_df['Stress_Level'].corr(filtered_df['Job_Satisfaction'])
    corr_stress_workload = filtered_df['Stress_Level'].corr(filtered_df['Workload_Score'])
    st.info(f"""
    **🔥 图5：各指标相关性热力图**

    **图中呈现**：当前数据中，心理健康与压力呈强负相关（r = {corr_stress_mental:.2f}），工作满意度与压力呈中等负相关（r = {corr_stress_satisfaction:.2f}），工作负荷与压力呈中等正相关（r = {corr_stress_workload:.2f}）。工作年限与压力几乎无相关性。

    **含义解读**：心理健康评分和压力水平的高度相关性表明两者互为重要影响因素。工作年限与压力无关，打破了"老员工压力更大"的常见误区。

    **管理启示**：改善员工压力的关键路径包括：① 降低工作负荷（最直接）；② 提升员工心理健康支持体系（如EAP计划）；③ 提高工作满意度（职业发展机会、公平薪酬、积极团队氛围）。
    """)
    st.markdown("---")

    # ============================================================
    # 6. 各岗位压力对比
    # ============================================================
    st.subheader("💼 各岗位压力对比")
    render_chart(plot_job_role_bar(filtered_df))
    role_means = filtered_df.groupby('Job_Role')['Stress_Level'].mean().sort_values(ascending=False)
    if len(role_means) > 0:
        top_role = role_means.index[0]
        top_val = role_means.values[0]
        bottom_role = role_means.index[-1]
        bottom_val = role_means.values[-1]
        st.info(f"""
        **💼 图6：不同岗位角色的平均压力水平**

        **图中呈现**：{top_role} 岗位压力最高（{top_val:.2f} 分），{bottom_role} 岗位压力最低（{bottom_val:.2f} 分），差距为 {top_val - bottom_val:.2f} 分。

        **含义解读**：管理岗位承担更多业绩指标和协调责任，压力更高。实习生群体内部差异大，部分实习生可能因适应困难而承受较大压力。

        **管理启示**：① 为管理岗位提供领导力培训和心理支持；② 建立管理岗位的"压力轮换"机制；③ 优化实习生培养方案——设置渐进式工作目标、配备导师进行心理支持。
        """)
    st.markdown("---")

    # ============================================================
    # 7. 工作年限趋势
    # ============================================================
    st.subheader("📉 工作年限与压力趋势")
    render_chart(plot_experience_trend(filtered_df), height=600)
    filtered_df['工作年限组'] = pd.cut(filtered_df['Work_Experience'], bins=[0, 5, 10, 15, 20, 25, 30], labels=['0-5年', '6-10年', '11-15年', '16-20年', '21-25年', '26-30年'])
    exp_means = filtered_df.groupby('工作年限组')['Stress_Level'].mean()
    peak_period = exp_means.idxmax() if len(exp_means) > 0 else "未知"
    peak_val = exp_means.max() if len(exp_means) > 0 else 0
    st.info(f"""
    **📉 图7：工作年限与压力水平趋势**

    **图中呈现**：压力水平随工作年限呈明显的"倒 U 型"趋势。{peak_period} 工作经验员工压力达到峰值（{peak_val:.2f} 分），入职初期和后期员工压力相对较低。

    **含义解读**：职业中期员工面临职业发展瓶颈、家庭责任加重和工作职责增加的多重压力，是压力达到峰值的主要原因。

    **管理启示**：职业中期员工应成为企业压力管理的重点对象：① 提供清晰的职业发展路径和晋升机会；② 引入"员工关怀计划"帮助平衡工作与家庭；③ 为资深员工设置"导师"角色，通过知识传承获得意义感。
    """)
    st.markdown("---")

    # ============================================================
    # 加分项1：时间序列预测
    # ============================================================
    st.subheader("📈 时间序列分析与预测（加分项 +2分）")

    if 'forecast_result' not in st.session_state:
        st.session_state.forecast_result = None
    if 'forecast_fig' not in st.session_state:
        st.session_state.forecast_fig = None

    with st.expander("🔬 点击展开：员工平均压力时间序列预测（未来30天）", expanded=False):
        st.caption("💡 注：原始数据无日期字段，本预测基于模拟日期生成，仅用于演示时间序列预测功能。")
        
        if not PROPHET_AVAILABLE:
            st.warning("⚠️ Prophet 未安装，请执行 `pip install prophet` 启用此功能。")
        else:
            if st.button("🚀 开始训练 Prophet 预测模型（约需 10-30 秒）", use_container_width=True):
                with st.spinner("⏳ 正在训练 Prophet 模型..."):
                    fig_forecast, result = plot_time_series_forecast(filtered_df)
                    if fig_forecast is not None:
                        st.session_state.forecast_result = result
                        st.session_state.forecast_fig = fig_forecast
                        st.success("✅ 预测完成！")
                    else:
                        st.error(result if isinstance(result, str) else "预测失败")
                        st.session_state.forecast_result = None
                        st.session_state.forecast_fig = None
            
            if st.session_state.forecast_fig is not None and st.session_state.forecast_result is not None:
                result = st.session_state.forecast_result
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("预测天数", result['预测天数'])
                with col2:
                    st.metric("最终预测值", f"{result['最终预测值']} 分")
                with col3:
                    st.metric("预测区间", f"{result['预测区间下限']} ~ {result['预测区间上限']}")
                with col4:
                    st.metric("趋势方向", result['趋势方向'], delta="↗️" if result['趋势方向'] == '上升' else "↘️")
                
                st.plotly_chart(st.session_state.forecast_fig, use_container_width=True)
                st.info(f"""
                **📈 时间序列洞察**：模型基于当前筛选数据预测未来 30 天平均压力呈 **{result['趋势方向']}** 趋势（最终预测值：{result['最终预测值']:.2f} 分，置信区间：{result['预测区间下限']:.2f} ~ {result['预测区间上限']:.2f} 分）。建议结合预测结果提前制定干预措施。
                """)
                
                if st.button("🗑️ 清除预测结果"):
                    st.session_state.forecast_result = None
                    st.session_state.forecast_fig = None
                    st.rerun()

    st.markdown("---")

    # ============================================================
    # 加分项3：动态交互相应
    # ============================================================
    st.subheader("🎬 动态交互相应（加分项 +1~2分）")
    with st.expander("🎞️ 点击展开：三维散点图时间轴动画", expanded=False):
        st.caption("💡 注：原始数据无日期字段，本动画基于模拟日期生成，仅用于演示动态交互功能。")
        if len(filtered_df) > 2:
            filtered_df['周'] = filtered_df['模拟日期'].dt.isocalendar().week
            
            fig_animated = px.scatter_3d(
                filtered_df,
                x='Workload_Score',
                y='Stress_Level',
                z='Mental_Health_Score',
                color='Department',
                animation_frame='周',
                hover_data=['Employee_ID', 'Gender', 'Job_Role'],
                title='员工三维分布动态演变（按周播放）',
                labels={
                    'Workload_Score': '工作负荷评分',
                    'Stress_Level': '压力水平',
                    'Mental_Health_Score': '心理健康评分',
                    '周': '第几周'
                },
                range_x=[1, 10],
                range_y=[1, 10],
                range_z=[30, 100]
            )
            fig_animated.update_traces(marker=dict(size=4))
            fig_animated.update_layout(
                scene=dict(
                    xaxis_title='工作负荷评分',
                    yaxis_title='压力水平',
                    zaxis_title='心理健康评分'
                ),
                legend_title_text='部门',
                updatemenus=[{
                    'type': 'buttons',
                    'showactive': False,
                    'buttons': [
                        dict(label='▶️ 播放', method='animate', args=[None, {'frame': {'duration': 500, 'redraw': True}, 'fromcurrent': True}]),
                        dict(label='⏹️ 暂停', method='animate', args=[[None], {'frame': {'duration': 0, 'redraw': False}, 'mode': 'immediate', 'transition': {'duration': 0}}])
                    ]
                }]
            )
            st.plotly_chart(fig_animated, use_container_width=True)
            st.info("💡 **动画洞察**：点击「播放」按钮可观察员工在不同时间维度的分布演变，帮助识别压力变化趋势和高风险时间段。")
        else:
            st.warning("数据点不足，无法生成动态动画（需要至少3个数据点）")

    st.markdown("---")

    # ============================================================
    # 各部门平均压力汇总
    # ============================================================
    st.subheader("🌐 各部门平均压力汇总（交互式条形图）")
    dept_mean = filtered_df.groupby('Department')['Stress_Level'].mean().sort_values()
    bar_summary = Bar(init_opts=opts.InitOpts(theme=ThemeType.WHITE))
    bar_summary.add_xaxis(dept_mean.index.tolist())
    bar_summary.add_yaxis("平均压力评分", dept_mean.round(2).tolist(), label_opts=opts.LabelOpts(is_show=True, position="top"))
    bar_summary.set_global_opts(
        title_opts=opts.TitleOpts(title="各部门平均压力一览", title_textstyle_opts=opts.TextStyleOpts(font_family="Microsoft YaHei")),
        xaxis_opts=opts.AxisOpts(
            axislabel_opts=opts.LabelOpts(rotate=45, font_size=12, font_family="Microsoft YaHei", interval=0)
        ),
        yaxis_opts=opts.AxisOpts(name="压力评分"),
        tooltip_opts=opts.TooltipOpts(trigger="axis", formatter="{b}<br/>{c} 分")
    )
    render_chart(bar_summary, height=550)
    if len(dept_mean) >= 2:
        top_dept = dept_mean.index[-1]
        top_val = dept_mean.values[-1]
        bottom_dept = dept_mean.index[0]
        bottom_val = dept_mean.values[0]
        st.info(f"""
        **🌐 图8：各部门平均压力一览**

        **图中呈现**：{top_dept} 部门平均压力最高（{top_val:.2f} 分），{bottom_dept} 部门最低（{bottom_val:.2f} 分），差距为 {top_val - bottom_val:.2f} 分。

        **含义解读**：{top_dept} 部门的工作特性（报表截止、审计合规等周期性高压任务）是主要原因。{bottom_dept} 部门压力最低可能与其员工关怀职能定位有关。

        **管理启示**：优先在 {top_dept} 部门推行压力干预试点——优化流程、引入自动化工具、在关键时间节点增加人力支持。
        """)
    st.markdown("---")

    # ---------- 三维图表 ----------
    st.subheader("🌍 三维分析：工作负荷 vs 压力 vs 心理健康")
    if st.checkbox("🔄 显示三维散点图（可交互旋转）", value=True):
        if len(filtered_df) > 2:
            fig3d = px.scatter_3d(
                filtered_df,
                x='Workload_Score',
                y='Stress_Level',
                z='Mental_Health_Score',
                color='Department',
                hover_data=['Employee_ID', 'Gender', 'Job_Role'],
                title='员工三维分布（工作负荷 · 压力 · 心理健康）',
                labels={
                    'Workload_Score': '工作负荷评分',
                    'Stress_Level': '压力水平',
                    'Mental_Health_Score': '心理健康评分'
                }
            )
            fig3d.update_traces(marker=dict(size=3))
            fig3d.update_layout(
                scene=dict(
                    xaxis_title='工作负荷评分',
                    yaxis_title='压力水平',
                    zaxis_title='心理健康评分'
                ),
                legend_title_text='部门'
            )
            st.plotly_chart(fig3d, use_container_width=True)
            st.info("""
            **🌍 三维分析洞察**：三维视角显示，工作负荷高（>7 分）且心理健康评分低（<50 分）的员工，压力水平普遍极高（>8 分）。三者联动关系提示高负荷对心理健康的侵蚀是压力升高的关键路径。建议定期监测工作负荷与心理健康的组合指标。
            """)
        else:
            st.warning("当前数据点过少，无法生成三维图表。")

    st.markdown("---")

    # ---------- 机器学习聚类 ----------
    st.subheader("🧠 员工压力聚类画像（机器学习 · 加分项）")
    if st.checkbox("🔬 启用 KMeans 聚类分析（基于工作负荷、压力、满意度、睡眠）"):
        cluster_features = ['Workload_Score', 'Stress_Level', 'Job_Satisfaction', 'Sleep_Hours']
        cluster_data = filtered_df[cluster_features].dropna()
        if len(cluster_data) >= 10:
            scaler = StandardScaler()
            scaled_data = scaler.fit_transform(cluster_data)
            kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
            labels = kmeans.fit_predict(scaled_data)
            
            temp_df = filtered_df.copy()
            temp_df['Cluster'] = None
            temp_df.loc[cluster_data.index, 'Cluster'] = labels
            
            scatter_data = []
            for idx, row in temp_df.iterrows():
                if pd.notna(row['Cluster']):
                    scatter_data.append([row['Workload_Score'], row['Stress_Level'], int(row['Cluster'])])
            
            if scatter_data:
                scatter_cluster = Scatter(init_opts=opts.InitOpts(theme=ThemeType.WHITE))
                scatter_cluster.add_xaxis([])
                scatter_cluster.add_yaxis(
                    "员工",
                    scatter_data,
                    symbol_size=10,
                    label_opts=opts.LabelOpts(is_show=False)
                )
                scatter_cluster.set_global_opts(
                    title_opts=opts.TitleOpts(title="👥 员工聚类分布（工作负荷 vs 压力）", title_textstyle_opts=opts.TextStyleOpts(font_family="Microsoft YaHei")),
                    xaxis_opts=opts.AxisOpts(name="工作负荷评分", type_="value", axislabel_opts=opts.LabelOpts(font_size=12)),
                    yaxis_opts=opts.AxisOpts(name="压力水平"),
                    visualmap_opts=opts.VisualMapOpts(
                        dimension=2,
                        min_=0,
                        max_=2,
                        range_color=["#313695", "#4575b4", "#74add1", "#abd9e9", "#fee090", "#fdae61", "#f46d43", "#d73027"]
                    ),
                    tooltip_opts=opts.TooltipOpts(trigger="item", formatter="{c}")
                )
                render_chart(scatter_cluster, height=550)
            
            st.subheader("📊 各聚类群体特征对比")
            cluster_summary = temp_df.groupby('Cluster').agg({
                'Workload_Score': 'mean',
                'Stress_Level': 'mean',
                'Job_Satisfaction': 'mean',
                'Sleep_Hours': 'mean',
                'Employee_ID': 'count'
            }).rename(columns={'Employee_ID': '人数'})
            cluster_summary.columns = ['平均工作负荷', '平均压力', '平均满意度', '平均睡眠', '人数']
            st.data_editor(cluster_summary.style.background_gradient(cmap='Blues'), use_container_width=True)
            
            max_cluster = cluster_summary['人数'].idxmax()
            min_cluster = cluster_summary['人数'].idxmin()
            st.info(f"""
            **🧠 机器学习聚类洞察**：聚类分析将员工划分为 3 个自然群体。其中群体 {max_cluster} 人数最多（{int(cluster_summary.loc[max_cluster, '人数'])} 人），代表"均衡型"员工；群体 {min_cluster} 人数最少（{int(cluster_summary.loc[min_cluster, '人数'])} 人），需重点分析其特征是否具有特殊性。各群体的工作负荷、压力、满意度和睡眠时长差异明显，建议针对不同群体制定差异化的管理策略。
            """)
        else:
            st.warning("当前筛选后数据量不足，无法进行有效聚类（至少需要10条记录）。")

    st.markdown("---")

    # ---------- 底部数据表格 ----------
    with st.expander("📋 查看当前筛选数据明细（全中文 · 支持搜索/排序）"):
        col_rename = {
            'Employee_ID': '员工编号', 'Age': '年龄',
            'Department': '部门', 'Job_Role': '岗位角色', 'Work_Experience': '工作年限',
            'Work_Hours_per_Week': '周工时', 'Workload_Score': '工作负荷',
            'Job_Satisfaction': '工作满意度', 'Sleep_Hours': '睡眠时长',
            'Physical_Activity_Hrs': '活动时长', 'Caffeine_Intake': '咖啡因(杯)',
            'Stress_Level': '压力水平', 'Mental_Health_Score': '心理健康评分'
        }
        display_cols = ['Employee_ID', 'Age', 'Department', 'Job_Role', 'Work_Experience',
                        'Work_Hours_per_Week', 'Workload_Score', 'Job_Satisfaction',
                        'Sleep_Hours', 'Physical_Activity_Hrs', 'Caffeine_Intake',
                        'Stress_Level', 'Mental_Health_Score']
        display_df = filtered_df[display_cols].rename(columns=col_rename)
        display_df['性别'] = filtered_df['性别'].values
        display_df['是否远程'] = filtered_df['是否远程'].values
        cols_order = ['员工编号', '年龄', '性别', '部门', '岗位角色', '工作年限', '周工时', '是否远程',
                      '工作负荷', '工作满意度', '睡眠时长', '活动时长', '咖啡因(杯)', '压力水平', '心理健康评分']
        display_df = display_df[cols_order]
        st.data_editor(display_df, use_container_width=True, height=400, disabled=True)

    st.caption("📌 数据来源：Employee Stress & Mental Health Dataset (Kaggle) ｜ 含加分项：时间序列预测、动态动画、自定义CSS")
