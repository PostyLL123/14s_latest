import pandas as pd
import json
import os
import re  # 导入正则表达式
import numpy as np  # 导入Numpy
from datetime import datetime
import sys
import argparse
import importlib


project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(project_root)
# --- 配置 ---
# 使用你新的 197 列 CSV 文件
#CSV_FILE_PATH = '/home/bingxing2/home/scx9kwi/posty/model_output/14s/enhanced_s2s/analyze/change-ratio&amplitude.csv'  # <--- 替换为你新 CSV 文件的路径
#OUTPUT_HTML_PATH = '/home/bingxing2/home/scx9kwi/posty/model_output/14s/enhanced_s2s/analyze/part_interactive_report_v2_filtered.html'  # 输出新的 HTML 文件

# --- (新增) 时间过滤配置 ---
# 设置您想导出的时间范围。
# 格式: 'YYYY-MM-DD HH:MM:SS'
# 如果设置为 None，则不限制该边界。

# 示例: 只导出 2023-01-01 这一天的数据
# START_TIME = '2023-01-01 00:00:00'
# END_TIME = '2023-01-01 23:59:59'

# 示例: 导出所有数据 (与之前行为一致)
START_TIME = '2024-05-12 00:00:00'
END_TIME = '2024-05-12 06:00:00'
# ---------------------------
def __init__():

    parser = argparse.ArgumentParser(description='calculate the wind speed change ratio and amplitude')

    parser.add_argument('--configs', type=str, default='transformer_encoder', help='configs of model')
    parser.add_argument('--local rank', type=int, default=0, help='local rank for distributed training') # (暂不启用)
    parser.add_argument('--project', type=str, default='14s', help='project name, 14s, 60min or ....')
    args = parser.parse_args()
    
    # 动态加载 config
    module_name = 'main.configs.test.' + args.project + '.' + args.configs
    try:
        xconfig = importlib.import_module(module_name)
    #home_dir = os.path.expanduser("~")
    #work_dir = os.path.join(home_dir,'model_output', '14s', args.model_version, 'analyze')
    except ImportError:
        print(f"错误: 无法加载配置文件: {module_name}")
        print(f"请确保 config文件{module_name}存在")
        sys.exit(1)
    args.CSV_FILE_PATH = os.path.join(xconfig.work_dir, 'analyze', 'change-ratio&amplitude.csv')
    args.OUTPUT_HTML_PATH = os.path.join(xconfig.work_dir, 'analyze', 'change-ratio&amplitude.html' )
    #os.makedirs(args.output_dir, exist_ok=True)
        

    return args


def create_interactive_html_report(csv_path, output_html_path, start_time=None, end_time=None):
    """
    读取CSV数据并生成一个独立的、交互式的HTML报告文件。
    V3: (新增) 支持按时间范围过滤数据，以减小HTML文件大小。
    V2: 动态检测所有指标 (风速, 变率, 幅度)
    """

    print(f"开始处理 {csv_path}...")

    # 1. 读取CSV数据
    try:
        data = pd.read_csv(csv_path, index_col=0)
        # 关键修复：将 np.nan 替换为 None，以便 json.dumps 将其序列化为 'null'
        data = data.replace({np.nan: None})
    except FileNotFoundError:
        print(f"错误: 找不到文件 {csv_path}")
        return
    except Exception as e:
        print(f"读取CSV时发生错误: {e}")
        return

    # 2. (新增) 转换索引为 datetime (用于过滤)
    print("正在将索引转换为 datetime 格式...")
    try:
        # 假设索引是标准的时间格式
        data.index = pd.to_datetime(data.index)
        print("CSV 索引已成功转换为 datetime。")
    except Exception as e:
        print(f"警告: 无法将索引自动转换为 datetime: {e}。")
        print("将尝试使用 strptime 进行转换...")
        try:
            # 备用方案：尝试使用您代码中出现的特定格式
            data.index = pd.to_datetime(data.index, format='%Y-%m-%d %H:%M:%S')
            print("CSV 索引已成功转换为 datetime (使用备用格式)。")
        except Exception as e2:
            print(f"错误: 无法将索引转换为 datetime: {e2}。无法进行时间过滤。")
            return

    # 3. (新增) 根据时间范围过滤数据
    original_row_count = len(data)
    if start_time:
        try:
            start_dt = pd.to_datetime(start_time)
            data = data[data.index >= start_dt]
            print(f"已应用开始时间: >= {start_time}")
        except Exception as e:
            print(f"无效的开始时间格式 '{start_time}': {e}")
    
    if end_time:
        try:
            end_dt = pd.to_datetime(end_time)
            data = data[data.index <= end_dt]
            print(f"已应用结束时间: <= {end_time}")
        except Exception as e:
            print(f"无效的结束时间格式 '{end_time}': {e}")

    filtered_row_count = len(data)
    if filtered_row_count < original_row_count:
        print(f"数据过滤完成: 从 {original_row_count} 行 -> {filtered_row_count} 行。")
    else:
        print(f"未应用过滤，将处理所有 {original_row_count} 行数据。")

    if filtered_row_count == 0:
        print("错误: 过滤后没有数据。请检查您的时间范围和CSV文件。")
        return

    # 4. 动态检测指标和间隔 (原步骤2)
    all_cols = data.columns
    intervals = set()
    for col in all_cols:
        match = re.search(r'_(\d+)s$', col)
        if match:
            intervals.add(int(match.group(1)))
    
    sorted_intervals = sorted(list(intervals))
    print(f"检测到 {len(sorted_intervals)} 个间隔: {sorted_intervals}")

    # 5. 创建指标描述符 (原步骤3)
    metric_descriptors = [{"id": "wind_speed", "label": "原始风速", "y_label": "风速 (m/s)"}]
    
    for interval in sorted_intervals:
        metric_descriptors.append({
            "id": f"change_ratio_{interval}s",
            "label": f"{interval}s 变率",
            "y_label": f"{interval}s 变率"
        })
        metric_descriptors.append({
            "id": f"change_amplitude_{interval}s",
            "label": f"{interval}s 幅度",
            "y_label": f"{interval}s 幅度"
        })
        
    # 6. 将DataFrame转换为JSON兼容的列表 (原步骤4)
    parsed_data = []
    
    steps = list(range(1, 15)) 
    
    print("正在解析数据行...")
    # 注意：现在我们迭代的是过滤后的 'data'
    for i, (index, row) in enumerate(data.iterrows()):
        try:
            # index 现在已经是 datetime 对象了
            ts_str = index.strftime('%Y-%m-%d %H:%M:%S')
            day = index.strftime('%Y-%m-%d')
            hour = index.strftime('%H')
            minute = index.strftime('%M')
            second = index.strftime('%S')

            # --- 新的数据结构 ---
            metrics_dict = {}

            # 6.1 添加 "原始风速"
            true_cols = [f'true_t{t}' for t in steps]
            pred_cols = [f'pred_t{t}' for t in steps]
            metrics_dict["wind_speed"] = {
                "true": row[true_cols].values.tolist(),
                "pred": row[pred_cols].values.tolist()
            }

            # 6.2 循环添加所有变率和幅度
            for interval in sorted_intervals:
                interval_s = f"{interval}s"
                
                ratio_id = f"change_ratio_{interval_s}"
                ratio_true_cols = [f'change_ratio_true_t{t}_{interval_s}' for t in steps]
                ratio_pred_cols = [f'change_ratio_pred_t{t}_{interval_s}' for t in steps]
                
                amp_id = f"change_amplitude_{interval_s}"
                amp_true_cols = [f'change_amplitude_true_t{t}_{interval_s}' for t in steps]
                amp_pred_cols = [f'change_amplitude_pred_t{t}_{interval_s}' for t in steps]

                metrics_dict[ratio_id] = {
                    "true": row[ratio_true_cols].values.tolist(),
                    "pred": row[ratio_pred_cols].values.tolist()
                }
                metrics_dict[amp_id] = {
                    "true": row[amp_true_cols].values.tolist(),
                    "pred": row[amp_pred_cols].values.tolist()
                }
            # --- 结束 ---

            row_data = {
                "originalIndex": i, # 'i' 现在是过滤后数据的索引 (0, 1, 2...)
                "timestamp": ts_str,
                "day": day,
                "hour": hour,
                "minute": minute,
                "second": second,
                "metrics": metrics_dict
            }
            parsed_data.append(row_data)
        except KeyError as e:
            print(f"处理行 {index} 时出错：缺少列 {e} (已跳过)")
        except Exception as e:
            print(f"处理行 {index} 时出错 (已跳过): {e}")
            
    if not parsed_data:
        print("错误: 没有数据被成功解析。")
        return

    # 7. 将Python数据序列化为JSON字符串 (原步骤5)
    print("正在序列化数据为 JSON...")
    json_data = json.dumps(parsed_data, indent=4)
    json_metrics = json.dumps(metric_descriptors, ensure_ascii=False, indent=4)
    print("JSON 序列化完成。")

    # 8. 定义HTML模板 (原步骤6)
    # (HTML 模板内容保持不变)
    html_template = f"""
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>风速预测对比报告 (V2)</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        body {{ font-family: 'Inter', sans-serif; }}
        .select-filter {{
            min-width: 80px;
            padding: 0.5rem;
            border-radius: 0.375rem;
            border: 1px solid #D1D5DB; /* gray-300 */
            background-color: white;
            box-shadow: 0 1px 2px 0 rgba(0, 0, 0, 0.05);
            margin-right: 0.5rem;
            margin-bottom: 0.5rem; /* 移动端换行 */
        }}
        .nav-btn {{
            padding: 0.5rem 1rem;
            border: 1px solid transparent;
            border-radius: 0.375rem;
            font-weight: 500;
            color: white;
            background-color: #3B82F6; /* blue-500 */
            cursor: pointer;
            margin: 0 0.25rem;
            margin-bottom: 0.5rem; /* 移动端换行 */
        }}
        .nav-btn:hover {{ background-color: #2563EB; /* blue-600 */ }}
        .nav-btn:disabled {{
            background-color: #9CA3AF; /* gray-400 */
            cursor: not-allowed;
            opacity: 0.7;
        }}
    </style>
</head>
<body class="bg-gray-100 min-h-screen p-4 sm:p-8">
    <div class="max-w-6xl mx-auto bg-white shadow-lg rounded-lg p-6">
        <h1 class="text-2xl sm:text-3xl font-bold text-gray-800 mb-6 text-center">风速模型预测与观测对比</h1>
        
        <div id="chart-controls" class="mb-6 flex flex-wrap items-center justify-center">
            
            <label class="block font-medium text-gray-700 mr-2 mb-2">选择指标:</label>
            <select id="metric-select" class="select-filter"></select>

            <label class="block font-medium text-gray-700 mr-2 mb-2 ml-0 sm:ml-4">选择时间:</label>
            <select id="day-select" class="select-filter"></select>
            <select id="hour-select" class="select-filter"></select>
            <select id="minute-select" class="select-filter"></select>
            <select id="timestamp-select" class="select-filter"></select>
            
            <button id="prev-btn" class="nav-btn"> &lt; 上一时刻</button>
            <button id="next-btn" class="nav-btn">下一时刻 &gt; </button>
        </div>
        
        <div class="w-full h-96 sm:h-[500px]">
            <canvas id="windSpeedChart"></canvas>
        </div>
    </div>

    <script>
        // *** 数据已由Python注入 ***
        const parsedData = {json_data};
        const allMetrics = {json_metrics}; // 新增：指标列表
        // **************************

        let chart; // 用于存储Chart.js实例
        const labels = Array.from({{ length: 14 }}, (_, i) => `+${{i + 1}}s`);
        
        // --- DOM 元素 ---
        const metricSelect = document.getElementById('metric-select'); // 新增
        const daySelect = document.getElementById('day-select');
        const hourSelect = document.getElementById('hour-select');
        const minuteSelect = document.getElementById('minute-select');
        const timestampSelect = document.getElementById('timestamp-select');
        const prevBtn = document.getElementById('prev-btn');
        const nextBtn = document.getElementById('next-btn');

        // (辅助函数 getUniqueValues 和 populateSelect 保持不变)
        function getUniqueValues(arr, key) {{
            const values = arr.map(item => item[key]);
            return [...new Set(values)].sort();
        }}
        function populateSelect(selectEl, options, suffix = '') {{
            const currentVal = selectEl.value;
            selectEl.innerHTML = ''; 
            options.forEach(option => {{
                const optionEl = document.createElement('option');
                optionEl.value = option;
                optionEl.textContent = `${{option}}${{suffix}}`;
                selectEl.appendChild(optionEl);
            }});
            if (options.includes(currentVal)) {{
                selectEl.value = currentVal;
            }}
        }}

        // (辅助函数 updateButtonState 保持不变)
        function updateButtonState(currentIndex) {{
            prevBtn.disabled = (currentIndex <= 0);
            nextBtn.disabled = (currentIndex >= parsedData.length - 1);
        }}

        /**
         * 绘制或更新图表 (已修改)
         * @param {{number}} dataIndex - parsedData中的索引
         */
        function drawChart(dataIndex) {{
            // 检查索引是否有效
            if (dataIndex === undefined || dataIndex === null || !parsedData[dataIndex]) {{
                console.warn("无效的数据索引:", dataIndex);
                if(chart) chart.destroy();
                return;
            }}
            
            // --- 关键改动 ---
            const data = parsedData[dataIndex];
            const selectedMetricId = metricSelect.value; // 1. 获取当前选中的指标ID
            const metricData = data.metrics[selectedMetricId]; // 2. 从 metrics 字典中获取数据
            
            // 3. 查找指标的 Y 轴标签
            const selectedMetric = allMetrics.find(m => m.id === selectedMetricId);
            const yAxisLabel = selectedMetric ? selectedMetric.y_label : '值';
            // --- 结束改动 ---

            if (!metricData) {{
                console.error(`指标 '${{selectedMetricId}}' 在索引 ${{dataIndex}} 的数据中未找到。`);
                if(chart) chart.destroy();
                return;
            }}
            
            const ctx = document.getElementById('windSpeedChart').getContext('2d');

            if (chart) {{
                chart.destroy(); // 如果图表已存在，先销毁
            }}

            chart = new Chart(ctx, {{
                type: 'line',
                data: {{
                    labels: labels,
                    datasets: [
                        {{
                            label: '观测值 (True)',
                            data: metricData.true, // 3. 使用 metricData.true
                            borderColor: 'rgb(59, 130, 246)', 
                            backgroundColor: 'rgba(59, 130, 246, 0.1)',
                            fill: false,
                            tension: 0.1,
                            spanGaps: true // 关键：连接 null 值（NaN）
                        }},
                        {{
                            label: '预测值 (Pred)',
                            data: metricData.pred, // 4. 使用 metricData.pred
                            borderColor: 'rgb(239, 68, 68)', 
                            backgroundColor: 'rgba(239, 68, 68, 0.1)',
                            fill: false,
                            tension: 0.1,
                            spanGaps: true // 关键：连接 null 值（NaN）
                        }}
                    ]
                }},
                options: {{
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: {{
                        legend: {{ position: 'top' }},
                        title: {{
                            display: true,
                            text: `预测起始时间: ${{data.timestamp}}`,
                            font: {{ size: 16 }}
                        }}
                    }},
                    scales: {{
                        x: {{ title: {{ display: true, text: '预测未来时间 (s)' }} }},
                        y: {{ 
                            title: {{ display: true, text: yAxisLabel }}, // 5. 使用动态Y轴标签
                            beginAtZero: true // 风速和幅度通常从0开始
                        }}
                    }}
                }}
            }});
            
            updateButtonState(dataIndex);
        }}

        // (辅助函数 updateSelectorsAndChart 保持不变)
        function updateSelectorsAndChart(newIndex) {{
            if (newIndex < 0 || newIndex >= parsedData.length) return; 
            
            const data = parsedData[newIndex];
            
            daySelect.value = data.day;
            
            updateHourOptions(); 
            hourSelect.value = data.hour;
            
            updateMinuteOptions(); 
            minuteSelect.value = data.minute;
            
            updateTimestampOptions(false); // 重新填充秒，但不触发绘图
            timestampSelect.value = newIndex; 
            
            drawChart(newIndex);
        }}
        
        // --- 级联更新函数 (保持不变) ---
        function updateHourOptions() {{
            const selectedDay = daySelect.value;
            const filteredData = parsedData.filter(d => d.day === selectedDay);
            const hours = getUniqueValues(filteredData, 'hour');
            populateSelect(hourSelect, hours, '时');
            updateMinuteOptions(); 
        }}

        function updateMinuteOptions() {{
            const selectedDay = daySelect.value;
            const selectedHour = hourSelect.value;
            const filteredData = parsedData.filter(d => d.day === selectedDay && d.hour === selectedHour);
            const minutes = getUniqueValues(filteredData, 'minute');
            populateSelect(minuteSelect, minutes, '分');
            updateTimestampOptions(true); 
        }}

        function updateTimestampOptions(drawOnComplete = true) {{
            const selectedDay = daySelect.value;
            const selectedHour = hourSelect.value;
            const selectedMinute = minuteSelect.value;
            const filteredData = parsedData.filter(d => 
                d.day === selectedDay && 
                d.hour === selectedHour && 
                d.minute === selectedMinute
            );
            
            const currentVal = timestampSelect.value;
            timestampSelect.innerHTML = '';
            filteredData.forEach(data => {{
                const optionEl = document.createElement('option');
                optionEl.value = data.originalIndex;
                optionEl.textContent = `${{data.second}}秒`;
                timestampSelect.appendChild(optionEl);
            }});

            if (filteredData.some(d => d.originalIndex == currentVal)) {{
                timestampSelect.value = currentVal;
            }}
            
            if (timestampSelect.options.length > 0) {{
                if (!timestampSelect.value) {{
                    timestampSelect.selectedIndex = 0;
                }}
                
                if (drawOnComplete) {{
                    drawChart(parseInt(timestampSelect.value));
                }}
            }} else {{
                if(chart) chart.destroy();
                updateButtonState(-1);
            }}
        }}


        // 页面加载时执行 (已修改)
        window.onload = function() {{
            // 检查两个数据源
            if (parsedData && parsedData.length > 0 && allMetrics && allMetrics.length > 0) {{
                
                // 1. (新增) 填充指标下拉框
                allMetrics.forEach(metric => {{
                    const optionEl = document.createElement('option');
                    optionEl.value = metric.id;
                    optionEl.textContent = metric.label;
                    metricSelect.appendChild(optionEl);
                }});

                // 2. 绑定事件监听
                // (新增) 指标下拉框改变时，重绘当前图表
                metricSelect.addEventListener('change', () => {{
                    const currentIndex = parseInt(timestampSelect.value);
                    if (!isNaN(currentIndex)) {{
                        drawChart(currentIndex);
                    }}
                }});
                
                // (原有) 时间下拉框
                daySelect.addEventListener('change', updateHourOptions);
                hourSelect.addEventListener('change', updateMinuteOptions);
                minuteSelect.addEventListener('change', () => updateTimestampOptions(true));
                timestampSelect.addEventListener('change', (e) => drawChart(parseInt(e.target.value)));

                // (原有) 按钮
                prevBtn.addEventListener('click', () => {{
                    const currentIndex = parseInt(timestampSelect.value);
                    if (currentIndex > 0) {{
                        updateSelectorsAndChart(currentIndex - 1);
                    }}
                }});
                
                nextBtn.addEventListener('click', () => {{
                    const currentIndex = parseInt(timestampSelect.value);
                    if (currentIndex < parsedData.length - 1) {{
                        updateSelectorsAndChart(currentIndex + 1);
                    }}
                }});

                // 3. 初始化：填充"日"下拉框
                const days = getUniqueValues(parsedData, 'day');
                populateSelect(daySelect, days, '');
                
                // 4. 触发第一次级联更新 (并自动绘制第一个图表)
                updateHourOptions();

            }} else {{
                console.error("未能加载数据或指标定义。");
                document.getElementById('chart-controls').innerHTML = "<p class='text-red-500 text-center'>加载数据或指标失败。</p>";
            }}
        }};
    </script>
</body>
</html>
"""
    
    # 9. 将HTML内容写入文件 (原步骤7)
    try:
        with open(output_html_path, 'w', encoding='utf-8') as f:
            f.write(html_template)
        print(f"\n--- 成功! ---")
        print(f"已生成【过滤后的】交互式报告: {os.path.abspath(output_html_path)}")
        print("您现在可以直接在浏览器中打开该HTML文件。")
        
    except Exception as e:
        print(f"写入HTML文件时发生错误: {e}")


if __name__ == "__main__":
    # (修改) 将配置变量传递给函数
    args = __init__()
    create_interactive_html_report(args.CSV_FILE_PATH, args.OUTPUT_HTML_PATH, START_TIME, END_TIME)