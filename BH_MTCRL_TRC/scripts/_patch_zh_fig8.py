from pathlib import Path

p = Path("manuscript/chinese/manuscript_zh.md")
s = p.read_text(encoding="utf-8")
anchor = "### 5.4 交通与排放的空间再分配"
add = (
    "图 8 用一条 3.5 km、跨越三个信号交叉口的走廊把上述过程可视化（定配时、种子 7、900 s、"
    "1 s 分辨率，车辆轨迹由 TraCI 记录）。三条停车线分别位于 1,030、2,176 与 3,167 m，"
    "每个绿灯窗口释放一支行进波，随即被下一停车线截断；窗口内车辆在走廊上的平均速度为 "
    "11.5—12.5 m/s，速度低于 1 m/s 的时间占比依次为平稳 4.4%、自动 7.6%、激进 9.2%、"
    "普通 11.9%。需要强调，这些占比是对“恰好经过该走廊”的车辆的描述性统计（各类样本 "
    "11—111 辆），进入时刻并不受控，因此不能据此推断类间通行能力差异，只能说明异质性在"
    "时空图上表现为不同的排队—消散节律。\n\n"
)
if anchor in s and "图 8 用一条 3.5 km" not in s:
    s = s.replace(anchor, add + anchor, 1)
    p.write_text(s, encoding="utf-8")
    print("inserted")
else:
    print("anchor missing or already inserted")
