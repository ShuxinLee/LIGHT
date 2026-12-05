# TRC科研前期准备交付报告
日期：2026-12-05（Asia/Hong_Kong）。状态：本地准备、短时执行检查已完成；数据公开授权、Linux验证和完整历史方法判定仍需后续处理。

## 1. 项目与远程
实际项目：I:\OneDrive\博士工作\2.论文\驾驶行为异质性\信号控制\LibSignal-master
会话原E盘路径已失效；旧I盘“交通诱导与信号控制”目录是早期快照。
初始扫描：76,839文件、83,707,356,856字节（83.71 GB），排除.git、缓存、虚拟环境。清单ASSET_MANIFEST.csv保存实际大小与SHA256；这是准备前的范围快照，新增准备文件另见PREPARATION_FILE_MANIFEST.csv。
GitHub：https://github.com/ShuxinLee/LIGHT
分支：https://github.com/ShuxinLee/LIGHT/tree/research/trc-data-preparation
独立克隆：D:\CodexRuns\LIGHT_TRC_preparation_20261205。保留main、本地嵌套master和旧研究文件。
推送是否完成以research_assets/PUSH_VERIFICATION.json为准，提交不等于远程已验证。

## 2. 已核查的数据
长沙路网80条非内部路段、240条车道、16个信号路口、原需求9310辆；原net/rou/turns/flows均实在。信号程序内嵌net.xml。新增独立sumocfg、拓扑/车道/相位/坐标元数据；投影UTM49 WGS84，必须结合netOffset转换。
完整行为表7,157,757网格时间单元，分类计数4,524,420，比例72.5427/6.2114/21.2459%。时间字段2022-02-01 07:15:00+08至2024-05-27 19:15:00+08。仅凭汇总表不能验证跨单元去重行程数。已生成真实网格时间Parquet、路口和时段统计。
另有上海5,430,253行行程特征表；已生成全量分组均值及140000行特征抽样分位数，明确与长沙数据区分。长沙I盘找到行程级原表，含起止时间/坐标、油耗字段及事件次数，缺逐点瞬时速度/加速度/前后车关系，不能生成连续驾驶轨迹。
DBNet原始D盘路径缺失；历史1703行为窗口可读，特征、分位数和风格映射结果已整理。额外China AVP/OpenPAV连续数据另行索引和完整段本地抽样，不能当DBNet或长沙干道验证。
排放：SUMO PHEMlight5模型估算；历史actual_co2=travel_oil_l*2.31，不是直接实测CO2。油耗字段测量来源尚未核验。既有预测验证CSV已保留，不能认定等于实测排放验证。
9797个相关外部数据/模型候选在EXTERNAL_RESEARCH_ASSETS.csv；超过100MB候选仅记录大小，明确标注未哈希。现有LIGHT范围资产均尝试完整SHA256。

## 3. 历史实验与研究材料
原始训练、种子、失败_m24/_m24b、所有既有测试结果均保留。EXPERIMENT_REGISTRY.csv汇总37个原eval.json；research_assets/historical_tables与H20_H37_EVIDENCE_INDEX.csv保存实际表和43份历史报告索引。H37工程验证通过但注册增量门槛失败，不作为控制收益。尚未逐个模型完成同协议因果收益裁决，不能宣称此前所有方法都已复核有效性。
主结果表BH CO2 8511.57kg，FixedTime7755.32kg，MP_EcoRoute7639.82kg；BH完成车辆更少，完整算法优势未建立。Critic四状态/16分支Spearman=-0.40，交互符号一致率0%，保持失败结论。
参考文献保留既有题名/DOI/链接核验记录及本地PDF索引，没有重新核验全部DOI，也未公开PDF或未发表稿件。
原交付ZIP实际991文件、41个.pt、4个长沙原文件、154个训练目录条目、535个评估条目，解压后158126534字节，CRC通过。原包不包括全行为表、SUMO软件和全部中间缓存，不能称完整运行环境。

## 4. 环境与测试
实测Windows、Python3.9.13、SUMO1.23.1、torch2.1.1+cpu、24逻辑核、约42.25GB内存。补Conda Library/bin到PATH后SSL可用。libsumo缺失，TraCI可用；未全新安装验证依赖、未Linux/GPU/多进程验证。
修改限于SUMO跨平台查找、SUMO_BINARY/TRC_DATA_ROOT入口、配置路径解析；不改核心控制算法。原依赖文件补充数据处理依赖，requirements-lock.txt是实测版本快照而非跨平台求解锁。
300秒/seed987：四类型、AV路径API、CO2、固定配时、MaxPressure、联合控制通过；PPO路径/MAPPO信号仅1回合运行通过；8份已有模型权重通过加载。共6组检查全部PASS。路径检查采用合法现有剩余路径，不证明绕行收益；相位控制经过现有控制器运行，尚无独立形式化安全不变量审计。短时测试保留9310原需求，多数发车在测试时域之后，不能作完成率或性能证明。

## 5. 上传与保留
公开提交仅显式白名单内的新研究管理/环境/测试脚本与必要入口修复；见PUBLIC_UPLOAD_ALLOWLIST.json和PUSH_VERIFICATION.json。未公开原始GPS、行为表及派生统计、AV数据、模型权重、未发表稿、PDF、ZIP、环境和缓存，因授权尚未确认或体积/可重建性。不改变仓库可见性，不购买存储，不强推，不创建含敏感数据的新仓库。
本地资料包：I:\OneDrive\博士工作\2.论文\驾驶行为异质性\信号控制\LibSignal-master\TRC_RESEARCH_READY，包内PACKAGE_MANIFEST.csv记录每包实在路径/大小/哈希；仅备份与授权传输，不提交GitHub。大型83.7GB父项目原数据仍在原路径，未复制所有可重建tripinfo；通过原资产索引恢复。

## 6. 下一阶段与最少补充
入口：PROJECT_INDEX.md -> RESEARCH_CONTEXT.md -> KNOWN_ISSUES.md -> NEXT_TASK.md -> PERFORMANCE_GATE.md。
先审计1秒排放积分、路由概率/执行动作一致性、哈希复现、训练测试时域与强基线。再做行为信息增量与协同收益验证；正式论文写作暂停。
行为汇总足以继续时空分布探索，不足以标定微观跟驰；AV资料足以做受限特征探索，不足以确认干道自动驾驶校准；排放仅具模型估算及已有预测验证基础，缺实测独立验证。
需要的最少补充：数据/路网/派生统计公开授权边界；可获得的连续长沙轨迹和原始DBNet路径或挂载；TravelOil数据字典和测量定义。Linux需另在真实Linux环境执行验证。

## 7. 最终核验
已推送研究分支并独立读取GitHub上的冒烟测试报告，首个准备提交10cb45c。main未改变。32项首批白名单文件均存在；追加提交仅更新报告和推送回执。
初次比对的1963个文本差异全部是CRLF/LF换行差异，没有把它们认定为算法改动。准备阶段实际代码修改见Git diff。
八个实际ZIP均完成CRC校验；路径、文件数、大小、SHA256以TRC_RESEARCH_READY/PACKAGE_MANIFEST.csv为准。资料包只供本地备份与授权传输。
