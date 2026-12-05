import task  # 导入任务模块
import trainer  # 导入训练器模块
import agent  # 导入智能体模块
import dataset  # 导入数据集模块
from common.registry import Registry  # 从common模块中导入Registry类
from common import interface  # 导入接口模块
from common.utils import *  # 导入通用工具函数
from utils.logger import *  # 导入日志工具函数
import time  # 导入时间模块
from datetime import datetime  # 导入日期时间模块
import argparse  # 导入命令行参数解析模块


def str_to_bool(value):
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes", "y", "on")

# 创建命令行参数解析器
parser = argparse.ArgumentParser(description='Run Experiment')
# 添加线程数参数
parser.add_argument('--thread_num', type=int, default=4, help='number of threads')  # 用于cityflow
# 添加GPU选择参数
parser.add_argument('--ngpu', type=str, default="0",  help='gpu to be used')  # 选择GPU卡
# 添加运行前缀参数
parser.add_argument('--prefix', type=str, default='', help="the number of prefix in this running process")
# 添加随机种子参数
parser.add_argument('--seed', type=int, default=None, help="seed for pytorch backend")
# 添加调试模式参数
parser.add_argument('--debug', type=str_to_bool, default=True)
# 添加接口类型参数
parser.add_argument('--interface', type=str, default="libsumo", choices=['libsumo','traci'], help="interface type")  # libsumo(快)或traci(慢)
# 添加延迟计算方法参数
parser.add_argument('--delay_type', type=str, default="apx", choices=['apx','real'], help="method of calculating delay")  # apx(近似)或real(真实)

# 添加任务类型参数
parser.add_argument('-t', '--task', type=str, default="tsc_preemption_routeEMV", help="task type to run")
# 添加智能体类型参数
parser.add_argument('-a', '--agent', type=str, default="fixedtime", help="agent type of agents in RL environment")
# 添加仿真器类型参数
parser.add_argument('-w', '--world', type=str, default="sumo", choices=['cityflow','sumo'], help="simulator type")
# 添加网络名称参数
parser.add_argument('-n', '--network', type=str, default="changsha4x4", help="network name")
# 添加数据集类型参数
parser.add_argument('-d', '--dataset', type=str, default='onfly', help='type of dataset in training process')

# 解析命令行参数
args = parser.parse_args()
# 设置CUDA可见设备
os.environ["CUDA_VISIBLE_DEVICES"] = args.ngpu

# 根据调试模式设置日志级别
logging_level = logging.INFO
if args.debug:
    logging_level = logging.DEBUG

# 定义Runner类
class Runner:
    def __init__(self, pArgs):
        """
        初始化Runner对象，生成配置并注册到Registry类
        """
        self.config, self.duplicate_config = build_config(pArgs)  # 构建配置
        self.config_registry()  # 注册配置

    def config_registry(self):
        """
        将配置注册到Registry类
        """
        # 注册命令行设置接口
        interface.Command_Setting_Interface(self.config)
        # 注册日志参数接口
        interface.Logger_param_Interface(self.config)
        # 注册 yml 的 world 参数（base.yml/agent.yml 里的 world 区块）
        interface.World_YAML_param_Interface(self.config)
        # 注册仿真环境参数接口，对应configs/sim/*.cfg文件
        interface.World_param_Interface(self.config)
        # 如果配置中启用了图形化模式
        if self.config['model'].get('graphic', False):
            param = Registry.mapping['world_mapping']['setting'].param
            # 根据仿真器类型设置路网路径
            if self.config['command']['world'] in ['cityflow', 'sumo']:
                roadnet_path = param['dir'] + param['roadnetFile']
            else:
                roadnet_path = param['road_file_addr']
            # 注册图形化参数接口
            interface.Graph_World_Interface(roadnet_path)
        # 注册日志路径接口
        interface.Logger_path_Interface(self.config)
        # 如果日志目录不存在，则创建
        if not os.path.exists(Registry.mapping['logger_mapping']['path'].path):
            os.makedirs(Registry.mapping['logger_mapping']['path'].path)
        # 注册训练器参数接口
        interface.Trainer_param_Interface(self.config)
        # 注册模型和智能体参数接口
        interface.ModelAgent_param_Interface(self.config)

    def run(self):
        # 初始化日志记录器
        logger = setup_logging(logging_level)
        # 根据任务类型从Registry中获取训练器tsc_trainer
        self.trainer = Registry.mapping['trainer_mapping']\
            [Registry.mapping['command_mapping']['setting'].param['task']](logger)
        # 根据任务类型从Registry中获取任务
        self.task = Registry.mapping['task_mapping']\
            [Registry.mapping['command_mapping']['setting'].param['task']](self.trainer)
        # 记录开始时间
        start_time = time.time()
        # print(Registry.mapping['world_mapping'][Registry.mapping['command_mapping']['setting'].param['world']])
        # 执行任务
        self.task.run()
        # 记录总耗时
        logger.info(f"Total time taken: {time.time() - start_time}")

# 主程序入口
if __name__ == '__main__':
    test = Runner(args)  # 创建Runner对象
    test.run()  # 运行任务
