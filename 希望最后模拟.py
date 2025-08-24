from enum import Enum
import numpy as np
from typing import List, Dict, Tuple, Optional, Any
from enum import Enum
import time
import random
from dataclasses import dataclass
import matplotlib.pyplot as plt
import os
from scipy.stats import poisson  # 用于泊松过程生成时序

class SchedulerType(Enum):
    FCFS = "fcfs"  # vLLM基础策略
    MLFQ = "mlfq"  # MLFQ策略
    AUTELLIX = "autellix"  # Autellix的PLAS/ATLAS策略

class LoadBalancerType(Enum):
    ROUND_ROBIN = "round_robin"
    LEAST_USED = "least_used"
    LOCALITY_AWARE = "locality_aware"

SHORT_REQUEST_THRESHOLD = 2048  # 短请求token阈值
MULTI_STEP_DECODING_STEPS = 32  # 多步调度间隔
ANTI_STARVATION_THRESHOLD = 2.0  # 反饥饿等待/服务比阈值
TTFT_CACHE_HIT_BONUS=0.5
TPOT_BASE=0.5
TPOT_CACHE_HIT_BONUS=0.5


QUEUE_RANGES = [(0, 10), (10, 30), (30, 60), (60, float('inf'))]  # 优先级队列范围
class SimulationConfig:
    """仿真实验配置参数"""
    trace_type: str = "hotpotqa"  # 支持: sharegpt, bcfl, hotpotqa, mixed
    num_engines: int = 4       # LLM引擎数量
    max_batch_size: int = 32    # 最大批处理大小
    poisson_lambda: float = 1.0  # 泊松过程强度（请求到达率）
    max_iterations: int = 20000  # 最大迭代次数
    output_dir: str = "./results"  # 结果输出目录
    # TTFT/TPOT基准参数（ms）
    base_ttft_cache_hit: float = 50  # KV缓存命中时的首token延迟
    base_ttft_cache_miss: float = 200  # KV缓存未命中时的首token延迟
    base_tpot_cache_hit: float = 20   # KV缓存命中时的输出token延迟
    base_tpot_cache_miss: float = 50  # KV缓存未命中时的输出token延迟
    scheduler_type: SchedulerType = SchedulerType.AUTELLIX  # 新增调度器类型
    load_balancer_type: LoadBalancerType = LoadBalancerType.LOCALITY_AWARE  # 新增负载均衡类型
    enable_prefix_caching: bool = True  # vLLM-opt需要的前缀缓存开关
    def __init__(self,n1,n2,n3):
        self.scheduler_type=n1
        self.load_balancer_type=n2
        self.enable_prefix_caching=n3

class ProgramState(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    STARVED = "starved"

@dataclass
class LLMCall:
    call_id: str
    program_id: str
    arrival_time: float  # 泊松过程生成的到达时间
    prefill_tokens: int  # 预填充token数
    decode_tokens: int   # 解码token数
    trace_type: str  # 所属Trace类型（新增）
    parent_calls: List[str] = None
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    wait_time: float = 1
    service_time: float =1
    queue_index: int = 0
    quanta: float = 0.0
    priority: float = 0.0
    cache_hit: bool = False  # KV缓存是否命中
    # 新增指标：TTFT和TPOT
    ttft: float = 0
    tpot: float = 0
    
       
    

    def __post_init__(self):
        if self.parent_calls is None:
            self.parent_calls = []




class Program:
    def __init__(self, program_id: str, arrival_time: float, trace_type: str, is_multi_threaded: bool = False):
        self.program_id = program_id
        self.arrival_time = arrival_time
        self.trace_type = trace_type  # 所属Trace类型（新增）
        self.llm_calls: List[LLMCall] = []
        self.state = ProgramState.PENDING
        self.completion_time: Optional[float] = None
        self.is_multi_threaded = is_multi_threaded
        
        # 程序级统计
        self.total_service_time = 0.0
        self.total_wait_time = 0.0
        self.active_calls = 0
        self.completed_calls = 0
        self.critical_path_time = 0.0
        self.assigned_engine: Optional[str] = None
        
        # 性能指标
        self.start_time: Optional[float] = None
        self.end_time: Optional[float] = None
        # 新增：程序级TTFT/TPOT统计
        self.avg_ttft = 0.0
        self.avg_tpot = 0.0

    def add_call(self, call: LLMCall):
        self.llm_calls.append(call)
        self.active_calls += 1
        if self.state != ProgramState.RUNNING:
            self.state = ProgramState.RUNNING
            if self.start_time is None:
                self.start_time = call.arrival_time

    def complete_call(self, call: LLMCall):
        self.completed_calls += 1
        self.active_calls -= 1
        self.total_service_time += call.service_time
        self.total_wait_time += call.wait_time
        
        # 更新程序级TTFT/TPOT（新增）
        self.avg_ttft = (self.avg_ttft * (self.completed_calls - 1) + call.ttft) / self.completed_calls
        self.avg_tpot = (self.avg_tpot * (self.completed_calls - 1) + call.tpot) / self.completed_calls
        
        # 多线程关键路径更新
        if self.is_multi_threaded:
            if not call.parent_calls:
                current_path_time = call.service_time
            else:
                parent_max_time = max(self.llm_calls[i].service_time  # 仅使用服务时间
                                for i, c in enumerate(self.llm_calls) if c.call_id in call.parent_calls
                 ) if call.parent_calls else 0
               
                current_path_time = parent_max_time + call.service_time
            
            if current_path_time > self.critical_path_time:
                self.critical_path_time = current_path_time
        
        # 检查程序完成
        if self.active_calls == 0:
            self.state = ProgramState.COMPLETED
            self.completion_time = call.end_time
            self.end_time = call.end_time

    def calculate_program_level_latency(self) -> Tuple[float, int, float]:
        if self.end_time is None or self.start_time is None:
            return (0.0, 0, 0.0)
            
        total_time = self.end_time - self.start_time
        total_tokens = sum(call.prefill_tokens + call.decode_tokens for call in self.llm_calls)
        return (total_time / total_tokens if total_tokens > 0 else 0, 
                total_tokens, 
                total_time)


class Engine:
    def __init__(self, engine_id: str, max_batch_size: int = 8, config: SimulationConfig = None):
        self.engine_id = engine_id
        self.max_batch_size = max_batch_size
        self.config = config or SimulationConfig()  # 配置参数（新增）
        self.queues: List[List[LLMCall]] = [[] for _ in range(len(QUEUE_RANGES))]
        self.running_calls: List[LLMCall] = []
        self.available_time = 0.0
        self.stats = {
            "total_calls": 30,
            "cache_hits": 0,
            "prefill_tokens": 20,
            "decode_tokens": 20,
            "swap_count": 0,
            "swap_time": 0.0,
            "scheduler_time": 0.0,
            "multi_step_batches": 0,
            "swap_saved": 0,
            # 新增TTFT/TPOT统计
            "total_ttft": 1.0,
            "total_tpot": 2.0
        }
        self.kv_cache: Dict[str, Any] = {}  # KV缓存
        self.kv_cache_size = 0
        self.max_cache_size = 10000  # 最大缓存大小
        self.programs: Dict[str, Program] = {} 
    def has_work(self) -> bool:
        return len(self.running_calls) > 0 or any(len(q) > 0 for q in self.queues)


# ============================ 调度核心组件 ============================
@dataclass
class ProcessTableEntry:
    program_id: str
    service_time: float = 0.0
    wait_time: float = 0.0
    critical_path_time: float = 0.0
    engine_id: Optional[str] = None
    last_arrival_time: float = 0.0
    last_completion_time: float = 0.0
    active_threads: int = 0


class ProgramPrioritizer:
    def __init__(self, num_priority_queues: int = len(QUEUE_RANGES), queue_ranges: List[Tuple[float, float]] = QUEUE_RANGES):
        self.num_priority_queues = num_priority_queues
        self.queue_ranges = queue_ranges
        self.process_table: Dict[str, ProcessTableEntry] = {}

    def initialize_program(self, program: Program, engine_id: Optional[str] = None):
        self.process_table[program.program_id] = ProcessTableEntry(
            program_id=program.program_id,
            engine_id=engine_id,
            last_arrival_time=program.arrival_time
        )

    def update_process_table(self, call: LLMCall, program: Program):
        if call.program_id not in self.process_table:
            return
            
        entry = self.process_table[call.program_id]
        entry.service_time = program.total_service_time
        entry.wait_time = program.total_wait_time
        entry.last_completion_time = call.end_time or 0.0
        entry.active_threads = program.active_calls
        
        if program.is_multi_threaded:
            entry.critical_path_time = program.critical_path_time

    def calculate_priority(self, call: LLMCall, program: Program) -> float:
        if call.program_id not in self.process_table:
            self.initialize_program(program)
            
        if not program.is_multi_threaded:
            call.priority= program.total_service_time
            return program.total_service_time
        else:
            call.priority= program.critical_path_time
            return program.critical_path_time

    def assign_queue(self, priority: float) -> int:
        for i, (low, high) in enumerate(self.queue_ranges):
            if low <= priority < high:
                return i
        return self.num_priority_queues - 1

    def get_queue_quanta(self, queue_index: int) -> float:
        quanta = [2.0, 5.0, 10.0, 20.0]
        return quanta[queue_index] if queue_index < len(quanta) else 20.0


class MemoryManager:
    def __init__(self, multi_step_decoding_steps: int = MULTI_STEP_DECODING_STEPS):
        self.multi_step_decoding_steps = multi_step_decoding_steps
        self.active_batches: Dict[str, Tuple[List[LLMCall], int]] = {}

    def prepare_multi_step_batch(self, engine: Engine, current_batch: List[LLMCall]) -> Tuple[List[LLMCall], int]:
        self.active_batches[engine.engine_id] = (current_batch, 0)
        engine.stats["multi_step_batches"] += 1
        return current_batch, self.multi_step_decoding_steps

    def check_batch_continuation(self, engine: Engine, current_time: float) -> Tuple[bool, int]:
        if engine.engine_id not in self.active_batches:
            return False, 0
            
        current_batch, steps_executed = self.active_batches[engine.engine_id]
        
        if steps_executed < self.multi_step_decoding_steps:
            completed_in_batch = any(call.decode_tokens <= steps_executed for call in current_batch)
            if completed_in_batch:
                return False, steps_executed
            else:
                self.active_batches[engine.engine_id] = (current_batch, steps_executed + 1)
                return True, 1
        else:
            del self.active_batches[engine.engine_id]
            return False, steps_executed

    def swap_kv_cache(self, engine: Engine, incoming_calls: List[LLMCall]) -> float:
        required_tokens = sum(call.prefill_tokens + call.decode_tokens for call in incoming_calls)
        current_used = engine.kv_cache_size
        
        if current_used + required_tokens <= engine.max_cache_size:
            engine.stats["swap_saved"] += 1
            return 0.0
            
        swap_start = time.time()
        engine.stats["swap_count"] += 1
        
        # LRU缓存替换
        if engine.kv_cache:
            least_recent_key = next(iter(engine.kv_cache.keys()))
            del engine.kv_cache[least_recent_key]
            engine.kv_cache_size -= required_tokens
            
        swap_time = max(0.001, (required_tokens / 1000) * 0.1)
        engine.stats["swap_time"] += swap_time
        
        return (time.time() - swap_start) + swap_time

class PreemptiveScheduler:
    def __init__(self, prioritizer: ProgramPrioritizer, 
                 anti_starvation_threshold: float = ANTI_STARVATION_THRESHOLD,
                 memory_manager: MemoryManager = None,
                 scheduler_type: SchedulerType = SchedulerType.AUTELLIX):  # 新增参数

        self.prioritizer = prioritizer
        self.anti_starvation_threshold = anti_starvation_threshold
        self.memory_manager = memory_manager 
        self.scheduler_type = scheduler_type
      
        # 原有初始化...
    def add_call_to_queue(self, engine: Engine, call: LLMCall, program: Program, current_time: float):
        call.priority = self.prioritizer.calculate_priority(call, program)
        call.queue_index = self.prioritizer.assign_queue(call.priority)
        call.quanta = self.prioritizer.get_queue_quanta(call.queue_index)
        
        engine.queues[call.queue_index].append(call)
        engine.stats["total_calls"] += 1
        if call.start_time is None:
            call.start_time = current_time

    def check_anti_starvation(self, engine: Engine, program: Program) -> List[LLMCall]:
        promoted_calls = []
        entry = self.prioritizer.process_table.get(program.program_id)
        
        if entry and entry.wait_time > 0 and entry.service_time > 0:
            wait_service_ratio = entry.wait_time / entry.service_time
            if wait_service_ratio >= self.anti_starvation_threshold:
                for queue_idx in range(len(engine.queues)):
                    for call in engine.queues[queue_idx]:
                        if call.program_id == program.program_id:
                            engine.queues[queue_idx].remove(call)
                            call.queue_index = 0
                            call.quanta = self.prioritizer.get_queue_quanta(0)
                            engine.queues[0].append(call)
                            promoted_calls.append(call)
        
        return promoted_calls

    def demote_calls(self, engine: Engine):
        demoted_calls = []
        for queue_idx in range(len(engine.queues)):
            calls_to_demote = [call for call in engine.queues[queue_idx] if call.quanta <= 0]
            for call in calls_to_demote:
                engine.queues[queue_idx].remove(call)
                new_queue_idx = min(queue_idx + 1, len(engine.queues) - 1)
                call.queue_index = new_queue_idx
                call.quanta = self.prioritizer.get_queue_quanta(new_queue_idx)
                engine.queues[new_queue_idx].append(call)
                demoted_calls.append(call)
        return demoted_calls


    def calculate_priority(self, call: LLMCall, program: Program) -> float:
        # 根据调度类型计算优先级
        if self.scheduler_type == SchedulerType.FCFS:
            return 0.0  # FCFS无优先级区分
        elif self.scheduler_type == SchedulerType.MLFQ:
            # MLFQ新任务默认最高优先级
            return 0.0 if not call.start_time else call.service_time
        else:  # AUTELLIX
            return self.prioritizer.calculate_priority(call, program)

    def assign_queue(self, priority: float) -> int:
        if self.scheduler_type == SchedulerType.FCFS:
            return 0  # FCFS仅用单队列
        elif self.scheduler_type == SchedulerType.MLFQ:
            # MLFQ新任务进最高优先级队列
            return 0 if priority == 0 else self.prioritizer.assign_queue(priority)
        else:
            return self.prioritizer.assign_queue(priority)
    def schedule_next_batch(self, engine: Engine, current_time: float) -> Tuple[List[LLMCall], int]:
        if self.scheduler_type == SchedulerType.FCFS:
            # FCFS逻辑：不抢占，按顺序取任务
            if engine.running_calls and not any(call.end_time for call in engine.running_calls):
                return engine.running_calls, 1  # 继续运行当前批次
            # 从单队列取任务
            batch = []
            while engine.queues[0] and len(batch) < engine.max_batch_size:
                batch.append(engine.queues[0].pop(0))
            return batch, 1
        else:
            # 原有调度逻辑...
            can_continue, steps = self.memory_manager.check_batch_continuation(engine, current_time)
            if can_continue:
                return self.memory_manager.active_batches[engine.engine_id][0], steps
            start_time = time.time()
            batch = []# 按优先级取调用
            for queue in engine.queues:
                while queue and len(batch) < engine.max_batch_size:
                    call = queue.pop(0)
                    batch.append(call)
                    call.wait_time += current_time - call.start_time
                    call.start_time = current_time
        
        # KV缓存swap
            swap_time = self.memory_manager.swap_kv_cache(engine, batch)
        
        # 准备多步批次
            if batch:
                batch, steps = self.memory_manager.prepare_multi_step_batch(engine, batch)
            else:
                steps = 0
        
            engine.stats["scheduler_time"] += (time.time() - start_time) + swap_time
            return batch, steps

class LocalityAwareLoadBalancer:
    def __init__(self, short_request_threshold: int = SHORT_REQUEST_THRESHOLD):
        self.short_request_threshold = short_request_threshold
        self.engines: Dict[str, Engine] = {}

    def add_engine(self, engine: Engine):
        self.engines[engine.engine_id] = engine

    def get_least_used_engine(self) -> Engine:
        if not self.engines:
            raise ValueError("No engines available")
            
        def engine_load(engine: Engine) -> int:
            queue_load = sum(len(q) for q in engine.queues)
            running_load = len(engine.running_calls)
            return queue_load + running_load
            
        return min(self.engines.values(), key=engine_load)

    def assign_call(self, call: LLMCall, program: Program, prioritizer: ProgramPrioritizer) -> Engine:
        total_tokens = call.prefill_tokens + call.decode_tokens
        
        # 长请求保持数据locality
        if program.assigned_engine and program.assigned_engine in self.engines:
            if total_tokens > self.short_request_threshold:
                return self.engines[program.assigned_engine]
        
        # 短请求或新程序：分配到负载最小的引擎
        target_engine = self.get_least_used_engine()
        
        # 首次分配时绑定引擎
        if not program.assigned_engine:
            program.assigned_engine = target_engine.engine_id
            entry = prioritizer.process_table.get(program.program_id)
            if entry:
                entry.engine_id = target_engine.engine_id
                
        return target_engine

    def calculate_cache_hit_rate(self, call: LLMCall, engine: Engine) -> float:
        # 检查KV缓存命中（新增：影响TTFT/TPOT）
        call.cache_hit = call.program_id in engine.kv_cache
        
        if call.cache_hit:
            if call.prefill_tokens > self.short_request_threshold:
                hit_rate = max(0.7, 1.0 - (call.prefill_tokens / 10000))
            else:
                hit_rate = 0.3
            engine.stats["cache_hits"] += hit_rate * call.prefill_tokens
            return hit_rate
        else:
            engine.kv_cache[call.program_id] = True 
            engine.kv_cache[call.program_id] = call.prefill_tokens + call.decode_tokens  # 存储token数
            engine.kv_cache_size += call.prefill_tokens + call.decode_tokens  # 累加大小
            return 0.0

    '''def calculate_cache_hit_rate(self, call: LLMCall, engine: Engine) -> float:
        # 增强prefix-caching：检查程序内前缀共享
        if self.config.enable_prefix_caching and call.program_id in engine.kv_cache:
            # 基于前缀长度计算命中率
            prefix_len = min(call.prefill_tokens, len(engine.kv_cache[call.program_id]))
            call.cache_hit = True
            return prefix_len / call.prefill_tokens
        return super().calculate_cache_hit_rate(call, engine)
   '''

# ============================ 仿真系统主类 ============================
class AutellixSchedulingSystem:
    def __init__(self, name: str, config: SimulationConfig):
        self.name = name
        self.config = config  # 配置参数（新增）
        self.current_time = 0.0
        self.programs: Dict[str, Program] = {}
        self.completed_programs: List[Program] = []
        self.pending_calls: List[LLMCall] = []
        
        # 初始化核心组件
        self.memory_manager = MemoryManager()
        self.prioritizer = ProgramPrioritizer()
        
        self.load_balancer = LocalityAwareLoadBalancer()
        self.scheduler = PreemptiveScheduler(
            self.prioritizer,
            memory_manager=self.memory_manager,
            scheduler_type=config.scheduler_type  # 新增参数
        )
        # 添加引擎（数量由配置决定）
        for i in range(config.num_engines):
            engine = Engine(f"engine_{i}", config.max_batch_size, config)
            engine.programs = self.programs
            self.load_balancer.add_engine(engine)

    def add_program(self, program: Program):
        self.programs[program.program_id] = program
        self.prioritizer.initialize_program(program)

    def add_call(self, call: LLMCall):
        if call.program_id not in self.programs:
            raise ValueError(f"Program {call.program_id} not found")
        self.programs[call.program_id].add_call(call)
        self.pending_calls.append(call)

    def _process_arriving_calls(self):
        arriving_calls = [call for call in self.pending_calls if call.arrival_time <= self.current_time]
        for call in arriving_calls:
            self.pending_calls.remove(call)
            program = self.programs[call.program_id]
            engine = self.load_balancer.assign_call(call, program, self.prioritizer)
            self.load_balancer.calculate_cache_hit_rate(call, engine)
            self.scheduler.add_call_to_queue(engine, call, program, self.current_time)

    def run_simulation(self) -> Dict[str, Any]:
        """运行仿真主循环（使用配置参数）"""
        iteration = 0
        while iteration < self.config.max_iterations:
            iteration += 1
            
            # 确定下一个事件时间
            next_event_time = float('inf')
            for engine in self.load_balancer.engines.values():
                if engine.available_time < next_event_time:
                    next_event_time = engine.available_time
            if self.pending_calls:
                next_arrival = min(call.arrival_time for call in self.pending_calls)
                next_event_time = min(next_event_time, next_arrival)
            self.current_time = next_event_time
            
            # 处理到达的调用
            self._process_arriving_calls()
            
            # 检查是否所有程序完成
            all_completed = all(p.state == ProgramState.COMPLETED for p in self.programs.values())
            all_idle = all(not engine.has_work() for engine in self.load_balancer.engines.values())
            if all_completed and all_idle and not self.pending_calls:
                print(f"所有程序完成，总时间: {self.current_time:.2f}s")
                break
            
            # 处理每个引擎的调度
            for engine in self.load_balancer.engines.values():
                if engine.available_time > self.current_time:
                    continue
                
                # 检查反饥饿
                for program in self.programs.values():
                    if program.program_id == engine.engine_id.split("_")[1]:
                        self.scheduler.check_anti_starvation(engine, program)
                
                # 降级时间片用完的调用
                self.scheduler.demote_calls(engine)
                
                # 调度下一批调用
                batch, steps = self.scheduler.schedule_next_batch(engine, self.current_time)
                
                if batch:
                    # 计算执行时间（基于TTFT/TPOT建模，新增）
                    execution_time = 0.0
                    for call in batch:
                        # 计算TTFT（首token延迟）
                        if call.ttft == 0:  # 首次执行
                            call.ttft = (self.config.base_ttft_cache_hit if call.cache_hit 
                                        else self.config.base_ttft_cache_miss) / 1000  # 转换为秒
                        # 计算TPOT（每输出token延迟）
                        call.tpot = (self.config.base_tpot_cache_hit if call.cache_hit 
                                    else self.config.base_tpot_cache_miss) / 1000  # 转换为秒
                        # 总执行时间 = TTFT + 解码token数 * TPOT
                        call_exec_time = call.ttft + call.decode_tokens * call.tpot
                        execution_time = max(execution_time, call_exec_time)  # 取批次中最大执行时间
                    
                    engine.available_time = self.current_time + execution_time
                    
                    # 更新调用状态
                    for call in batch:
                        call.service_time += execution_time
                        call.quanta -= execution_time
                        # 检查是否完成
                        if call.service_time >= (call.ttft + call.decode_tokens * call.tpot):
                            call.end_time = engine.available_time
                            program = self.programs[call.program_id]
                            program.complete_call(call)
                            self.prioritizer.update_process_table(call, program)
                            # 记录引擎TTFT/TPOT统计（新增）
                            engine.stats["total_ttft"] += call.ttft
                            engine.stats["total_tpot"] += call.tpot
                            # 记录完成程序
                            if program.state == ProgramState.COMPLETED and program not in self.completed_programs:
                                self.completed_programs.append(program)
                    engine.running_calls = batch
                else:
                    engine.available_time = self.current_time + 0.001  # 空闲时推进时间
        
        # 标记未完成程序为STARVED
        for program in self.programs.values():
            if program.state not in (ProgramState.COMPLETED, ProgramState.STARVED):
                program.state = ProgramState.STARVED
                self.completed_programs.append(program)
                
        return self.get_metrics()

    def get_metrics(self) -> Dict[str, Any]:
        """计算实验指标（包含TTFT/TPOT）"""
        '''if not self.completed_programs:
            return {
                    "system_name": 0,
                "config": {},  # 记录配置参数
                "program_level_token_latency": 0,
                "makespan": 0,
                "throughput": 0,
                # 新增TTFT/TPOT指标
                "avg_ttft":0,
                "avg_tpot": 0,
                "p95_ttft": 0,
                "p95_tpot": 0,
                # 原有指标
                "p95_latency": 0,
                "p99_latency": 0,
                "cache_hit_rate": 0,
                "avg_wait_exec_ratio": 0,
                "total_swaps": 0,
                "avg_swap_time": 0,
                "swaps_saved": 0,
                "total_programs": len(self.programs),
                "completed_programs": 0,
                "starved_programs": 0,
                "scheduler_overhead": 0,
                "trace_distribution": 0 }
         '''   
        try:
            # 基础指标
            completion_times = [p.completion_time for p in self.completed_programs if p.completion_time]
            makespan = max(completion_times) if completion_times else 0
            
            # 程序级延迟与新增TTFT/TPOT
            latencies_tt = [p.calculate_program_level_latency() for p in self.completed_programs]
            program_latencies = [t[0] for t in latencies_tt]
            avg_ttft_all = [p.avg_ttft for p in self.completed_programs]  # 新增
            avg_tpot_all = [p.avg_tpot for p in self.completed_programs]  # 新增
            
            avg_latency = np.mean(program_latencies) if program_latencies else 0
            p95_latency = np.percentile(program_latencies, 95) if program_latencies else 0
            p99_latency = np.percentile(program_latencies, 99) if program_latencies else 0
            
            # 吞吐量
            throughput = len(self.completed_programs) / makespan if makespan > 0 else 0
            
            # 缓存命中率
            total_tokens = sum(t[1] for t in latencies_tt)
            total_cache_hits = sum(e.stats["cache_hits"] for e in self.load_balancer.engines.values())
            cache_hit_rate = total_cache_hits / total_tokens if total_tokens > 0 else 0
            
            # 等待/执行比
            wait_exec_ratios = [p.total_wait_time / p.total_service_time 
                              for p in self.completed_programs if p.total_service_time > 0]
            avg_wait_exec_ratio = np.mean(wait_exec_ratios) if wait_exec_ratios else 0
            
            # 内存管理指标
            total_swaps = sum(e.stats["swap_count"] for e in self.load_balancer.engines.values())
            total_swap_time = sum(e.stats["swap_time"] for e in self.load_balancer.engines.values())
            avg_swap_time = total_swap_time / (total_swaps + 1)
            swaps_saved = sum(e.stats["swap_saved"] for e in self.load_balancer.engines.values())
            
            # 完成/未完成统计
            completed_count = len([p for p in self.completed_programs if p.state == ProgramState.COMPLETED])
            starved_count = len(self.completed_programs) - completed_count
            
            # Trace类型分布统计（新增）
            trace_distribution = {}
            for p in self.completed_programs:
                trace_type = p.trace_type
                trace_distribution[trace_type] = trace_distribution.get(trace_type, 0) + 1
            
            return {
                # 核心配置与指标
                "system_name": self.name,
                "config": self.config.__dict__,  # 记录配置参数
                "program_level_token_latency": avg_latency,
                "makespan": makespan,
                "throughput": throughput,
                # 新增TTFT/TPOT指标
                "avg_ttft": np.mean(avg_ttft_all) if avg_ttft_all else 0,
                "avg_tpot": np.mean(avg_tpot_all) if avg_tpot_all else 0,
                "p95_ttft": np.percentile(avg_ttft_all, 95) if avg_ttft_all else 0,
                "p95_tpot": np.percentile(avg_tpot_all, 95) if avg_tpot_all else 0,
                # 原有指标
                "p95_latency": p95_latency,
                "p99_latency": p99_latency,
                "cache_hit_rate": cache_hit_rate,
                "avg_wait_exec_ratio": avg_wait_exec_ratio,
                "total_swaps": total_swaps,
                "avg_swap_time": avg_swap_time,
                "swaps_saved": swaps_saved,
                "total_programs": len(self.programs),
                "completed_programs": completed_count,
                "starved_programs": starved_count,
                "scheduler_overhead": sum(e.stats["scheduler_time"] for e in self.load_balancer.engines.values()),
                "trace_distribution": trace_distribution  # Trace类型分布
            }
        except Exception as e:
            print(f"指标计算错误: {str(e)}")
            return {}


# ============================ Trace数据生成与加载（新增）============================
class TraceLoader:
   
    """Trace数据加载器，生成符合不同Trace特征的请求"""
    @staticmethod
    def generate_trace_data(num_programs: int, trace_type: str, poisson_lambda: float) -> List[Program]:
        """生成指定类型的Trace数据，并用泊松过程添加时序"""
        programs = []
        current_time = 0.0
        
        for i in range(num_programs):
            # 泊松过程生成到达时间间隔
            inter_arrival = poisson.rvs(mu=poisson_lambda, size=1)[0] / 10  # 转换为秒级间隔
            current_time += inter_arrival
            
            # 根据Trace类型生成不同特征的请求
            if trace_type == "mixed":
                # 混合类型：随机选择子类型
                sub_type = random.choice(["sharegpt", "bcfl", "hotpotqa"])
                # 获取当前子类型的特征
                prefill, decode, is_multi_threaded, calls_per_program = TraceLoader._generate_program_features(sub_type)
                program_id = f"prog_mixed_{sub_type}_{i}"
            else:
                # 单一类型：直接生成特征
                prefill, decode, is_multi_threaded, calls_per_program = TraceLoader._generate_program_features(trace_type)
                program_id = f"prog_{trace_type}_{i}"
            
            # 创建程序并添加调用
            program = Program(
                program_id=program_id,
                arrival_time=current_time,
                trace_type=trace_type if trace_type != "mixed" else sub_type  # 记录实际子类型
            )
            parent_calls = []
            for j in range(calls_per_program):
                call_id = f"{program_id}_call_{j}"
                call = LLMCall(
                    call_id=call_id,
                    program_id=program_id,
                    arrival_time=current_time,
                    prefill_tokens=prefill,
                    decode_tokens=decode,
                    trace_type=trace_type,
                    parent_calls=parent_calls.copy()  # 继承父调用
                )
                program.add_call(call)
                # 多线程时，后续调用可并行（父调用为空）；否则按顺序依赖
                if not is_multi_threaded:
                    parent_calls = [call_id]
            
            programs.append(program)
        
        return programs
    
    @staticmethod
    def _generate_program_features(trace_type: str) -> tuple:
        """生成单个程序的特征（内部辅助方法）"""
        if trace_type == "sharegpt":
            # ShareGPT特征：对话式，prefill中等，decode较长
            prefill = random.randint(512, 4096)
            decode = random.randint(256, 2048)
            is_multi_threaded = random.random() < 0.2  # 20%多线程
            calls_per_program = random.randint(1, 3)  # 1-3个调用
        elif trace_type == "bcfl":
            # BCFL特征：函数调用，prefill较短，decode较短
            prefill = random.randint(128, 1024)
            decode = random.randint(128, 256)
            is_multi_threaded = random.random() < 0.6  # 60%多线程（原注释40%可能笔误，以代码为准）
            calls_per_program = random.randint(2, 5)  # 2-5个调用
        elif trace_type == "hotpotqa":
            # HotpotQA特征：问答式，prefill较长，decode中等
            prefill = random.randint(2048, 4096)
            decode = random.randint(256, 512)
            is_multi_threaded = random.random() < 0.3  # 30%多线程
            calls_per_program = random.randint(1, 2)  # 1-2个调用
        else:
            raise ValueError(f"不支持的Trace类型: {trace_type}")
        
        return prefill, decode, is_multi_threaded, calls_per_program
    """Trace数据加载器，生成符合不同Trace特征的请求"""
    '''@staticmethod
    def generate_trace_data(num_programs: int, trace_type: str, poisson_lambda: float) -> List[Program]:
        """生成指定类型的Trace数据，并用泊松过程添加时序"""
        programs = []
        current_time = 0.0
        
        for i in range(num_programs):
            # 泊松过程生成到达时间间隔
            inter_arrival = poisson.rvs(mu=poisson_lambda, size=1)[0] / 10  # 转换为秒级间隔
            current_time += inter_arrival
            program_id = f"prog_{trace_type}_{i}"
            
            # 根据Trace类型生成不同特征的请求
            if trace_type == "sharegpt":
                # ShareGPT特征：对话式，prefill中等，decode较长
                prefill = random.randint(512, 4096)
                decode = random.randint(256, 2048)
                is_multi_threaded = random.random() < 0.2  # 20%多线程
                calls_per_program = random.randint(1, 3)  # 1-3个调用
            elif trace_type == "bcfl":
                # BCFL特征：函数调用，prefill较短，decode较短
                prefill = random.randint(128, 1024)
                decode = random.randint(128, 256)
                is_multi_threaded = random.random() < 0.6  # 40%多线程
                calls_per_program = random.randint(2, 5)  # 2-5个调用
            elif trace_type == "hotpotqa":
                # HotpotQA特征：问答式，prefill较长，decode中等
                prefill = random.randint(2048, 4096)
                decode = random.randint(256, 512)
                is_multi_threaded = random.random() < 0.3  # 30%多线程
                calls_per_program = random.randint(1, 2)  # 1-2个调用
            else:  # mixed
                # 混合Trace：随机选择一种类型的特征
                #sub_type = random.choice(["sharegpt", "bcfl", "hotpotqa"])
                #return TraceLoader.generate_trace_data(num_programs, sub_type, poisson_lambda)
                sub_types = ["sharegpt", "bcfl", "hotpotqa"]
                for _ in range(num_programs):
                    sub_type = random.choice(sub_types)  # 每个程序单独选类型
                    program = TraceLoader._generate_single_program(sub_type)  # 假设存在生成单个程序的方法
                    programs.append(program)
            
       
            # 创建程序
            program = Program(
                program_id=program_id,
                arrival_time=current_time,
                trace_type=trace_type,
                is_multi_threaded=is_multi_threaded
            )
            
            # 为程序添加多个调用
            parent_calls=random.choice(parent_calls) if parent_calls and is_multi_threaded else []
            for j in range(calls_per_program):
                call = LLMCall(
                    call_id=f"{program_id}_call_{j}",
                    program_id=program_id,
                    arrival_time=current_time + random.uniform(0, 1),  # 调用到达时间在程序之后
                    prefill_tokens=prefill,
                    decode_tokens=decode,
                    trace_type=trace_type,
                    parent_calls=random.choice(parent_calls) if parent_calls and is_multi_threaded else []
                )
                program.add_call(call)
                parent_calls.append(call.call_id)
            
            programs.append(program)
        
        return programs
'''


class RoundRobinLoadBalancer(LocalityAwareLoadBalancer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.last_assigned_index = -1  # 记录上次分配的引擎索引

    def assign_call(self, call: LLMCall, program: Program, prioritizer: ProgramPrioritizer) -> Engine:
        # 轮询分配：按引擎列表顺序循环分配
        engine_ids = list(self.engines.keys())
        self.last_assigned_index = (self.last_assigned_index + 1) % len(engine_ids)
        return self.engines[engine_ids[self.last_assigned_index]]

# 原有LeastUsed逻辑复用LocalityAwareLoadBalancer的get_least_used_engine
class LeastUsedLoadBalancer(LocalityAwareLoadBalancer):
    def assign_call(self, call: LLMCall, program: Program, prioritizer: ProgramPrioritizer) -> Engine:
        return self.get_least_used_engine()
class AutellixSchedulingSystem:

        

    def __init__(self, name: str, config: SimulationConfig):
        self.name = name
        self.config = config  # 配置参数（新增）
        self.current_time = 0.0
        self.programs: Dict[str, Program] = {}
        self.completed_programs: List[Program] = []
        self.pending_calls: List[LLMCall] = []
        
        # 初始化核心组件
        self.memory_manager = MemoryManager()
        self.prioritizer = ProgramPrioritizer()
        self.scheduler = PreemptiveScheduler(self.prioritizer, memory_manager=self.memory_manager)
        if config.load_balancer_type == LoadBalancerType.ROUND_ROBIN:
            self.load_balancer = RoundRobinLoadBalancer()
        elif config.load_balancer_type == LoadBalancerType.LEAST_USED:
            self.load_balancer = LeastUsedLoadBalancer()
        else:
            self.load_balancer = LocalityAwareLoadBalancer()
        
        # 添加引擎（数量由配置决定）
        for i in range(config.num_engines):
            engine = Engine(f"engine_{i}", config.max_batch_size, config)
            self.load_balancer.add_engine(engine)
            

    def add_program(self, program: Program):
        self.programs[program.program_id] = program
        self.prioritizer.initialize_program(program)

    def add_call(self, call: LLMCall):
        if call.program_id not in self.programs:
            raise ValueError(f"Program {call.program_id} not found")
        self.programs[call.program_id].add_call(call)
        self.pending_calls.append(call)

    def _process_arriving_calls(self):
        arriving_calls = [call for call in self.pending_calls if call.arrival_time <= self.current_time]
        for call in arriving_calls:
            self.pending_calls.remove(call)
            program = self.programs[call.program_id]
            engine = self.load_balancer.assign_call(call, program, self.prioritizer)
            self.load_balancer.calculate_cache_hit_rate(call, engine)
            self.scheduler.add_call_to_queue(engine, call, program, self.current_time)

    def run_simulation(self) -> Dict[str, Any]:
        """运行仿真主循环（使用配置参数）"""
        iteration = 0
        while iteration < self.config.max_iterations:
            iteration += 1
            
            # 确定下一个事件时间
            next_event_time = float('inf')
            for engine in self.load_balancer.engines.values():
                if engine.available_time < next_event_time:
                    next_event_time = engine.available_time
            if self.pending_calls:
                next_arrival = min(call.arrival_time for call in self.pending_calls)
                next_event_time = min(next_event_time, next_arrival)
            self.current_time = next_event_time
            
            # 处理到达的调用
            self._process_arriving_calls()
            
            # 检查是否所有程序完成
            all_completed = all(p.state == ProgramState.COMPLETED for p in self.programs.values())
            all_idle = all(not engine.has_work() for engine in self.load_balancer.engines.values())
            if all_completed and all_idle and not self.pending_calls:
                print(f"所有程序完成，总时间: {self.current_time:.2f}s")
                break
            
            # 处理每个引擎的调度
            for engine in self.load_balancer.engines.values():
                if engine.available_time > self.current_time:
                    continue
                
                # 检查反饥饿
                for program in self.programs.values():
                    if program.program_id == engine.engine_id.split("_")[1]:
                        self.scheduler.check_anti_starvation(engine, program)
                
                # 降级时间片用完的调用
                self.scheduler.demote_calls(engine)
                
                # 调度下一批调用
                batch, steps = self.scheduler.schedule_next_batch(engine, self.current_time)
                
                if batch:
                    # 计算执行时间（基于TTFT/TPOT建模，新增）
                    execution_time = 0.0
                    for call in batch:
                        # 计算TTFT（首token延迟）
                        if call.ttft == 0:  # 首次执行
                            call.ttft = (self.config.base_ttft_cache_hit if call.cache_hit 
                                        else self.config.base_ttft_cache_miss) / 1000  # 转换为秒
                        # 计算TPOT（每输出token延迟）
                        call.tpot = (self.config.base_tpot_cache_hit if call.cache_hit 
                                    else self.config.base_tpot_cache_miss) / 1000  # 转换为秒
                        # 总执行时间 = TTFT + 解码token数 * TPOT
                        call_exec_time = call.ttft + call.decode_tokens * call.tpot
                        execution_time = max(execution_time, call_exec_time)  # 取批次中最大执行时间
                    
                    engine.available_time = self.current_time + execution_time
                    
                    # 更新调用状态
                    for call in batch:
                        call.service_time += execution_time
                        call.quanta -= execution_time
                        # 检查是否完成
                        if call.service_time >= (call.ttft + call.decode_tokens * call.tpot):
                            call.end_time = engine.available_time
                            program = self.programs[call.program_id]
                            program.complete_call(call)
                            self.prioritizer.update_process_table(call, program)
                            # 记录引擎TTFT/TPOT统计（新增）
                            engine.stats["total_ttft"] += call.ttft
                            engine.stats["total_tpot"] += call.tpot
                            # 记录完成程序
                            if program.state == ProgramState.COMPLETED and program not in self.completed_programs:
                                self.completed_programs.append(program)
                    engine.running_calls = batch
                else:
                    engine.available_time = self.current_time + 0.001  # 空闲时推进时间
        
        # 标记未完成程序为STARVED
        for program in self.programs.values():
            if program.state not in (ProgramState.COMPLETED, ProgramState.STARVED):
                program.state = ProgramState.STARVED
                self.completed_programs.append(program)
        print(f"完成的程序数: {len([p for p in self.completed_programs if p.state == ProgramState.COMPLETED])}")        
        return self.get_metrics()

    def get_metrics(self) -> Dict[str, Any]:
        """计算实验指标（包含TTFT/TPOT）"""
        '''if not self.completed_programs:
            return {
                    "system_name": 0,
                "config": {},  # 记录配置参数
                "program_level_token_latency": 0,
                "makespan": 0,
                "throughput": 0,
                # 新增TTFT/TPOT指标
                "avg_ttft":0,
                "avg_tpot": 0,
                "p95_ttft": 0,
                "p95_tpot": 0,
                # 原有指标
                "p95_latency": 0,
                "p99_latency": 0,
                "cache_hit_rate": 0,
                "avg_wait_exec_ratio": 0,
                "total_swaps": 0,
                "avg_swap_time": 0,
                "swaps_saved": 0,
                "total_programs": len(self.programs),
                "completed_programs": 0,
                "starved_programs": 0,
                "scheduler_overhead": 0,
                "trace_distribution": 0 }
          '''  
        try:
            # 基础指标
            completion_times = [p.completion_time for p in self.completed_programs if p.completion_time]
            makespan = max(completion_times) if completion_times else 1.0
            
            # 程序级延迟与新增TTFT/TPOT
            latencies_tt = [p.calculate_program_level_latency() for p in self.completed_programs]
            program_latencies = [t[0] for t in latencies_tt]
            avg_ttft_all = [p.avg_ttft for p in self.completed_programs]  # 新增
            avg_tpot_all = [p.avg_tpot for p in self.completed_programs]  # 新增
            
            avg_latency = np.mean(program_latencies) if program_latencies else 0
            p95_latency = np.percentile(program_latencies, 95) if program_latencies else 0
            p99_latency = np.percentile(program_latencies, 99) if program_latencies else 0
            
            # 吞吐量
            throughput = len(self.completed_programs) / makespan if makespan > 0 else 0
            
            # 缓存命中率
            total_tokens = sum(t[1] for t in latencies_tt)
            total_cache_hits = sum(e.stats["cache_hits"] for e in self.load_balancer.engines.values())
            cache_hit_rate = total_cache_hits / total_tokens if total_tokens > 0 else 0
            
            # 等待/执行比
            wait_exec_ratios = [p.total_wait_time / p.total_service_time 
                              for p in self.completed_programs if p.total_service_time > 0]
            avg_wait_exec_ratio = np.mean(wait_exec_ratios) if wait_exec_ratios else 0
            
            # 内存管理指标
            total_swaps = sum(e.stats["swap_count"] for e in self.load_balancer.engines.values())
            total_swap_time = sum(e.stats["swap_time"] for e in self.load_balancer.engines.values())
            avg_swap_time = total_swap_time / (total_swaps + 1)
            swaps_saved = sum(e.stats["swap_saved"] for e in self.load_balancer.engines.values())
            
            # 完成/未完成统计
            completed_count = len([p for p in self.completed_programs if p.state == ProgramState.COMPLETED])
            starved_count = len(self.completed_programs) - completed_count
            
            # Trace类型分布统计（新增）
            trace_distribution = {}
            for p in self.completed_programs:
                trace_type = p.trace_type
                trace_distribution[trace_type] = trace_distribution.get(trace_type, 0) + 1
            
            return {
                # 核心配置与指标
                "system_name": self.name,
                "config": self.config.__dict__,  # 记录配置参数
                "program_level_token_latency": avg_latency,
                "makespan": makespan,
                "throughput": throughput,
                # 新增TTFT/TPOT指标
                "avg_ttft": np.mean(avg_ttft_all) if avg_ttft_all else 0,
                "avg_tpot": np.mean(avg_tpot_all) if avg_tpot_all else 0,
                "p95_ttft": np.percentile(avg_ttft_all, 95) if avg_ttft_all else 0,
                "p95_tpot": np.percentile(avg_tpot_all, 95) if avg_tpot_all else 0,
                # 原有指标
                "p95_latency": p95_latency,
                "p99_latency": p99_latency,
                "cache_hit_rate": cache_hit_rate,
                "avg_wait_exec_ratio": avg_wait_exec_ratio,
                "total_swaps": total_swaps,
                "avg_swap_time": avg_swap_time,
                "swaps_saved": swaps_saved,
                "total_programs": len(self.programs),
                "completed_programs": completed_count,
                "starved_programs": starved_count,
                "scheduler_overhead": sum(e.stats["scheduler_time"] for e in self.load_balancer.engines.values()),
                "trace_distribution": trace_distribution  # Trace类型分布
            }
        except Exception as e:
            print(f"指标计算错误: {str(e)}")
            return {}
        # 原有引擎初始化...

def plot_metrics(metrics_list: List[Dict[str, Any]], output_dir: str = "./results"):
    """绘制仿真指标图表（含TTFT/TPOT）"""
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. 延迟与吞吐量图
    plt.figure(figsize=(10, 6))
    throughputs = [m["throughput"] for m in metrics_list]
    avg_latencies = [m["program_level_token_latency"] for m in metrics_list]
    labels=[m["system_name"]for m in metrics_list]
    plt.scatter(throughputs, avg_latencies, color='blue', s=100)
    for x,y,label in zip(throughputs,avg_latencies,labels):
        plt.annotate(label,(x,y),textcoords="offset points",xytext=(0,10),ha='center')
    plt.xlabel('throughput (program/s)')
    plt.ylabel('Average Program-Level Token Latency (s/token)')
    plt.title('latency-throughput')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'latency_throughput.png'), dpi=400)
    plt.close()
    
    # 2. TTFT与TPOT对比图（新增）
    plt.figure(figsize=(10, 6))
    systems = [m["system_name"] for m in metrics_list]
    avg_ttft = [m["avg_ttft"] for m in metrics_list]
    avg_tpot = [m["avg_tpot"] for m in metrics_list]
    
    x = np.arange(len(systems))
    width = 0.35
    plt.bar(x - width/2, avg_ttft, width, label=' average TTFT (s)')
    plt.bar(x + width/2, avg_tpot, width, label='average TPOT (s)')
    
    plt.xlabel('Scheduling System')
    plt.ylabel('time (s)')
    plt.title('comparing TTFT with TPOT')
    plt.xticks(x, systems, rotation=45)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7, axis='y')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'ttft_tpot.png'), dpi=400)
    plt.close()
    
    # 3. 缓存与交换指标图
    plt.figure(figsize=(12, 6))
    ax1 = plt.subplot(121)
    systems_str = [str(s) for s in systems]
    ax1.bar(systems_str, [m["cache_hit_rate"] for m in metrics_list], color='green')
    ax1.set_title('Cache Hit Rate')
    ax1.set_ylabel('Hit Rate')
    ax1.set_xticks(range(len(systems)))
    ax1.set_xticklabels(systems, rotation=45)
    
    ax2 = plt.subplot(122)
    ax2.bar(systems_str, [m["total_swaps"] for m in metrics_list], color='orange')
    ax2.set_title('Total KV Cache Swap Count')
    ax2.set_ylabel('exchange times')
    ax2.set_xticks(range(len(systems)))
    ax2.set_xticklabels(systems, rotation=45)
    for m in metrics_list:
        print(m["total_swaps"])
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'cache_swap_metrics.png'), dpi=400)
    plt.close()
    
def main():
    print("?")
    # 1. vLLM配置（FCFS + RoundRobin）
    vllm_config = SimulationConfig(
        SchedulerType.FCFS,
        LoadBalancerType.ROUND_ROBIN,
        False
        # 其他参数...
    )
    
    # 2. vLLM-opt配置（FCFS + 前缀缓存 + 多步调度 + LeastUsed）
    vllm_opt_config = SimulationConfig(
        SchedulerType.FCFS,
        LoadBalancerType.LEAST_USED,
        True
        # 其他参数...
    )
    
    # 3. MLFQ配置（MLFQ调度 + LeastUsed）
    mlfq_config = SimulationConfig(
        SchedulerType.MLFQ,
        LoadBalancerType.LEAST_USED,
        True
        # 其他参数...
    )
    autellix_config=SimulationConfig(
        SchedulerType.AUTELLIX,
        LoadBalancerType.LOCALITY_AWARE,
        True
    )
    
    # 初始化不同基线的仿真系统
    vllm = AutellixSchedulingSystem("vLLM", vllm_config)
    vllm_opt = AutellixSchedulingSystem("vLLM-opt", vllm_opt_config)
    mlfq = AutellixSchedulingSystem("MLFQ", mlfq_config)
    autellix=AutellixSchedulingSystem("autellix",autellix_config)
    # 加载程序并运行（复用原有逻辑）
    vllm_programs = TraceLoader.generate_trace_data(num_programs=5000,
        trace_type=vllm_config.trace_type,
        poisson_lambda=vllm_config.poisson_lambda)
    for p in vllm_programs:
        vllm.add_program(p)
        for call in p.llm_calls:
            vllm.pending_calls.append(call) 
    vllm_opt_programs = TraceLoader.generate_trace_data(num_programs=5000,
        trace_type=vllm_opt_config.trace_type,
        poisson_lambda=vllm_opt_config.poisson_lambda)
    for p in vllm_opt_programs:
        vllm_opt.add_program(p)
        for call in p.llm_calls:
            vllm_opt.pending_calls.append(call)


    mlfq_programs = TraceLoader.generate_trace_data(num_programs=5000,
        trace_type=mlfq_config.trace_type,
        poisson_lambda=mlfq_config.poisson_lambda)
    for p in mlfq_programs:
        mlfq.add_program(p)
        for call in p.llm_calls:
            mlfq.pending_calls.append(call)
    
    autellix_programs=TraceLoader.generate_trace_data(num_programs=5000,
            trace_type=autellix_config.trace_type,
            poisson_lambda=autellix_config.poisson_lambda)                                      
    # 运行仿真并绘图
    for p in autellix_programs:
        autellix.add_program(p)
        for call in p.llm_calls:
            autellix.pending_calls.append(call)
    metrics = [vllm.run_simulation(), vllm_opt.run_simulation(), mlfq.run_simulation(),autellix.run_simulation()]
    plot_metrics(metrics)
    print(f"图表已保存至目录")
if __name__ == "__main__":
    main()