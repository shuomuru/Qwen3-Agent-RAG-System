"""
实验三：使用Qwen3系列模型构建Agent RAG应用
基于Qwen3-8B的智能Agent系统，具备动态决策、工具调用和记忆机制
"""

import os
import json
import time
import re
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime
import numpy as np

import requests
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain.agents import Tool, create_react_agent, AgentExecutor
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.output_parsers import JsonOutputParser
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document


# =====================================
# 配置类
# =====================================
@dataclass
class AgentConfig:
    """Agent配置类"""
    api_key: str = "sk-osbmuyixnloijyqmzpjkohvcggqobzrpgrjxeyuoqkkuovga"
    base_url: str = "https://api.siliconflow.cn/v1"
    model_name: str = "Qwen/Qwen3-8B"
    embedding_model: str = "BAAI/bge-large-zh-v1.5"
    temperature: float = 0.7
    max_iterations: int = 5
    confidence_threshold: float = 0.7
    enable_memory: bool = True
    max_history: int = 10


# =====================================
# 记忆机制
# =====================================
class ConversationMemory:
    """对话记忆管理器"""
    
    def __init__(self, max_history: int = 10):
        self.max_history = max_history
        self.history: List[Dict[str, Any]] = []
        self.session_summary: str = ""
        
    def add_interaction(self, query: str, response: str, tools_used: List[str] = None, confidence: float = 0.0):
        """添加交互记录"""
        interaction = {
            "timestamp": datetime.now().isoformat(),
            "query": query,
            "response": response,
            "tools_used": tools_used or [],
            "confidence": confidence
        }
        self.history.append(interaction)
        
        # 保持历史记录在限制范围内
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history:]
            self._update_summary()
    
    def _update_summary(self):
        """更新会话摘要"""
        # 简单的摘要生成逻辑
        topics = set()
        for h in self.history:
            # 提取关键词（简化版）
            words = re.findall(r'\w+', h["query"])
            topics.update(words[:3])
        self.session_summary = f"会话主题: {', '.join(list(topics)[:5])}"
    
    def get_context(self, current_query: str = "") -> str:
        """获取记忆上下文"""
        if not self.history:
            return ""
        
        context_parts = []
        if self.session_summary:
            context_parts.append(self.session_summary)
        
        # 添加最近的对话历史
        recent = self.history[-3:]
        for i, h in enumerate(recent, 1):
            context_parts.append(f"{i}. 用户: {h['query'][:50]}... -> 助手: {h['response'][:50]}...")
        
        return "\n".join(context_parts)
    
    def get_relevant_history(self, query: str, top_k: int = 2) -> List[Dict]:
        """获取与当前查询相关的历史记录"""
        # 简单的关键词匹配
        query_words = set(re.findall(r'\w+', query.lower()))
        scored_history = []
        
        for h in self.history:
            hist_words = set(re.findall(r'\w+', (h["query"] + " " + h["response"]).lower()))
            score = len(query_words & hist_words)
            scored_history.append((score, h))
        
        scored_history.sort(reverse=True)
        return [h for _, h in scored_history[:top_k]]


# =====================================
# 工具类定义
# =====================================
class WeatherTool:
    """天气查询工具"""
    
    def __init__(self, api_key: str = "SCO9pdAhzyXgozqtu"):
        self.api_key = api_key
        self.name = "weather_check"
        self.description = "查询指定城市的实时天气情况，包括温度、天气状况等"
    
    def run(self, city: str) -> str:
        city = city.strip().split("\n")[0]
        url = (
            f"https://api.seniverse.com/v3/weather/now.json"
            f"?key={self.api_key}"
            f"&location={city}"
            f"&language=zh-Hans"
            f"&unit=c"
        )
        
        try:
            response = requests.get(url, timeout=10)
            if response.status_code == 200:
                data = response.json()
                weather = data["results"][0]["now"]["text"]
                temperature = data["results"][0]["now"]["temperature"]
                return f"{city}当前天气：{weather}，温度{temperature}°C"
            return f"无法获取{city}的天气信息，状态码：{response.status_code}"
        except Exception as e:
            return f"天气查询失败：{str(e)}"


class KnowledgeBaseTool:
    """知识库检索工具"""
    
    def __init__(self, vectorstore=None):
        self.name = "knowledge_base"
        self.description = "从知识库中检索相关信息，用于回答专业领域问题"
        self.vectorstore = vectorstore
        self.retrieval_count = 0
        self.success_count = 0
    
    def run(self, query: str, top_k: int = 3) -> str:
        self.retrieval_count += 1
        
        if self.vectorstore is None:
            return "知识库未初始化"
        
        try:
            docs = self.vectorstore.similarity_search(query, k=top_k)
            if docs:
                self.success_count += 1
                results = []
                for i, doc in enumerate(docs, 1):
                    results.append(f"[文档{i}] {doc.page_content[:200]}...")
                return "\n\n".join(results)
            return "未找到相关知识"
        except Exception as e:
            return f"知识库检索失败：{str(e)}"
    
    def get_stats(self) -> Dict:
        """获取检索统计"""
        success_rate = self.success_count / max(self.retrieval_count, 1)
        return {
            "total_queries": self.retrieval_count,
            "successful_queries": self.success_count,
            "success_rate": success_rate
        }


class CalculatorTool:
    """计算器工具"""
    
    def __init__(self):
        self.name = "calculator"
        self.description = "执行数学计算，支持基本运算如加减乘除、平方、开方等"
    
    def run(self, expression: str) -> str:
        try:
            # 安全评估数学表达式
            allowed_chars = set('0123456789+-*/.()^ sqrt')
            if not all(c in allowed_chars for c in expression.replace(' ', '')):
                return "表达式包含非法字符"
            
            # 替换数学函数
            expr = expression.replace('^', '**').replace('sqrt', 'np.sqrt')
            result = eval(expr, {"np": np, "__builtins__": {}})
            return f"计算结果：{result}"
        except Exception as e:
            return f"计算错误：{str(e)}"


class WebSearchTool:
    """网络搜索工具（模拟）"""
    
    def __init__(self):
        self.name = "web_search"
        self.description = "搜索互联网获取最新信息，适用于实时性要求高的查询"
    
    def run(self, query: str) -> str:
        # 这里可以实现真实的搜索API调用
        # 目前返回模拟结果
        return f"[网络搜索] 关于'{query}'的搜索结果：\n1. 相关新闻标题\n2. 百科词条摘要\n3. 相关讨论"


# =====================================
# 任务分类器
# =====================================
class TaskClassifier:
    """任务分类器 - 决定如何处理用户查询"""
    
    TASK_TYPES = {
        "weather": "天气查询",
        "knowledge": "知识库查询", 
        "calculation": "数学计算",
        "search": "网络搜索",
        "chat": "直接对话",
        "multi_step": "多步骤推理"
    }
    
    def __init__(self, llm: ChatOpenAI):
        self.llm = llm
        self.classification_prompt = """你是一个任务分类专家。请分析用户查询，判断其任务类型。

可选任务类型：
- weather: 询问天气、温度、气候等
- knowledge: 询问专业知识、文档内容、特定领域信息
- calculation: 数学计算、数值运算
- search: 需要最新信息、实时新闻、当前事件
- chat: 闲聊、问候、简单问答
- multi_step: 复杂问题需要多步骤推理

用户查询：{query}

请输出JSON格式：
{{
    "task_type": "任务类型",
    "confidence": 0.95,
    "reasoning": "分类理由",
    "required_tools": ["可能需要的工具列表"]
}}
"""
    
    def classify(self, query: str) -> Dict[str, Any]:
        """分类任务"""
        try:
            prompt = self.classification_prompt.format(query=query)
            response = self.llm.invoke(prompt)
            
            # 解析JSON响应
            content = response.content
            # 提取JSON部分
            json_match = re.search(r'\{.*\}', content, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
                return result
            else:
                return self._default_classification(query)
        except Exception as e:
            return self._default_classification(query)
    
    def _default_classification(self, query: str) -> Dict[str, Any]:
        """默认分类 - 基于关键词"""
        query_lower = query.lower()
        
        if any(word in query_lower for word in ['天气', '温度', '下雨', '晴']):
            return {"task_type": "weather", "confidence": 0.9, "required_tools": ["weather_check"]}
        elif any(word in query_lower for word in ['计算', '等于', '+', '-', '*', '/']):
            return {"task_type": "calculation", "confidence": 0.9, "required_tools": ["calculator"]}
        elif any(word in query_lower for word in ['搜索', '最新', '新闻', '现在']):
            return {"task_type": "search", "confidence": 0.8, "required_tools": ["web_search"]}
        else:
            return {"task_type": "knowledge", "confidence": 0.7, "required_tools": ["knowledge_base"]}


# =====================================
# 动态RAG优化器
# =====================================
class DynamicRAGOptimizer:
    """动态RAG参数优化器"""
    
    def __init__(self):
        self.default_top_k = 3
        self.default_score_threshold = 0.5
        self.retrieval_history: List[Dict] = []
    
    def optimize_parameters(self, query: str, task_type: str, history: List[Dict]) -> Dict[str, Any]:
        """根据查询特征优化检索参数"""
        
        params = {
            "top_k": self.default_top_k,
            "score_threshold": self.default_score_threshold,
            "search_type": "similarity"
        }
        
        # 根据任务类型调整
        if task_type == "knowledge":
            params["top_k"] = 5  # 知识查询需要更多上下文
            params["score_threshold"] = 0.6
        elif task_type == "multi_step":
            params["top_k"] = 4
            params["search_type"] = "mmr"  # 使用MMR增加多样性
        elif task_type == "chat":
            params["top_k"] = 2  # 闲聊需要较少上下文
        
        # 根据查询复杂度调整
        query_length = len(query)
        if query_length > 100:
            params["top_k"] = min(params["top_k"] + 2, 8)
        
        # 检查历史失败记录
        failed_queries = [h for h in history if h.get("success") == False]
        if len(failed_queries) >= 2:
            # 如果最近有失败，降低阈值以获取更多结果
            params["score_threshold"] = max(params["score_threshold"] - 0.1, 0.3)
            params["top_k"] = min(params["top_k"] + 1, 8)
        
        return params
    
    def evaluate_result(self, query: str, result: str, confidence: float) -> Dict:
        """评估检索结果质量"""
        evaluation = {
            "query": query,
            "result_length": len(result),
            "confidence": confidence,
            "needs_retry": confidence < 0.7,
            "timestamp": datetime.now().isoformat()
        }
        self.retrieval_history.append(evaluation)
        return evaluation


# =====================================
# Agent RAG系统主类
# =====================================
class AgentRAGSystem:
    """Agent RAG系统 - 集成动态决策、工具调用和记忆机制"""
    
    def __init__(self, config: AgentConfig = None):
        self.config = config or AgentConfig()
        self.memory = ConversationMemory(max_history=self.config.max_history)
        self.optimizer = DynamicRAGOptimizer()
        
        # 初始化LLM
        self.llm = ChatOpenAI(
            openai_api_key=self.config.api_key,
            base_url=self.config.base_url,
            model=self.config.model_name,
            temperature=self.config.temperature
        )
        
        # 初始化嵌入模型
        self.embeddings = OpenAIEmbeddings(
            openai_api_key=self.config.api_key,
            base_url=self.config.base_url,
            model=self.config.embedding_model
        )
        
        # 初始化知识库
        self.vectorstore = None
        self.kb_tool = KnowledgeBaseTool()
        
        # 初始化其他工具
        self.weather_tool = WeatherTool()
        self.calculator_tool = CalculatorTool()
        self.web_search_tool = WebSearchTool()
        
        # 初始化任务分类器
        self.classifier = TaskClassifier(self.llm)
        
        # 创建Agent
        self.agent_executor = self._create_agent()
        
        # 统计信息
        self.stats = {
            "total_queries": 0,
            "successful_queries": 0,
            "tool_calls": {},
            "avg_response_time": 0
        }
    
    def _create_agent(self) -> AgentExecutor:
        """创建ReAct Agent"""
        
        # 定义工具
        tools = [
            Tool(
                name="weather_check",
                func=self.weather_tool.run,
                description="查询指定城市的实时天气情况。输入：城市名称（如：北京、上海）"
            ),
            Tool(
                name="knowledge_base",
                func=self.kb_tool.run,
                description="从知识库检索信息。输入：查询问题"
            ),
            Tool(
                name="calculator",
                func=self.calculator_tool.run,
                description="执行数学计算。输入：数学表达式（如：2+2, sqrt(16)）"
            ),
            Tool(
                name="web_search",
                func=self.web_search_tool.run,
                description="搜索网络获取最新信息。输入：搜索关键词"
            )
        ]
        
        # Agent提示模板
        template = """你是一个智能助手，可以调用工具帮助用户解决问题。

可用工具：
{tools}

工具名称：{tool_names}

请严格按照以下格式：

Question: 用户问题
Thought: 思考应该调用哪个工具
Action: 工具名称（必须从{tool_names}中选择）
Action Input: 输入内容
Observation: 工具返回结果
...（可以重复多次）
Thought: 我已经知道最终答案
Final Answer: 最终回答

当前会话上下文：
{memory_context}

开始！

Question: {input}
Thought: {agent_scratchpad}
"""
        
        prompt = PromptTemplate.from_template(template)
        
        # 创建Agent
        agent = create_react_agent(
            llm=self.llm,
            tools=tools,
            prompt=prompt
        )
        
        return AgentExecutor(
            agent=agent,
            tools=tools,
            verbose=True,
            handle_parsing_errors=True,
            max_iterations=self.config.max_iterations
        )
    
    def init_knowledge_base(self, documents: List[str]):
        """初始化知识库"""
        # 文本分割
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50
        )
        
        docs = [Document(page_content=doc) for doc in documents]
        splits = text_splitter.split_documents(docs)
        
        # 创建向量存储
        self.vectorstore = FAISS.from_documents(splits, self.embeddings)
        self.kb_tool.vectorstore = self.vectorstore
        
        return len(splits)
    
    def process_query(self, query: str, retry_count: int = 0) -> Dict[str, Any]:
        """处理用户查询 - 核心方法"""
        start_time = time.time()
        self.stats["total_queries"] += 1
        
        try:
            # 步骤1: 任务分类
            classification = self.classifier.classify(query)
            task_type = classification.get("task_type", "chat")
            
            # 步骤2: 获取记忆上下文
            memory_context = ""
            if self.config.enable_memory:
                memory_context = self.memory.get_context(query)
            
            # 步骤3: 动态优化RAG参数
            rag_params = self.optimizer.optimize_parameters(
                query, task_type, self.optimizer.retrieval_history[-5:]
            )
            
            # 步骤4: 执行Agent
            response = self.agent_executor.invoke({
                "input": query,
                "memory_context": memory_context
            })
            
            output = response["output"]
            
            # 步骤5: 评估置信度
            confidence = self._evaluate_confidence(output, task_type)
            
            # 步骤6: 失败重试机制
            if confidence < self.config.confidence_threshold and retry_count < 2:
                # 调整参数后重试
                retry_query = f"请更详细地回答：{query}"
                return self.process_query(retry_query, retry_count + 1)
            
            # 步骤7: 更新记忆
            tools_used = self._extract_tools_used(output)
            self.memory.add_interaction(query, output, tools_used, confidence)
            
            # 更新统计
            response_time = time.time() - start_time
            self._update_stats(tools_used, response_time, confidence >= self.config.confidence_threshold)
            
            return {
                "query": query,
                "response": output,
                "task_type": task_type,
                "confidence": confidence,
                "tools_used": tools_used,
                "response_time": response_time,
                "retry_count": retry_count,
                "success": True
            }
            
        except Exception as e:
            response_time = time.time() - start_time
            return {
                "query": query,
                "response": f"处理出错：{str(e)}",
                "task_type": "error",
                "confidence": 0.0,
                "tools_used": [],
                "response_time": response_time,
                "retry_count": retry_count,
                "success": False
            }
    
    def _evaluate_confidence(self, output: str, task_type: str) -> float:
        """评估回答置信度"""
        confidence = 0.5
        
        # 基于输出长度
        if len(output) > 50:
            confidence += 0.1
        if len(output) > 100:
            confidence += 0.1
        
        # 基于内容质量指标
        if "不知道" in output or "无法" in output:
            confidence -= 0.2
        if "根据" in output or "信息" in output:
            confidence += 0.1
        
        # 基于任务类型
        if task_type == "chat":
            confidence += 0.1  # 闲聊通常更可靠
        
        return min(max(confidence, 0.0), 1.0)
    
    def _extract_tools_used(self, output: str) -> List[str]:
        """从输出中提取使用的工具"""
        tools = []
        tool_patterns = {
            "weather_check": ["天气", "温度", "°C"],
            "knowledge_base": ["根据文档", "知识库", "资料显示"],
            "calculator": ["计算结果", "等于"],
            "web_search": ["搜索", "网络"]
        }
        
        for tool_name, indicators in tool_patterns.items():
            if any(ind in output for ind in indicators):
                tools.append(tool_name)
        
        return tools
    
    def _update_stats(self, tools_used: List[str], response_time: float, success: bool):
        """更新统计信息"""
        if success:
            self.stats["successful_queries"] += 1
        
        for tool in tools_used:
            self.stats["tool_calls"][tool] = self.stats["tool_calls"].get(tool, 0) + 1
        
        # 更新平均响应时间
        n = self.stats["total_queries"]
        old_avg = self.stats["avg_response_time"]
        self.stats["avg_response_time"] = (old_avg * (n - 1) + response_time) / n
    
    def get_stats(self) -> Dict[str, Any]:
        """获取系统统计信息"""
        accuracy = self.stats["successful_queries"] / max(self.stats["total_queries"], 1)
        return {
            **self.stats,
            "accuracy": accuracy,
            "memory_size": len(self.memory.history),
            "kb_stats": self.kb_tool.get_stats()
        }


# =====================================
# 测试与演示
# =====================================
def run_tests():
    """运行测试用例"""
    
    print("=" * 60)
    print("Agent RAG系统测试")
    print("=" * 60)
    
    # 初始化系统
    config = AgentConfig()
    system = AgentRAGSystem(config)
    
    # 初始化知识库
    sample_docs = [
        "人工智能（AI）是计算机科学的一个分支，致力于创造能够模拟人类智能的系统。",
        "机器学习是AI的一个子领域，通过数据训练模型来进行预测和决策。",
        "深度学习使用神经网络模型，在图像识别、自然语言处理等领域取得了突破性进展。",
        "大语言模型（LLM）如GPT、Qwen等，能够理解和生成人类语言。",
        "RAG（检索增强生成）结合检索系统和生成模型，提高回答的准确性和时效性。",
        "Agent是能够自主决策和执行任务的智能系统，可以调用工具完成复杂任务。"
    ]
    
    doc_count = system.init_knowledge_base(sample_docs)
    print(f"\n知识库初始化完成，共{doc_count}个文档片段")
    
    # 测试用例
    test_queries = [
        "北京今天天气怎么样？",
        "什么是RAG技术？",
        "计算 15 * 23 + 100",
        "深度学习和机器学习有什么区别？",
        "帮我搜索一下最新的人工智能新闻"
    ]
    
    results = []
    print("\n" + "=" * 60)
    print("开始测试")
    print("=" * 60)
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n测试 {i}/{len(test_queries)}: {query}")
        print("-" * 40)
        
        result = system.process_query(query)
        results.append(result)
        
        print(f"任务类型: {result['task_type']}")
        print(f"置信度: {result['confidence']:.2f}")
        print(f"响应时间: {result['response_time']:.2f}s")
        print(f"重试次数: {result['retry_count']}")
        print(f"工具使用: {result['tools_used']}")
        print(f"回答: {result['response'][:200]}...")
    
    # 打印统计
    print("\n" + "=" * 60)
    print("测试统计")
    print("=" * 60)
    stats = system.get_stats()
    print(f"总查询数: {stats['total_queries']}")
    print(f"成功查询: {stats['successful_queries']}")
    print(f"准确率: {stats['accuracy']:.2%}")
    print(f"平均响应时间: {stats['avg_response_time']:.2f}s")
    print(f"工具调用统计: {stats['tool_calls']}")
    print(f"记忆条目数: {stats['memory_size']}")
    
    return results, stats


if __name__ == "__main__":
    results, stats = run_tests()
