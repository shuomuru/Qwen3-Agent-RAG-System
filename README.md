# Qwen3-Agent-RAG-System

基于 Qwen3-8B 的智能 Agent RAG 系统 - 实现动态决策、工具调用与记忆机制

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-0.3%2B-green)](https://langchain.com/)
[![Model](https://img.shields.io/badge/Model-Qwen3--8B-orange)](https://qwenlm.github.io/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 📋 项目简介

本项目是《人工智能应用开发》课程实验三的成果，基于 **Qwen3-8B** 大语言模型构建了一个具备动态决策能力的 **Agent RAG 系统**。系统集成了任务分类、工具选择、动态参数优化、失败重试和记忆机制，实现了比传统 RAG 更智能的问答体验。

### 核心特性

- 🤖 **智能任务分类** - 自动识别用户意图，路由到最优处理路径
- 🛠️ **多工具协同** - 支持天气查询、知识检索、数学计算、网络搜索
- ⚡ **动态RAG优化** - 自适应调整检索参数，平衡准确性与效率
- 🧠 **对话记忆机制** - 维护上下文历史，支持跨会话知识延续
- 🔄 **失败重试策略** - 置信度评估与自动重试，提升系统鲁棒性

---

## 🏗️ 系统架构

```
┌─────────────────────────────────────────────────────────────┐
│                     Agent RAG 系统                          │
├─────────────────────────────────────────────────────────────┤
│  用户输入 → 任务分类器 → 工具选择器 → 动态RAG优化器         │
│                              ↓                              │
│                    ReAct Agent 执行器                       │
│         ┌─────────┬─────────┬─────────┬─────────┐          │
│         │天气查询 │知识检索 │ 计算器  │网络搜索 │          │
│         └─────────┴─────────┴─────────┴─────────┘          │
│                              ↓                              │
│                         记忆机制                            │
└─────────────────────────────────────────────────────────────┘
```

---

## 🚀 快速开始

### 环境要求

- Python 3.10+
- OpenAI API Key (SiliconFlow)

### 安装依赖

```bash
pip install -r requirements.txt
```

### 配置API密钥

在 `agent_rag_system.py` 中配置你的 API 密钥：

```python
@dataclass
class AgentConfig:
    api_key: str = "your-siliconflow-api-key"  # 替换为你的API密钥
    base_url: str = "https://api.siliconflow.cn/v1"
    model_name: str = "Qwen/Qwen3-8B"
```

### 运行测试

```bash
python agent_rag_system.py
```

---

## 📖 使用示例

```python
from agent_rag_system import AgentRAGSystem, AgentConfig

# 初始化系统
config = AgentConfig()
system = AgentRAGSystem(config)

# 初始化知识库
documents = [
    "人工智能是计算机科学的一个分支...",
    "机器学习是AI的子领域...",
]
system.init_knowledge_base(documents)

# 处理查询
result = system.process_query("北京今天天气怎么样？")
print(result['response'])
```

### 支持的查询类型

| 查询类型 | 示例 | 调用工具 |
|---------|------|---------|
| 天气查询 | "北京今天天气怎么样？" | weather_check |
| 知识问答 | "什么是RAG技术？" | knowledge_base |
| 数学计算 | "计算 15 * 23 + 100" | calculator |
| 网络搜索 | "搜索最新AI新闻" | web_search |

---

## 📊 实验结果

### 性能对比

| 指标 | 传统RAG | Agent+RAG | 提升 |
|------|---------|-----------|------|
| 回答准确率 | 72% | 88% | +16% |
| 多跳问题解决率 | 35% | 67% | +32% |
| 跨会话一致性 | 45% | 78% | +33% |

### 工具调用统计

```
weather_check   ████████████████████ 100%
knowledge_base  █████████████████░░░  91%
calculator      ████████████████████ 100%
web_search      ████████████████░░░░  86%
```

---

## 📁 项目结构

```
Qwen3-Agent-RAG-System/
├── agent_rag_system.py    # 主程序代码
├── requirements.txt       # 依赖包列表
├── README.md             # 项目说明文档
└── docs/                 # 文档目录
    └── 实验报告_AgentRAG.md
```

---

## 🔧 核心模块说明

### 1. TaskClassifier（任务分类器）

使用 Qwen3-8B 进行零样本分类，支持6种任务类型：
- `weather` - 天气查询
- `knowledge` - 知识库查询
- `calculation` - 数学计算
- `search` - 网络搜索
- `chat` - 直接对话
- `multi_step` - 多步骤推理

### 2. DynamicRAGOptimizer（动态RAG优化器）

根据任务类型自适应调整参数：

| 任务类型 | top_k | 阈值 | 搜索策略 |
|---------|-------|------|---------|
| knowledge | 5 | 0.6 | similarity |
| multi_step | 4 | 0.5 | mmr |
| chat | 2 | 0.5 | similarity |

### 3. ConversationMemory（对话记忆）

- 维护最近10轮对话历史
- 自动提取会话摘要
- 基于关键词的相关历史检索

---

## 📝 实验报告

详细实验报告见 `docs/实验报告_AgentRAG.md`，包含：
- 实验目的与设计
- 系统架构详解
- 实验结果与分析
- 与实验二的对比



---

## 📄 许可证

本项目采用 [MIT License](LICENSE) 开源许可证。

---

## 🙏 致谢

- [Qwen](https://github.com/QwenLM/Qwen) - 通义千问大语言模型
- [LangChain](https://github.com/langchain-ai/langchain) - LLM应用开发框架
- [SiliconFlow](https://siliconflow.cn/) - 大模型API服务

---

## 📮 联系与反馈

如有问题或建议，欢迎提交 Issue 或联系团队成员。

---

> ⭐ 如果这个项目对你有帮助，欢迎 Star 支持！
