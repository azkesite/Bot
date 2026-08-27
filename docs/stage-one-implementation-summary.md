# 阶段一实施总结：独立 CLI Agent 原型

## 1. 阶段目标

本阶段从空仓库开始，完成了一个可实际运行的 Python 3.11+ 单会话 CLI Agent 原型。重点不是实现一次普通的 LLM 问答，而是验证下面这条完整 Agent 闭环：

```text
用户输入
  → 更新消息历史和时间状态
  → 并行情绪、意图、Timing、用户特征分析
  → Planner 选择下一步行动
  → 执行工具并回写 Tool Result
  → Planner 基于最新历史再次判断
  → 调用 wait 或 stop 后结束当前推理轮
```

本阶段不接入 QQ、Discord、Telegram、WebUI、数据库或多会话平台。

## 2. 完成的主要工作

### 2.1 建立分层工程结构

项目没有把 CLI、模型调用、上下文和工具逻辑集中在单一类中，而是拆分为以下职责：

| 模块 | 职责 |
| --- | --- |
| `CLI / InputReader` | 启动程序，并通过后台输入线程接收终端输入 |
| `SessionRuntime` | 管理单会话生命周期和不同用户轮次 |
| `ReasoningEngine` | 执行有限步数的 Agent 推理循环 |
| `LLMClient` | 调用 OpenAI Chat Completions 兼容接口并分类错误 |
| `Planner` | 分析上下文、选择工具和控制对话节奏 |
| `Replyer` | 根据 Planner 的回复意图生成人设化最终回复 |
| `PerceptionService` | 并行情绪、意图、Timing 和用户特征分析 |
| `ContextManager` | 上下文裁切、摘要以及 Tool Call/Result 配对保护 |
| `ToolRegistry / ToolExecutor` | 工具注册、协议描述、路由、执行和故障隔离 |
| `KnowledgeStore` | 使用 JSON 保存和检索稳定用户特征 |
| `PromptManager` | 从独立文本文件加载和渲染 Prompt |
| `MCPManager` | 为后续 MCP Provider 预留发现和资源释放边界 |

核心业务对象使用 `dataclass` 定义，包括 `Message`、`ToolCall`、`ToolResult`、`SessionState`、`PerceptionSnapshot` 和 `PlannerAction`，避免使用结构松散的任意字典贯穿系统。

### 2.2 实现非阻塞 CLI 输入

终端的阻塞式 `input` 被放入独立守护线程中。输入线程通过线程安全的事件循环回调把文本写入共享 `asyncio.Queue`，异步 Runtime 从队列读取消息。

因此 Bot 等待用户输入时，asyncio 事件循环仍可处理：

- `wait` 工具超时；
- 模型网络请求；
- 感知分析任务；
- 其他异步资源释放。

程序退出时会设置线程停止标记、释放 LLM HTTP 客户端和 MCP Provider。输入线程如果仍阻塞在系统输入中，不会阻止进程退出。

### 2.3 分离 Planner 与 Replyer

Planner 和 Replyer 是两个独立模型角色：

- Planner 只负责分析、规划和选择工具；
- Planner 的普通文本被标记为内部内容，不向终端用户展示；
- 只有调用 `send_message(reason)` 才会触发用户可见回复；
- `send_message` 使用 Replyer 根据 `reason`、历史和角色设定生成最终文本；
- Replyer 的真实输出作为对应 `send_message` 的 Tool Result 写回历史；
- Planner 下一轮能看到 Bot 实际说出的内容，而不是只看到原始回复意图。

终端只显示简短 Planner 行动摘要，例如“计划调用工具：send_message”，不会显示隐藏的推理全文。

### 2.4 实现 Agent 循环和会话节奏控制

`ReasoningEngine` 每次接收用户消息后持续运行 Planner—工具—Planner 循环。每个工具调用及其结果会先完整写入会话历史，然后再进入下一次判断。

已加入以下循环保护：

- 每轮最大 Agent 步数；
- 连续模型失败阈值；
- Planner 不选择工具时允许重新规划，但仍受最大步数限制；
- `stop` 只结束当前推理轮，不关闭 CLI；
- 下一条用户消息仍会开启新一轮 Agent 循环。

### 2.5 实现内置工具

本阶段实现了以下工具：

#### `send_message(reason: str)`

调用 Replyer 产生最终回复，将回复显示给用户，并作为 Tool Result 保存到消息历史。

#### `wait(seconds: int)`

- 参数限制为 5～300 秒；
- 使用 `asyncio.wait_for` 等待共享输入队列，而不是单纯 `sleep`；
- 用户输入会立即唤醒 Agent；
- 超时后返回明确的超时 Tool Result，Planner 可以继续判断；
- 在等待期间收到 `/exit` 或 `/quit` 时，不会吞掉全局退出命令。

#### `stop()`

结束当前 Agent 推理轮，但保留 CLI Runtime，继续等待下一条用户消息。

#### 安全文件工具

实现了 `write_file`、`read_file` 和 `list_files`：

- 所有路径均先 `resolve`；
- 验证解析后的路径仍位于 Bot 专用工作目录；
- 拒绝 `../` 等路径穿越；
- 限制单个文件大小和目录列表条目数；
- 文件内容统一使用 UTF-8。

### 2.6 实现并行感知层

收到用户消息或完成重要工具调用后，感知层使用 `asyncio.gather` 并行刷新：

1. 情绪和语言态度；
2. 用户意图及对话推进建议；
3. 当前时间、会话持续时间、距上次输入和回复时间、平均输入间隔；
4. 与当前话题相关的稳定用户特征。

每次产生新的 `PerceptionSnapshot` 并整体替换旧快照，避免感知结果无限累积。情绪、意图、Timing、用户特征、文件工具、上下文摘要和 MCP 均有独立配置开关。

感知模块失败时会记录模块名和具体原因，并返回明确的失败说明，不使用无日志的静默吞错。

### 2.7 实现上下文管理和用户特征存储

上下文达到消息数或字符数阈值后，会执行以下处理：

- 将 Assistant Tool Call 和全部对应 Tool Result 视为不可拆分的完整消息块；
- 删除孤立 Tool Result；
- 删除缺少结果的不完整 Tool Call 块；
- 优先保留最近消息块和部分重要旧消息；
- 对被移出的旧消息生成摘要；
- 将摘要保存到 `SessionState.summary`，后续注入 Planner 上下文；
- 从旧消息中提取明确、稳定的用户事实；
- 将稳定事实合并保存到 `.bot_data/user_features.json`。

用户特征存储采用临时文件替换方式写入，降低写入中断造成 JSON 半写状态的风险。

### 2.8 配置、Prompt 和模型客户端

项目以 `pyproject.toml` 为主要依赖来源，并同步提供 `requirements.txt`。推荐使用 `uv` 安装和运行，也支持标准 Python venv。

以下敏感或环境相关信息均从 `config.toml` 或环境变量读取，不在源码中硬编码：

- API Key；
- Base URL；
- Planner 模型；
- Replyer 模型；
- 感知/摘要模型；
- Bot 名称和角色设定。

`config.toml` 已加入 `.gitignore`，真实密钥没有上传到 GitHub；`config.example.toml` 只保留占位内容。

Prompt 与业务代码分离，目前提供：

- `planner.txt`；
- `replyer.txt`；
- `emotion.txt`；
- `cognition.txt`；
- `timing.txt`；
- `context_summary.txt`。

LLM 客户端支持 OpenAI Chat Completions 兼容接口，并区分：

- 请求超时；
- 参数错误；
- 网络或服务暂时不可用；
- 鉴权等不可重试错误。

可重试错误采用有限次数重试和退避，不会形成无限请求循环。

### 2.9 Rich 终端输出

终端对不同信息采用独立展示区域：

- 用户消息；
- 临时感知结果；
- Planner 行动摘要；
- 工具结果；
- Bot 最终回复；
- 错误和运行状态。

这样既能观察 Agent 闭环，又不会暴露 Planner 的内部推理全文。

### 2.10 MCP 扩展边界

阶段一没有实现具体 MCP stdio 或 HTTP/SSE Transport，但已经预留：

- `MCPProvider` 协议；
- 工具发现入口；
- 工具名称冲突检查；
- Provider 生命周期和异步资源释放；
- 第三方 Provider 故障隔离，MCP 失败不会直接使整个 Bot 崩溃。

因此 MCP 属于“接口已预留、具体传输尚未实现”，将在后续阶段补充。

## 3. 测试与验收

使用脚本化假模型编写了 10 项自动化测试，不需要真实 API Key。测试覆盖：

1. 普通用户消息通过 `send_message` 获得 Replyer 回复；
2. Replyer 的真实回复正确写回 Tool Result；
3. 工具执行后 Planner 会继续进行下一次判断；
4. `wait` 期间用户输入可以立即唤醒 Agent；
5. `wait` 超时后 Planner 可以继续判断并调用 `stop`；
6. `wait` 不会吞掉 `/exit` 全局退出命令；
7. `stop` 后程序仍可处理下一条用户消息；
8. 上下文裁切不破坏 Tool Call/Result 配对，并能清理孤立结果；
9. 文件工具拒绝访问专用目录之外的路径，同时允许目录内正常读写；
10. 连续 Planner 模型失败达到阈值后会结束当前推理轮。

阶段一完成时的验证结果：

```text
10 passed
No broken requirements found.
```

同时完成了 Python 编译检查、CLI `--help` 启动烟雾测试和 Git diff 格式检查。

## 4. 配置与运行

推荐使用 uv：

```powershell
Copy-Item config.example.toml config.toml
# 编辑 config.toml，填写 Bot 人设及模型服务配置
uv sync --extra dev
uv run ai-bot --config config.toml
```

使用现有 venv：

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\ai-bot.exe --config config.toml
```

运行后在终端输入消息即可。输入 `/exit` 或 `/quit` 关闭程序；Planner 调用的 `stop` 仅结束当前推理轮。

## 5. GitHub 交付记录

项目已发布到：<https://github.com/azkesite/Bot>

阶段一主要提交：

- `ba47a67 feat: build async CLI AI agent prototype`；
- `3c7eac9 chore: protect local bot configuration`。

第二个提交专门确保本地 `config.toml` 不进入版本控制，并保留安全的示例配置。

## 6. 本阶段尚未实现

- QQ、Discord、Telegram 等平台适配；
- WebUI；
- 数据库和生产级多会话管理；
- MCP stdio / HTTP/SSE 的具体 Transport Provider；
- 流式模型输出；
- 向量化用户记忆检索；
- 生产级鉴权、监控、审计和任务调度；
- 面向公网服务的部署方案。

## 7. 阶段结论

阶段一已经验证了独立 CLI Agent 的最小完整闭环：Bot 能持续感知、规划、调用工具、读取工具结果并重新规划，直到等待或停止；输入等待不会阻塞 asyncio；Planner 与用户可见回复严格分离；上下文、路径和失败重试均有明确安全边界。

这个原型可以作为后续平台接入、MCP Transport、多会话持久化和 WebUI 的 Runtime 基础。
