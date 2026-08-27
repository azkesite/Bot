# Python 异步 AI Agent：CLI 与 NapCat QQ 多会话

阶段一提供 Python 3.11+ 的异步单会话 CLI Agent。`Planner` 只做决策，只有
`send_message` 会调用独立的 `Replyer` 产生用户可见文本；所有工具结果都会
回写消息历史，然后 Planner 继续判断，直到 `wait` 或 `stop`。

阶段二新增 NapCat OneBot 11 WebSocket 和 QQ 多会话管理。当前扩展版为每个群聊/私聊创建独立 Runtime，并增加 Turn 管线、SQLite 群文化与用户知识学习。名称与人设均可通过配置修改。

## 快速开始

推荐使用 uv：

```powershell
Copy-Item config.example.toml config.toml
# 编辑 config.toml，填写 API Key、Base URL、三个模型名、Bot 名称和人设
uv sync --extra dev
uv run ai-bot --config config.toml
```

也可以使用 Python 3.11+ 的标准 venv：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\ai-bot.exe --config config.toml
```

无需配置文件时，可以全部使用环境变量：

```powershell
$env:BOT_API_KEY="..."
$env:BOT_BASE_URL="https://api.openai.com/v1"
$env:BOT_PLANNER_MODEL="支持 tool calling 的模型名"
$env:BOT_REPLYER_MODEL="回复模型名"
$env:BOT_PERCEPTION_MODEL="感知/摘要模型名"
$env:BOT_NAME="BOT名称"
$env:BOT_PERSONA="角色设定/主要用途"
uv run ai-bot
```

功能开关也可用 `BOT_FEATURE_EMOTION=false` 这类环境变量覆盖。完整默认配置见
[`config.example.toml`](config.example.toml)。密钥和模型名不在代码中硬编码。

## 终端示例

下面是普通问答的一轮真实交互形态（不同模型的措辞会不同）：

```text
BOT名称 已启动。输入 /exit 或 /quit 退出
你 > 你好，简单介绍一下自己
╭─ 用户 ─────────────────────────────╮
│ 你好，简单介绍一下自己              │
╰─────────────────────────────────────╯
╭─ 临时感知 ─────────────────────────╮
│ 情绪       友好、中性                │
│ 意图       希望了解助手定位          │
│ Timing     会话刚开始，适合直接回应  │
│ 用户特征   未检索到相关稳定特征      │
╰─────────────────────────────────────╯
Planner  计划调用工具：send_message
╭─ BOT名称 ──────────────────────────╮
│ 你好！我是一个可调用工具并持续规划的 │
│ CLI AI 助手。                       │
╰─────────────────────────────────────╯
Planner  计划调用工具：stop
Tool · stop  当前 Agent 推理轮已结束；CLI 程序继续等待下一条用户消息。
你 >
```

Planner 的隐藏文本不会输出；终端只显示上述行动摘要。输入 `/exit` 或 `/quit`
结束整个程序。`stop` 仅结束当前推理轮。

## 设计与目录

```text
.
├── config.example.toml
├── pyproject.toml
├── requirements.txt
├── src/ai_bot/
│   ├── cli.py                    # 组合根与启动入口
│   ├── input_reader.py           # 后台输入线程 + asyncio.Queue
│   ├── runtime.py                # 单会话生命周期
│   ├── session_manager.py        # ChatSession/Runtime 双映射与逐会话锁
│   ├── session_factory.py        # QQ Runtime 装配
│   ├── learning.py               # SQLite 学习库与后台学习服务
│   ├── channels/models.py        # SessionMessage/Turn/GroupInfo 协议
│   ├── reasoning_engine.py       # 有限 Agent 循环
│   ├── llm.py                    # OpenAI-compatible 客户端与错误分类
│   ├── planner.py                # Planner / Replyer
│   ├── perception.py             # 四路并行感知
│   ├── context.py                # 成对裁切、摘要、特征提取
│   ├── knowledge.py              # JSON 用户特征库
│   ├── models.py                 # dataclass 协议模型
│   ├── mcp.py                    # MCP provider 扩展边界
│   ├── tools/                    # 注册、执行、内置工具、路径安全
│   └── prompts/                  # 六类独立 Prompt
└── tests/
    ├── test_agent_loop.py
    ├── test_context.py
    └── test_file_security.py
```

运行时数据默认放在 `.bot_data/`：安全文件工具只可访问
`.bot_data/workspace/`。NapCat 学习数据保存在 `.bot_data/learning.sqlite3`，
会话工作数据按 sessionId 的哈希目录隔离。

## 已实现

- 非阻塞输入线程和共享 `asyncio.Queue`；`wait` 可被用户输入立即唤醒。
- Planner、Replyer 完全分离，Replyer 输出作为 `send_message` Tool Result 回写。
- `send_message`、`wait`、`stop` 和三个受限 UTF-8 文件工具。
- 情绪、意图、Timing、相关用户特征四路 `asyncio.gather` 感知及独立开关。
- 完整工具块裁切、孤立结果清理、旧上下文摘要、稳定特征 JSON 提取。
- 最大 Agent 步数、连续模型失败阈值、HTTP 超时/参数/网络/不可重试分类。
- Rich 分区输出和资源释放。
- MCP 生命周期、工具发现和名称冲突的 provider 接口边界。
- `group_info is None` 群私聊判定，以及 ChatSession/Runtime 双字典原子创建。
- `message_cache → wake_queue → Turn → turn_queue` 会话内串行管线。
- 群级 Expression/Jargon 与按 QQ 全局共享的用户知识 SQLite。
- 20 条消息 + 60 秒双阈值学习调度、失败隔离与延迟唤醒。

## 阶段一暂未实现

- QQ、Discord、Telegram、WebUI、数据库和多会话平台。
- MCP stdio / HTTP(SSE) 的具体 transport provider（接口和故障隔离已预留）。
- 流式模型输出、向量检索、生产级鉴权与持久化任务调度。

## 测试

```powershell
uv run pytest
# 或
.\.venv\Scripts\python.exe -m pytest
```

测试不需要真实 API Key，使用脚本化假模型验证 Agent 循环、Replyer 回写、
wait 唤醒/超时、stop 后续轮次、上下文配对裁切、路径安全和连续失败保护。

## 阶段二：NapCat QQ 多会话

阶段二通过 NapCat 的 OneBot 11 正向 WebSocket 服务接收和发送 QQ 消息。

会话映射规则：

- QQ 群聊：`group:<群号>`，同一群的所有成员共享一个 Agent 会话；
- QQ 私聊：`private:<个人QQ号>`，每个联系人拥有独立 Agent 会话；
- 群号和 QQ 号即使数值相同，也不会发生 sessionId 冲突。

`SessionManager.sessions` 使用 `dict[str, ChatSession]`，并通过同键的
`SessionManager.runtimes: dict[str, SessionRuntime]` 保存执行器。每条消息都会创建一个短生命周期后台分发任务；同一 sessionId 使用独立 `asyncio.Lock` 保护两张表的原子创建。会话建立后，同一 Runtime 串行消费 Turn，不同群/私聊并发运行。

NapCat 事件先被规范化为 `SessionMessage`。后续模块不再依赖 OneBot 的
`message_type`：`group_info` 非空即为群聊，为空即为私聊。Runtime 按
`message_id` 保存原始消息并幂等去重，首次唤醒后聚合 200ms 内消息组成一个
不可变 Turn，再交给 ReasoningEngine。

### NapCat 配置

在 NapCat WebUI 的网络配置中创建并启用“WebSocket 服务端/正向 WS”：

- Host：建议本机部署使用 `127.0.0.1`；
- Port：示例使用 `3001`；
- 消息格式：`array`；
- 上报自身消息：关闭；
- Token：如设置，须与 Bot 配置一致。

然后在本项目 `config.toml` 中加入：

```toml
[napcat]
enabled = true
websocket_url = "ws://127.0.0.1:3001"
access_token = ""
connect_timeout_seconds = 10.0
action_timeout_seconds = 15.0
reconnect_min_seconds = 1.0
reconnect_max_seconds = 30.0
ignore_self_messages = true

[learning]
min_messages = 20
min_interval_seconds = 60.0
turn_batch_window_seconds = 0.2
max_batch_messages = 100
max_buffer_messages = 1000
```

启动 QQ 模式：

```powershell
uv sync --extra dev
uv run ai-bot-napcat --config config.toml
```

或使用 venv：

```powershell
.\.venv\Scripts\ai-bot-napcat.exe --config config.toml
```

NapCat 断线后客户端会按有限上限指数退避重连。群聊回复使用 `send_group_msg`，私聊回复使用 `send_private_msg`，QQ/群号在内部统一转换为字符串。

群聊累计至少 20 条新消息且距离上次学习至少 60 秒时，会并发启动语言学习和用户学习；私聊只学习用户知识。若消息数先达到阈值，Runtime 会在剩余时间结束后自行唤醒，不要求再来一条消息。表达与黑话按群隔离，用户知识按 QQ 全局共享，并在后续 Planner/Replyer 上下文中立即可用。

相关官方资料：

- [NapCat OneBot 网络基础](https://napneko.github.io/onebot/network)
- [NapCat OneBot 事件结构](https://napneko.github.io/onebot/basic_event)
- [NapCat WebUI 网络配置](https://napneko.github.io/config/basic)

阶段二的详细设计和并发保证见 [`docs/stage-two-napcat-sessions.md`](docs/stage-two-napcat-sessions.md)。
