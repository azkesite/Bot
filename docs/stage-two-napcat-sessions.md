# 阶段二：NapCat 独立 Runtime 与后台学习

## 消息入口与会话判定

NapCat OneBot 11 事件首先转换为类型化 `SessionMessage`，其中包含：

- 原始 `message_id`；
- `SenderInfo`；
- `GroupInfo | None`；
- 消息文本、接收时间和只读原始事件。

从入口标准化以后，所有业务模块只通过 `group_info` 判断会话类型：

```text
group_info != None → group:<group_id>
group_info == None → private:<sender.user_id>
```

空 messageId、QQ 号或群号会产生明确参数错误。相同 messageId 在同一 Runtime
中使用 first-write-wins 去重，避免 NapCat 重复上报触发两次推理。

## ChatSession 与 Runtime 双映射

`SessionManager` 管理两张同键字典：

```python
sessions: dict[str, ChatSession]
runtimes: dict[str, SessionRuntime]
```

`ChatSession` 保存会话身份、地址、`SessionState` 和创建时间；Runtime 负责消息、
任务和 Agent 生命周期。首次消息到达时，同一 sessionId 的独立锁内完成：

1. 双重检查现有会话；
2. 创建 ChatSession；
3. 依据 ChatSession 装配 Runtime；
4. 启动 Runtime；
5. 无 `await` 地同时发布到两张字典。

不同 sessionId 可并发创建。同 sessionId 的并发消息只会创建一个 ChatSession
和一个 Runtime。若创建期间管理器被关闭，新 Runtime 会立即释放且不会写入字典。

## Runtime 消息管线

```text
SessionMessage
  → message_cache[message_id]
  → wake_queue(maxsize=1)
  → main_loop
  → 200ms 聚合窗口
  → Turn(messages: tuple[SessionMessage, ...])
  → turn_queue
  → reasoning_loop
  → ReasoningEngine
```

`wake_queue` 只保存是否需要处理，容量为 1；所有原始内容仍在 message_cache，
因此合并唤醒不会丢消息。main_loop 是 cache 的唯一 drain 方，reasoning_loop 是
Turn 的唯一常规消费者。同一会话的状态和历史不会被并发修改，不同 Runtime
可以并发调用模型。

每条写入 Agent 历史的用户消息会保留 `source_message_id`、`sender_id` 和
`session_id`。CLI 输入同样会先转换成带本地 UUID 的 SessionMessage 和 Turn。

`wait` 在 QQ Runtime 中直接等待同一个 turn_queue。ReasoningEngine 执行工具时，
外层 reasoning_loop 正被当前推理调用占用，不会与 wait 竞争；wait 取到的新 Turn
会逐条写入历史并继续本轮 Planner，之后不会重复处理。

## 后台学习调度

Runtime 为语言学习和用户学习分别维护未学习消息窗口。Turn 创建时将不可变消息
快照追加进去，避免 message_cache drain 后计数丢失。

默认必须同时满足：

- 未学习消息至少 20 条；
- 距同类任务上次启动至少 60 秒。

若先达到消息数，Runtime 只创建一个延迟任务，在剩余时间结束后发送
`LEARNING_DUE` 唤醒，无需等待下一条 QQ 消息。每类任务最多一个运行实例，每批
最多 100 条，缓冲最多 1000 条。失败时保留批次并记录模块与原因，至少等待下一
个 60 秒窗口再重试；成功时只移除本次快照包含的 messageId。

群聊会并发启动：

- `LanguageLearningService`：单次模型分析同时提取表达风格和黑话；
- `UserLearningService`：按消息发送者 QQ 提取明确、稳定的特点和偏好。

私聊只运行 UserLearningService。两个服务使用独立 Prompt 和严格 JSON 输出，
模型返回无效结构时不会写库，也不会导致 Runtime 或推理循环崩溃。

## SQLite 数据库

学习数据统一保存在 `.bot_data/learning.sqlite3`，使用 Python 内置 `sqlite3`、
WAL、busy timeout、`asyncio.to_thread` 和异步写锁，不增加第三方依赖。

| 表 | 作用域 | 去重键 |
| --- | --- | --- |
| `expressions` | 群 sessionId | `(session_id, normalized_key)` |
| `jargon` | 群 sessionId | `(session_id, normalized_key)` |
| `user_knowledge` | 全局 QQ | `(user_id, normalized_fact)` |
| `schema_version` | 整个数据库 | 当前版本号 |

记录包含来源 messageId 和更新时间。表达与黑话不会跨群泄漏；同一个 QQ 出现在
不同群或私聊时可以共享稳定用户知识。

每次感知刷新会并行查询当前群的 Expression/Jargon 和当前 Turn 参与者的用户
知识。Planner 使用黑话释义理解消息，Replyer 可适度参考群表达风格，但 Prompt
明确禁止臆造黑话或机械模仿。

## 配置

```toml
[features]
language_learning = true
user_learning = true

[learning]
min_messages = 20
min_interval_seconds = 60.0
turn_batch_window_seconds = 0.2
max_batch_messages = 100
max_buffer_messages = 1000
```

对应环境变量包括 `BOT_LEARNING_MIN_MESSAGES`、
`BOT_LEARNING_MIN_INTERVAL_SECONDS`、`BOT_TURN_BATCH_WINDOW_SECONDS`、
`BOT_LEARNING_MAX_BATCH_MESSAGES` 和 `BOT_LEARNING_MAX_BUFFER_MESSAGES`。

## 关闭顺序

程序退出时先停止 NapCat 入站并回收 Gateway 分发任务，再关闭 SessionManager。
每个 Runtime 收到 CLOSE 后结束 main_loop/reasoning_loop，取消并回收延迟任务和
学习任务，最后释放 SQLite、MCP 和 LLM 资源。所有关闭操作均可重复调用。
