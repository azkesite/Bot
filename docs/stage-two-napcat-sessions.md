# 阶段二：NapCat QQ 多会话设计与实现

## 目标

阶段二在阶段一 Agent Runtime 上增加 NapCat QQ 通道，并把单会话扩展为按群号和个人 QQ 号隔离的多会话系统。

核心消息流：

```text
NapCat OneBot 11 WebSocket
  → 解析群聊/私聊消息事件
  → 为每条消息创建后台 dispatch Task
  → 计算 sessionId
  → SessionManager 按 sessionId 查找或创建会话
  → 消息进入该会话的 asyncio.Queue
  → 会话 Worker 执行阶段一 Agent 循环
  → send_message 经 NapCat Action 回发 QQ
```

## Session ID 规则

| QQ 消息类型 | sessionId | 目标 |
| --- | --- | --- |
| 群聊 | `group:<group_id>` | 一个群对应一个会话 |
| 私聊 | `private:<user_id>` | 一个个人 QQ 对应一个会话 |

类型前缀是必要的：若群号和个人 QQ 号恰好相同，仍然必须创建两个不同会话。

NapCat 新版本推荐 `message_id`、`user_id`、`group_id` 使用字符串，因此适配器在入口处把整数或字符串 ID 统一规范化为字符串。

## SessionManager

管理器的核心数据结构为：

```python
self.sessions: dict[str, MessageSession] = {}
self._session_locks: dict[str, asyncio.Lock] = {}
```

`dispatch` 的处理步骤：

1. 从 `ChannelMessage` 读取 sessionId；
2. 无锁快速查找已有会话；
3. 如果不存在，通过 `setdefault` 获取该 sessionId 的独立锁；
4. 进入锁后再次检查，避免等待锁期间其他任务已经完成创建；
5. 仅第一个任务调用 `SessionFactory.create`；
6. 启动会话 Worker，并将会话写入 `sessions`；
7. 所有任务把消息放入同一个会话队列。

锁的粒度是 sessionId，而不是全局锁。因此同时收到不同群或不同私聊的首条消息时，可以并发创建各自会话；只有同一 sessionId 的并发创建会互相等待。

## MessageSession

每个 `MessageSession` 独立持有：

- `SessionState`；
- `asyncio.Queue[str]`；
- `SessionRuntime`；
- Agent Worker Task；
- 上下文摘要；
- 用户/群特征 JSON；
- 安全文件工作目录。

同一会话只有一个 Worker 消费队列，保证会话内消息按入队顺序进入 Agent。不同会话各自拥有 Worker，因此模型请求和 Agent 循环可并行运行。

群聊消息进入 Agent 前会带上发送人信息：

```text
[群名片，QQ:发送者QQ] 消息文本
```

这样一个群会话虽然由多人共享，Planner 仍能区分具体发言者。

## 每条消息的后台任务

`NapCatGateway.handle_event` 不直接等待完整 Agent 处理，而是为每条有效 QQ 消息执行：

```python
asyncio.create_task(session_manager.dispatch(message))
```

Gateway 保存所有未完成 Task 的强引用，并在 Task 完成时读取异常、记录模块名和错误原因，避免后台任务错误被静默丢失。关闭程序时会取消并回收未完成的分发任务。

后台 Task 只负责查找/创建会话和入队，耗时较长的 Agent 循环由会话 Worker 执行，因此 NapCat WebSocket 接收循环可以持续读取新事件。

## NapCat WebSocket

本阶段采用 NapCat WebSocket 服务端（正向 WS），Python Bot 作为客户端连接。单个连接同时承担：

- 接收 OneBot 事件；
- 发送 OneBot Action；
- 根据 `echo` 关联 Action 响应；
- 群聊调用 `send_group_msg`；
- 私聊调用 `send_private_msg`。

客户端支持：

- Bearer Token；
- 连接和 Action 独立超时；
- 发送锁；
- 待响应 Future 管理；
- 断线时使待处理请求明确失败；
- 指数退避重连，并限制最大重连间隔；
- 关闭时释放 WebSocket 和待处理 Future。

## 与阶段一 Agent 的整合

阶段一的 Planner、Replyer、Perception、ContextManager 和工具注册表继续复用。`AgentSessionFactory` 只为每个 sessionId 组装独立的状态型对象。

`send_message` 工具新增可选外部消息发送器：

1. Replyer 生成真实回复；
2. QQ 模式通过 NapCat 发到对应群或私聊；
3. 成功后回复仍作为 Tool Result 回写历史；
4. 发送失败时，错误和“未发送的实际回复”会写入 Tool Result，Planner 可以决定重试或停止。

CLI 模式未配置外部发送器，行为与阶段一保持兼容。

## 配置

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
```

Token 也可以通过 `BOT_NAPCAT_ACCESS_TOKEN` 环境变量提供；真实 `config.toml` 已被 Git 忽略。

## 测试覆盖

阶段二新增测试覆盖：

- 群消息解析和 `group:<群号>` sessionId；
- 私聊消息解析和 `private:<QQ号>` sessionId；
- 群号与个人 QQ 号相同时仍隔离；
- 同一群不同发送者复用一个会话；
- 50 条消息并发首次到达时只创建一次会话；
- 每个 sessionId 只创建一把锁；
- Gateway 为消息创建后台任务；
- 非消息事件和自身消息过滤；
- 缺失群号等无效事件拒绝；
- 群聊和私聊选择正确的 NapCat 发送 Action；
- 本地真实 WebSocket 往返、事件接收和 `echo` 响应关联；
- QQ 通道投递成功及投递失败时保留 Replyer 实际输出；
- 阶段一全部测试继续通过。

当前完整结果为 `23 passed`：阶段一 10 项回归测试，加上阶段二 13 项会话和 NapCat 测试。

## 当前边界

- 当前处理文本、@、图片占位、QQ 表情占位和回复占位；尚未下载或理解图片、语音、视频及文件内容。
- 当前所有群消息都会进入该群会话，尚未增加“仅 @Bot/关键词触发”策略。
- 会话在进程存活期间保留，尚未实现空闲会话淘汰和完整会话状态重载。
- SessionManager 已支持并发多会话，但没有设置全局模型并发上限；生产部署前应增加限流和背压。

## 官方协议依据

- <https://napneko.github.io/config/basic>
- <https://napneko.github.io/onebot/network>
- <https://napneko.github.io/onebot/basic_event>
- <https://github.com/NapNeko/NapCatQQ>
