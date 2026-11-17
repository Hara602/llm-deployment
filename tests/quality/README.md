# 业务质量测试集

`core.json` 是当前 40 项通用业务门禁，包含 16K、30K 和超过 256K 的上下文边界。`context-256k.json` 单独验证近 262,144 token 的检索和超限拒绝，避免每次短请求回归都执行一次近 256K 预填充。真实业务试用前，应基于脱敏样本新建 `business-pilot.json`，格式与 `core.json` 相同。

每项最小结构：

```json
{
  "id": "business_case_01",
  "category": "business_quality",
  "system": "可选的角色或业务约束",
  "prompt": "脱敏后的真实业务问题",
  "max_tokens": 320,
  "checks": [
    {"type": "contains_all", "values": ["必须出现的事实"]},
    {"type": "contains_none", "values": ["禁止出现的表述"]}
  ]
}
```

建议为每类真实任务准备 30–100 条，覆盖正常输入、边界输入、歧义表达、过期信息、敏感信息和应当拒答的请求。若一个问题只能人工判断，保留 `checks: []`，模型回答仍会写入报告，但需要通过人工评分决定是否通过。

`max_tokens` 应为目标任务保留足够空间。回答即使语义正确，只要因输出预算耗尽而返回 `finish_reason=length`，门禁也会判为失败；调整预算时应在报告中说明口径变化，并重跑完整测试集。

支持的常用检查：

- `not_empty`、`exact`、`max_chars`、`min_chars`。
- `contains_all`、`contains_any`、`contains_none`。
- `regex_all`、`regex_count`。
- `json_valid`、`json_path_equals`、`json_path_in`、`json_path_contains_all`、`json_list_len`。
- `tool_call_name`、`tool_argument_equals`、`no_tool_call`。
- `reasoning_min_chars`。

运行：

```bash
cd /home/chr/llm-deployment
sg docker -c 'bash scripts/quality-test.sh business-pilot tests/quality/business-pilot.json'
```

256K 边界复测：

```bash
sg docker -c 'bash scripts/quality-test.sh context-256k tests/quality/context-256k.json'
```

当前服务使用 `temperature=0`、固定 seed，并对所有普通案例关闭思考。需要验证思考模式时，在案例中加入：

```json
{
  "enable_thinking": true,
  "max_tokens": 1024,
  "checks": [{"type": "reasoning_min_chars", "value": 1}]
}
```

业务金额、税额、折扣、库存和审批结果应由确定性程序复算，不能只依赖模型输出。JSON 字段和精确枚举同样应由 Schema 或服务端校验。
