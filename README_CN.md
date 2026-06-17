# EvidenceCriticSurvival

这是一个面向WSI预后的研究工程，核心目标是：

> 使用不读取真实生存结局的LLM Critic监督证据质量，并训练具有ROI成本约束的预后证据选择策略。

它不会让LLM直接猜测精确生存月份。真实预后由可训练的time-to-event模型完成，Critic只评价：

- 当前ROI是否足够；
- 预测是否得到形态证据支持；
- attention与leave-one-out影响是否一致；
- 图像与文本证据是否冲突；
- 是否存在过度自信。

## 精简后的流程

```text
ROI证据表
-> UNI视觉特征
-> Qwen文本特征
-> 多模态生存模型
-> outcome-blind Evidence Packet
-> Prognosis Critic
-> 成本约束ROI Selector
-> 预后结果与证据链
```

公开版不包含患者数据、WSI、模型权重、运行缓存、API密钥和旧项目包装代码。

## 安装

```powershell
cd EvidenceCriticSurvival
python -m pip install -e ".[encoders,dev]"
ecs --help
```

## 无数据烟雾测试

完整流程可以用一条命令验证：

```powershell
.\scripts\run_smoke.ps1
```

Linux/macOS 使用：

```bash
bash scripts/run_smoke.sh
```

对应的分步命令如下：

```powershell
ecs demo
ecs embed --backend hash
ecs train --train-config configs/train_smoke.yaml --allow-smoke-embeddings
ecs packets --train-config configs/train_smoke.yaml --checkpoint outputs/smoke_survival/best.pt --limit 2 --allow-smoke-embeddings
ecs critic --mode mock --overwrite
ecs selector --train-config configs/train_smoke.yaml --survival-checkpoint outputs/smoke_survival/best.pt --prognosis-critic-scores outputs/prognosis_critic/critic_scores.jsonl --epochs 2 --output outputs/smoke_selector --allow-smoke-embeddings
ecs evaluate --train-config configs/train_smoke.yaml --checkpoint outputs/smoke_survival/best.pt --selector outputs/smoke_selector/best.pt --out outputs/smoke_evaluation --allow-smoke-embeddings
ecs report --patient-id demo-001 --train-config configs/train_smoke.yaml --checkpoint outputs/smoke_survival/best.pt --selector outputs/smoke_selector/best.pt --prognosis-critic-scores outputs/prognosis_critic/critic_scores.jsonl --out outputs/smoke_reports --allow-smoke-embeddings
```

烟雾测试的hash特征和mock Critic不能用于科研结论。

## 正式数据

正式训练的稳定入口只有两个表：

```text
data/processed/evidence_nodes.csv
data/processed/patients.csv
```

字段说明见 [docs/INPUT_SCHEMA.md](docs/INPUT_SCHEMA.md)。

真实Critic通过环境变量配置，不需要修改或提交配置文件：

```powershell
$env:PROGNOSIS_CRITIC_BASE_URL = "https://api.example.com/v1"
$env:PROGNOSIS_CRITIC_API_KEY = "..."
$env:PROGNOSIS_CRITIC_MODEL = "..."
```

然后运行：

```powershell
ecs embed
ecs train
ecs packets
ecs critic --mode openai --overwrite
ecs selector --prognosis-critic-scores outputs/prognosis_critic/critic_scores.jsonl
ecs evaluate --selector outputs/selector_grpo/best.pt
ecs report --all-patients --selector outputs/selector_grpo/best.pt
```

本项目仅供研究，不可用于临床诊断、治疗选择或患者预后沟通。
