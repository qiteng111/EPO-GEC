# 在 BLCU 集群提交 CGEC 任务

项目路径默认 `/home/s202507015/workspace/EPO-GEC`，模型路径默认
`/home/s202507015/workspace/models/modelscope/models/qwen/Qwen2___5-7B-Instruct`。
配置位于 `bash/cluster_config.sh`。修改本地后通过 GitHub 同步到集群。

## 首次提交

在集群登录节点 `admin` 操作。训练环境已配置为
`/home/s202507015/.conda/envs/epo`，需预先激活。提交脚本检查环境路径，
防止误用 base 或其他 Python。该环境需要在计算节点可访问并已安装项目依赖。

```bash
cd /home/s202507015/workspace/EPO-GEC
conda activate /home/s202507015/.conda/envs/epo

# 先提交一个短的 GPU / PyTorch 环境检查任务
bash bash/submit_slurm.sh check --time=00:05:00
```

`Submitted batch job 12345` 表示提交成功。任务可能先处于 PD 状态，等待调度；
不需要反复提交，也不需要保持 SSH 连接。检查日志中的 GPU 型号、显存、CUDA 和 BF16。
check 只验证 PyTorch/GPU；不代表训练依赖、模型、数据和显存峰值均已验证。

## 配置数据并训练

原始数据为 `data/train_1.json`、`valid_1.json`、`test_1.json`，格式是
`instruction/input/output`。已生成的 `data/prepared/` 可以直接同步到集群：

| 划分 | 原始条数 | 转换后条数 | 用途 |
| --- | ---: | ---: | --- |
| train | 4016 | 4012 | SFT 训练、训练偏好对采样 |
| valid | 502 | 502 | SFT 验证、验证偏好对采样 |
| test | 503 | 503 | 保留给最终纠错评测 |

转换仅把 input/output 映射为 source/target；指令由已有 cgec 模板统一提供。
原始标注和原文件保持不变。3 个训练原句与验证/测试集重合，对应 4 条训练记录，
只从转换后的训练集中排除。内部重复保留，详情见 `data/prepared/report.json`。
这不是对答案正确性的人工校对，也不对原有标注做语义修正。

原始数据更新后，在项目根目录重新转换（只需要 Python 标准库，不用 GPU）：

```bash
python utils/prepare_cgec_data.py

# 一次分配内顺序执行 SFT -> 合并与采样 -> EPO
bash bash/submit_slurm.sh full
```

每个作业会在 `logs/slurm/<作业号>-data/dataset_info.json` 创建自己的数据注册表，
SFT 和采样使用相同的 `CGEC_TRAIN_DATA`，无需修改共享的 `data/dataset_info.json`。
SFT 使用 my_cgec_valid；EPO/DPO 使用 my_cgec_epo_valid，不再随机抽取训练集的 10%。
sample 会分别生成训练和验证偏好文件。测试集不进入训练或偏好采样；原来的
`cgec_eval.sh` 是 FCGEC/NaCGEC 专用模板，尚不能直接用来评测本次自定义测试集。
现有训练脚本 cutoff_len=200，表示 token 长度限制（不是汉字数）；长样本可能被截断，
正式实验前应结合实际 tokenizer 检查长度，并对 EPO/DPO 保持一致的设置。

也可分阶段提交，确认前一阶段成功后再提交下一阶段：

```bash
bash bash/submit_slurm.sh sft
# SFT 成功后：合并 LoRA 并构造偏好数据
bash bash/submit_slurm.sh sample
# 采样成功后：用同一份 SFT 模型和偏好数据做对照
bash bash/submit_slurm.sh epo
bash bash/submit_slurm.sh dpo
```

不要同时提交 full 和上述分阶段任务，它们会写相同的模型和数据目录。
现有训练脚本会复用固定输出目录；full 不是断点续训命令。
重新跑 SFT 后，采样脚本若发现完整模型的 config.json 已存在，会跳过合并。
此时请将 CGEC_SFT_MODEL 改成新的完整模型目录，再提交 sample/epo/dpo。
运行日志和阶段输出都保留在项目的 logs、saves、data 目录。

## 资源与排队

默认申请：global 分区、1 节点、1 任务、1 GPU、8 CPU、64G **主机内存**、24 小时。
64G 不是 GPU 显存；GPU 型号和显存需要 check 任务确认。7B 模型是否能训练还取决于
实际显存和批大小，排到 GPU 不代表一定不会 OOM。未绑定具体节点，允许调度器选择。
默认参数在 `bash/cgec.slurm`，命令行可覆盖内存、CPU、时间等：

```bash
bash bash/submit_slurm.sh full --time=2-00:00:00 --mem=96G
```

时间、内存和账号配额仍受学校策略限制。若学校要求 account/QOS，可按管理员给出的值
在提交命令后追加 `--account=...` / `--qos=...`，不要凭空填写。
当前训练器入口是单 GPU / 单进程；仅将申请 GPU 数量改成 2 不会自动实现多卡训练。
不要手工设置 CUDA_VISIBLE_DEVICES；它由 Slurm 分配，训练脚本会保留该设置。
采样进程数限制在 Slurm 分配的 CPU 数内，避免使用整台节点的所有 CPU。

## 查看和取消任务

```bash
squeue -u "$USER" -o '%.18i %.16j %.2t %.10M %.6D %R'
# 以下示例的 12345 需要替换成提交返回的作业号
scontrol show job 12345
sacct -j 12345 --format=JobID,JobName,State,Elapsed,ExitCode
tail -f logs/slurm/cgec-full-12345.out
tail -f logs/slurm/cgec-full-12345.err
scancel 12345
```

PD = 等待，R = 运行，CG = 收尾。Resources 表示等待资源，Priority 表示优先级等待。
任务开始前日志可能尚未创建。OOM、TIMEOUT、FAILED 需要处理原因后再提交；自动排队
不等于失败后自动重试或自动断点续训。`salloc: Job aborted due to signal` 表示交互申请
被信号中断，仅凭这行不能判断是 Ctrl+C、连接断开还是其他原因。

## 同步与换行

新增 `.gitattributes` 固定 `.sh` / `.slurm` 使用 LF。将本次修改提交并推送 GitHub，
然后在集群项目目录 `git pull`。如果同步工具保留了旧的 CRLF，可在集群转换本次入口文件：

```bash
sed -i 's/\r$//' bash/cluster_config.sh bash/submit_slurm.sh bash/cgec.slurm \
  bash/train_cgec_sft_stage1.sh bash/train_cgec_epo.sh bash/train_cgec_dpo.sh \
  bash/cgec_pairwise_sampling.sh bash/run_my_cgec_stage1_epo_stage2.sh
```

参考：[学校手册](https://blcuicall.org/hpc/)、
[Slurm sbatch](https://slurm.schedmd.com/sbatch.html)、
[Slurm GPU 分配](https://slurm.schedmd.com/gres.html)。
