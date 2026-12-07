# 论文短补充实验与配图

原论文 PDF 保持不变。480 段扩展生成已按要求暂停；仅完成两条环境试跑，不计入实验样本。

- [下载全部图表、英文补充段落、原始数据与复现脚本（4.3 MB）](https://raw.githubusercontent.com/ACEUwwww/VideoGenerationAgent/main/downloads/dissertation_supplement_20261207/paper_figures_and_findings.zip)
- [下载 4 分／2 分对比图的无损 PNG](https://raw.githubusercontent.com/ACEUwwww/VideoGenerationAgent/main/docs/dissertation_supplement_20261207/fig01_score2_vs_score4.png)
- [完整发现与证据边界](findings_en.txt)
- [可整合到论文中的英文段落](paper_insertion_en.txt)
- [六张图的英文图注](figure_captions_en.txt)

照片型拼图在资料包中使用同尺寸高质量 JPEG；统计图保留 PNG/SVG。无损 PNG 全套也保留在实验工作目录。图中的 2/4 是历史协议下的评分，并非新的人评结论。

![历史 2 分与 4 分示例](fig01_score2_vs_score4.png)

## 本次完成

- 核验 720 段历史视频，记录文件哈希、完整解码及三个时刻的截图。
- 补充成功示例、多时刻对照、最低增益反例、完整配对结果与 token 长度图。
- CogVideoX 的 15/45 组完整／加长提示词在截断后完全相同；对应 15 对视频也逐字节相同。因此这部分样本没有实际接受长度干预。
- 用本地 Qwen2.5-VL 7B 复评 12 集，32B 复评展示用的两集；另做相同人物图／无人可辨图控制。新身份评分仍为未验证的试验，保留模板回答、格式失败和解释矛盾，未当作人评或独立身份验证。

## 人工盲评材料

四份是独立的评分分包，各含 3 集，覆盖同一批 12 集。分别解压到不同目录，不要互相覆盖 index.html 与评分表。图片没有重新压缩；评分表为空。请勿向评审提供资料包内的答案映射文件。

- [第 1 份：E01–E03](https://raw.githubusercontent.com/ACEUwwww/VideoGenerationAgent/main/downloads/dissertation_supplement_20261207/human_review_part_1.zip)
- [第 2 份：E04–E06](https://raw.githubusercontent.com/ACEUwwww/VideoGenerationAgent/main/downloads/dissertation_supplement_20261207/human_review_part_2.zip)
- [第 3 份：E07–E09](https://raw.githubusercontent.com/ACEUwwww/VideoGenerationAgent/main/downloads/dissertation_supplement_20261207/human_review_part_3.zip)
- [第 4 份：E10–E12](https://raw.githubusercontent.com/ACEUwwww/VideoGenerationAgent/main/downloads/dissertation_supplement_20261207/human_review_part_4.zip)

人评尚未收集。扩展故事、外观因素消融、有效 token 长度干预、参考帧／尾帧接力及匹配的端到端对照仍需后续实验；本批结果不声称已完成这些验证。
