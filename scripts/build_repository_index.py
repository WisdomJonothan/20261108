"""Generate the topical documentation catalog without moving research records."""

import argparse
from collections import defaultdict
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
SECTIONS = (
    '当前入口、复现与稿件',
    '查询适配、训练覆盖与证据保留',
    '融合、评分与最终排序',
    '时间条件与独立任务',
    '证据判断、候选交换与迁移',
    '历史计划、交接与阶段决策',
)
CURRENT = {
    'REPOSITORY_GUIDE.md', 'FILE_AUDIT_20261201.md', 'RESEARCH_STATUS_20261130.md',
    'PAPER_VERSION_NOTE_20261130.md', 'REPRODUCE.md', 'PAPER_4PAGE.md',
    'RESEARCH_STATUS_20261202_NIGHT.md', 'OFFICIAL_INFERENCE_COST_20261203.md',
    'CURRENT_PROGRESS_20261211.md', 'RESEARCH_PROGRESS_20261203.md', 'PAPER_SYSTEM_REVISION_20261211.md',
}


def category(relative):
    name = relative.name
    if name in CURRENT:
        return SECTIONS[0]
    if 'archive' in relative.parts or name.startswith(('STATUS_', 'DECISIONS_', 'SUBMISSION', 'PAPER_DRAFT',
                                                       'RESEARCH_PLAN', 'RESEARCH_NARRATIVE', 'RESEARCH_LOG',
                                                       'RESEARCH_UPDATE')):
        return SECTIONS[5]
    if any(k in name for k in ('QUERY_ADAPTER', 'QUERY_ADAPTATION', 'QUERY_RELATIVE_STATE',
                               'QUERY_DIRECTION', 'QUERY_STABILITY', 'QUERY_PROTECTION',
                               'QUERY_DATA_COVERAGE', 'QUERY_BUDGET', 'STEP_QUERY',
                               'EVIDENCE_PRESERVING', 'FUSION_QUERY')):
        return SECTIONS[1]
    if any(k in name for k in ('TEMPORAL', 'TIMEQA', 'CHRONOQA', 'LONGMEMEVAL', 'EVENT_', 'DATE_ONLY', 'MINIMAL_TIME', 'NATURAL_INTERVAL')):
        return SECTIONS[3]
    if any(k in name for k in ('FUSION', 'REFERENCE_SCALE', 'CANDIDATE_EVIDENCE_FLOW', 'SCORE_DIAGNOSIS', 'DUAL_CROSS', 'FIFTH_RANKER',
                               'SAME_TEN', 'RERANKING', 'RANK1', 'POSITION_REPAIR')):
        return SECTIONS[2]
    return SECTIONS[4]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--docs', type=Path, default=ROOT/'docs')
    cli.add_argument('--output', type=Path, default=ROOT/'docs/README.md')
    args = cli.parse_args()
    sections = defaultdict(list)
    for path in sorted(args.docs.rglob('*.md')):
        if path == args.output or path.name == 'README.md':
            continue
        relative = path.relative_to(args.docs)
        text = path.read_text(encoding='utf-8', errors='replace')
        title = next((line.lstrip('#').strip() for line in text.splitlines() if line.startswith('# ')), path.stem)
        title = title.replace('|', '\\|').replace('[', '').replace(']', '')
        dates = re.findall(r'(20\d{6})', path.stem)
        date = dates[-1] if dates else '—'
        kind = '协议' if 'PROTOCOL' in path.name else '结果' if 'RESULTS' in path.name else '说明 / 分析'
        sections[category(relative)].append((date, relative.as_posix(), title, kind))
    lines = ['# 研究文档目录', '',
             '由 `python scripts/build_repository_index.py` 生成。原文档路径保持不变；日期是文件名中的阶段标识，当前状态从中文汇报进入。', '',
             '[仓库首页](../README.md) · [当前进度](CURRENT_PROGRESS_20261211.md) · [研究进度详录](RESEARCH_PROGRESS_20261203.md) · [历次实验汇总](RESEARCH_STATUS_20261202_NIGHT.md) · [此前中文研究汇报](RESEARCH_STATUS_20261130.md) · '
             '[仓库导航](REPOSITORY_GUIDE.md) · [文件核查](FILE_AUDIT_20261201.md) · '
             '[完整历史首页](../README_HISTORY.md)', '',
             f"本目录收录 {sum(map(len, sections.values()))} 份文档。另有[历史便签说明](archive/README.md)。", '']
    for section in SECTIONS:
        lines += ['## ' + section, '', '| 日期 | 文档 | 类型 |', '| --- | --- | --- |']
        for date, path, title, kind in sorted(sections[section], key=lambda row: (row[0], row[1]), reverse=True):
            lines.append(f'| {date} | [{title}]({path}) | {kind} |')
        lines.append('')
    args.output.write_text('\n'.join(lines), encoding='utf-8')
    print(f"Indexed {sum(map(len, sections.values()))} documents in {args.output}")


if __name__ == '__main__':
    main()
