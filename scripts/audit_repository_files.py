"""Inventory a committed snapshot, exact duplicates and current local Markdown links.

This utility writes audit reports only. It never deletes, moves or executes
research artifacts. Git blob IDs identify exact committed duplicates; filenames
and missing literal references are recorded without treating them as proof that
an experiment is disposable.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote


ROOT = Path(__file__).resolve().parents[1]
MAINTAINED = {
    'README.md', 'docs/README.md', 'docs/REPOSITORY_GUIDE.md',
    'docs/FILE_AUDIT_20261201.md', 'scripts/README.md', 'ops/README.md',
    'results/README.md', 'runs/README.md', 'docs/archive/README.md',
}


def git(repo, *args):
    return subprocess.check_output(['git', '-C', str(repo), *args])


def snapshot(repo, reference):
    records = []
    raw = git(repo, 'ls-tree', '-rlz', reference).decode('utf-8')
    for record in raw.rstrip('\0').split('\0'):
        prefix, path = record.split('\t', 1)
        mode, kind, blob, size = prefix.split()
        if kind == 'blob':
            records.append({'path': path, 'bytes': int(size), 'git_blob': blob, 'mode': mode})
    return records


def duplicate_groups(records):
    groups = defaultdict(list)
    for row in records:
        groups[row['git_blob']].append(row)
    result = []
    for blob, rows in groups.items():
        if len(rows) < 2:
            continue
        paths = [r['path'] for r in rows]
        if all(p.startswith('runs/') for p in paths):
            role = 'Identical run outputs under distinct experiment names; retain provenance paths'
        elif all(p.startswith('results/') for p in paths):
            role = 'Shared result or cache snapshot; retain evidence paths'
        elif not rows[0]['bytes']:
            role = 'Empty files; review each path separately'
        else:
            role = 'Utility or historical launcher copy; consolidate only with caller migration'
        result.append({'git_blob': blob, 'bytes_each': rows[0]['bytes'], 'paths': paths,
                       'extra_checkout_bytes': rows[0]['bytes']*(len(rows)-1), 'role': role})
    return sorted(result, key=lambda g: (-g['extra_checkout_bytes'], g['paths']))


def links(repo):
    # Include newly added navigation pages without scanning ignored datasets/models.
    paths = git(repo, 'ls-files', '--cached', '--others', '--exclude-standard', '-z').decode().rstrip('\0').split('\0')
    missing = []
    count = 0
    for path in sorted(set(paths)):
        source = repo/path
        if source.suffix.lower() != '.md' or not source.is_file():
            continue
        text = source.read_text(encoding='utf-8', errors='replace')
        text = re.sub(r'(?ms)^```[^\n]*\n.*?^```[^\n]*', '', text)
        for match in re.finditer(r'!?\[[^\]\n]*\]\(([^)\n]+)\)', text):
            target = match.group(1).strip()
            if target.startswith('<'):
                target = target[1:target.index('>')]
            else:
                target = re.split(r'\s+[\"\']', target, maxsplit=1)[0]
            if re.match(r'^[a-zA-Z][a-zA-Z0-9+.-]*:', target) or target.startswith('//'):
                continue
            target = unquote(target.split('#', 1)[0].split('?', 1)[0])
            if not target:
                continue
            count += 1
            resolved = (repo/target.lstrip('/')) if target.startswith('/') else source.parent/target
            if not resolved.exists():
                missing.append({'source': path, 'target': target, 'maintained_navigation': path in MAINTAINED})
    return {'relative_links_checked': count, 'missing_targets': missing,
            'maintained_missing_count': sum(r['maintained_navigation'] for r in missing),
            'scope': 'Local Markdown destinations outside fenced code; no web/fragment validation.'}


def make_report(audit):
    lines = [
        '# 仓库文件核查与整理记录：2026-12-01', '',
        f"统计基准为整理前提交 `{audit['reference_commit']}`。本轮保留既有实验文件，补齐本地历史材料并新增导航。", '',
        '## 文件规模', '',
        f"该提交共 **{audit['tracked_files']:,} 个文件**，Git 中未压缩内容共 **{audit['committed_bytes']:,} 字节**。Windows 工作副本因换行格式不同约为 977 MB。这里不把 Git 压缩体积、工作副本体积和本地模型/语料体积相加。", '',
        '| 目录 | 文件数 | 提交内容字节数 |', '| --- | ---: | ---: |',
    ]
    for name, row in audit['by_root'].items():
        lines.append(f"| `{name}` | {row['files']} | {row['bytes']:,} |")
    lines += ['', '## 完全相同的文件', '',
              f"按 Git blob 核查，共 **{len(audit['exact_duplicate_groups'])} 组**完全相同的内容，在工作副本额外占用约 **{audit['duplicate_extra_checkout_bytes']:,} 字节**。Git 本身已共享同一 blob；删一个路径不会直接缩小既有历史。", '',
              '多数重复项是不同实验名保留的同一排序，或不同复现实验引用的同一缓存。它们保留实验身份与旧命令，继续保留。完整路径如下。', '',
              '| 相同内容的路径 | 单份字节 | 处理 |', '| --- | ---: | --- |']
    for group in audit['exact_duplicate_groups']:
        lines.append('| ' + '<br>'.join(f'`{p}`' for p in group['paths']) + f" | {group['bytes_each']:,} | {group['role']} |")
    lines += ['', '## 可从当前目录清理的候选', '',
              '本轮只列清单，原文件仍保留。论文源文件、PDF、评测日志和结果不在删除清单内。', '',
              '| 路径 | 字节 | 判断依据 |', '| --- | ---: | --- |']
    for row in audit['cleanup_candidates']:
        lines.append(f"| `{row['path']}` | {row['bytes']:,} | {row['reason']} |")
    lines += ['', '其中 `paper/main.aux`、`paper/main.log`、`paper/main.out` 由 LaTeX 重建；`retic` 是零字节根目录文件，整理前文档、代码与配置中未找到字面引用。这四项合计约 35 KB。实验回放的 `results/test_replay/replay_20261110.log` 是验证证据，继续保留。', '',
              '已增加仅针对论文编译副产物的忽略规则，避免后续继续积累；已有跟踪文件不因忽略规则自动移除。', '',
              '## 本地材料同步', '',
              '对 `D:/RETECO/{docs,scripts,ops,paper}` 逐文件比较，发现 118 个当时未在仓库同名路径下的文件。已补齐 **16 份有独立用途的历史材料**：2 份旧研究文档、8 个研究/审计脚本、4 个历史启动入口和 2 份论文历史版本。源文件内容与 SHA256 记录在[同步清单](../results/analysis/repository_sync_manifest_20261201.json)。旧文档放入 `docs/archive/`，历史启动入口与当前流程分开说明。', '',
              '其余 102 个本地文件保持原位：67 份论文编译日志、15 张预览图、10 个论文修改脚本、9 份论文修改片段，以及一个一次性补丁脚本。它们没有加入公共工作流程。原根目录的 14 份同名但不同内容的文件也有比较记录；仓库中的维护版本保留，未用较旧副本覆盖。受忽略规则保护的语料、向量、权重与缓存继续留在本地。', '',
              '原长篇首页逐字保存在 [README_HISTORY.md](../README_HISTORY.md)，其 SHA256 在同步清单中。新首页只承担项目状态与导航，不改变旧实验结论。', '',
              '## 链接与验证', '',
              f"已检查 **{audit['markdown_links']['relative_links_checked']} 个本地 Markdown 链接目标**；维护入口缺失目标数为 **{audit['markdown_links']['maintained_missing_count']}**。此检查覆盖本地相对路径，不访问网页或校验章节锚点。", '',
    ]
    missing = audit['markdown_links']['missing_targets']
    if missing:
        lines += ['历史页中的缺失路径保留在下面，供后续逐条恢复。', '', '| 来源 | 缺失目标 |', '| --- | --- |']
        lines += [f"| `{r['source']}` | `{r['target']}` |" for r in missing]
    else:
        lines += ['已扫描 Markdown 中未发现缺失的本地路径。']
    lines += ['', '研究数字继续由 `python scripts/check_claims.py` 核对。本轮整理不运行训练、不更换模型、不新增官方 dev/test 评测。', '',
              '## 后续维护', '',
              '新实验按“协议 → 预测锁定 → 结果 JSON → 完整报告 → 中文状态页”入库。使用[仓库导航](REPOSITORY_GUIDE.md)、[文档目录](README.md)和[结果说明](../results/README.md)查找材料。旧结果与旧稿件保持原路径；需要集中研究阅读时，从导航进入。', '']
    return '\n'.join(lines)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--repo', type=Path, default=ROOT)
    cli.add_argument('--reference', default='8e15b3c67f408ce029efb8466a81197b197944fc')
    cli.add_argument('--output', type=Path, default=ROOT/'results/analysis/repository_file_audit_20261201.json')
    cli.add_argument('--report', type=Path, default=ROOT/'docs/FILE_AUDIT_20261201.md')
    args = cli.parse_args()
    reference = git(args.repo, 'rev-parse', args.reference).decode().strip()
    records = snapshot(args.repo, reference)
    by_root = defaultdict(lambda: {'files': 0, 'bytes': 0})
    for row in records:
        group = by_root[row['path'].split('/')[0]]
        group['files'] += 1
        group['bytes'] += row['bytes']
    duplicates = duplicate_groups(records)
    sizes = {row['path']: row['bytes'] for row in records}
    references = subprocess.run(['git', '-C', str(args.repo), 'grep', '-l', '-I', '-F', '-e', 'retic',
                                 reference, '--', 'README.md', 'docs', 'scripts', 'ops', 'configs'],
                                capture_output=True, text=True)
    if references.returncode not in (0, 1):
        raise RuntimeError(references.stderr)
    placeholder_references = references.stdout.splitlines()
    candidates = []
    for name in ('retic', 'paper/main.aux', 'paper/main.log', 'paper/main.out'):
        if name in sizes:
            reason = ('零字节根目录占位文件，无既有字面引用' if not placeholder_references
                      else '零字节根目录占位文件；引用路径见审计 JSON') if name == 'retic' else 'LaTeX 可重建的编译副产物'
            candidates.append({'path': name, 'bytes': sizes[name], 'reason': reason})
    audit = {'reference_commit': reference, 'tracked_files': len(records),
             'committed_bytes': sum(r['bytes'] for r in records),
             'by_root': dict(sorted(by_root.items())), 'exact_duplicate_groups': duplicates,
             'duplicate_extra_checkout_bytes': sum(g['extra_checkout_bytes'] for g in duplicates),
             'empty_paths': [r['path'] for r in records if not r['bytes']],
             'cleanup_candidates': candidates, 'deleted_paths': [],
             'original_placeholder_reference_paths': placeholder_references,
             'retained_scientific_log': 'results/test_replay/replay_20261110.log',
             'records': records, 'markdown_links': {'relative_links_checked': 0, 'maintained_missing_count': 0, 'missing_targets': []}}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(make_report(audit), encoding='utf-8')
    audit['markdown_links'] = links(args.repo)
    args.report.write_text(make_report(audit), encoding='utf-8')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(audit, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    print(json.dumps({k: audit[k] for k in ('reference_commit', 'tracked_files', 'committed_bytes', 'duplicate_extra_checkout_bytes')}, indent=2))
    print(json.dumps(audit['markdown_links'], ensure_ascii=False, indent=2))
    if audit['markdown_links']['maintained_missing_count']:
        raise SystemExit('Maintained navigation has missing local links')


if __name__ == '__main__':
    main()
