#!/usr/bin/env python3
"""Convert docs/PAPER_4PAGE.md into an ACL-style LaTeX document (paper/main.tex).

Supported Markdown subset: `#`/`##`/`###` headings, paragraphs, pipe tables,
`-` bullets, `**bold**`, `*italic*`, `` `code` ``, and the Unicode symbols that
appear in the text.  The References section is converted to a real
`thebibliography` so `\\cite{...}` works.
"""
import argparse
import re
from pathlib import Path
from urllib.parse import urljoin, urlsplit

PRE = r"""\documentclass[11pt]{article}
\PassOptionsToPackage{numbers}{natbib}
\usepackage[review]{acl}
\makeatletter\acl@anonymizefalse\makeatother
\usepackage{times}
\usepackage{latexsym}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{microtype}
\usepackage[htt]{hyphenat}
\usepackage{booktabs}
\usepackage{amsmath}
\usepackage{graphicx}
\sloppy
\setlength{\tabcolsep}{4pt}
\title{%(title)s}
\author{Author Name \\ Affiliation \\ \texttt{email@example.org}}
\date{}
\begin{document}
\maketitle
"""

UNI = {
    "\u0394": r"$\Delta$", "\u03b1": r"$\alpha$", "\u03b2": r"$\beta$",
    "\u03b3": r"$\gamma$", "\u03b4": r"$\delta$", "\u03b5": r"$\epsilon$",
    "\u03bb": r"$\lambda$", "\u03bc": r"$\mu$", "\u03c3": r"$\sigma$",
    "\u03c4": r"$\tau$", "\u03b8": r"$\theta$", "\u2248": r"$\approx$",
    "\u2264": r"$\leq$", "\u2265": r"$\geq$", "\u00b1": r"$\pm$",
    "\u00d7": r"$\times$", "\u2192": r"$\to$", "\u2212": "-",
    "\u2014": "---", "\u2013": "--", "\u2026": r"\ldots{}",
    "\u2019": "'", "\u2018": "`", "\u201c": "``", "\u201d": "''",
    "\u00b0": r"$^{\circ}$", "\u00a0": " ", "\u00b7": r"$\cdot$",
}


def esc(s, source_url=None):
    if source_url:
        pieces = []
        offset = 0
        for link in re.finditer(r"\[([^\]]+)\]\(([^()\s]+)\)", s):
            target = urljoin(source_url, link.group(2))
            if urlsplit(target).scheme not in {"http", "https"}:
                raise ValueError(f"Unsupported link target: {target}")
            pieces.append(esc(s[offset:link.start()]))
            url = re.sub(r"[{}%#]", lambda match: "\\" + match.group(), target)
            pieces.append(r"\href{%s}{%s}" % (url, esc(link.group(1))))
            offset = link.end()
        pieces.append(esc(s[offset:]))
        return "".join(pieces)
    out = []
    for ch in s:
        if ch in UNI:
            out.append(UNI[ch])
        elif ch in "&%$#_{}":
            out.append("\\" + ch)
        elif ch == "\\":
            out.append(r"\textbackslash{}")
        elif ch == "~":
            out.append(r"\textasciitilde{}")
        elif ch == "^":
            out.append(r"\textasciicircum{}")
        elif ch == "'":
            out.append("\u2019")
        else:
            out.append(ch)
    s = "".join(out)
    s = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", s)
    s = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\\emph{\1}", s)
    s = re.sub(r"`(.+?)`", r"\\texttt{\1}", s)
    def _cite(m):
        keys = re.findall(r"@([A-Za-z0-9_]+)", m.group(1))
        return r"\citep{" + ",".join(keys) + "}"
    s = re.sub(r"\[(@[A-Za-z0-9_]+(?:;\s*@[A-Za-z0-9_]+)*)\]", _cite, s)
    return s


def table(rows, render=esc, working_draft=False):
    header, body = rows[0], rows[1:]
    cols = len(header)
    if working_draft and cols == 2:
        content = [" & ".join(render(c.strip()) for c in r) + r" \\" for r in rows]
        return "\n".join([r"\begin{table}[H]", r"\centering", r"\small",
            r"\begin{tabularx}{\columnwidth}{@{}Xr@{}}", r"\toprule", content[0], r"\midrule",
            *content[1:], r"\bottomrule", r"\end{tabularx}",
            r"\caption{Results on the 519 official development queries.}", r"\end{table}"])
    spec = "l" + "r" * (cols - 1)
    wide = cols >= 6
    env = "table*" if wide else "table"
    width = r"\textwidth" if wide else r"\columnwidth"
    size = r"\scriptsize" if wide else r"\footnotesize"
    lines = [r"\begin{%s}[t]" % env, r"\centering", size,
             r"\resizebox{%s}{!}{%%" % width,
             r"\begin{tabular}{%s}" % spec, r"\toprule",
             " & ".join(render(c.strip()) for c in header) + r" \\", r"\midrule"]
    for r in body:
        r = r + [""] * (cols - len(r))
        lines.append(" & ".join(render(c.strip()) for c in r[:cols]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}%", r"\end{%s}" % env]
    return "\n".join(lines)

def convert(md, *, source_url=None, working_draft=False):
    lines = md.splitlines()
    title = "Multi-evidence re-ranking for RETECO Track 1a"
    body = []
    para = []
    bullets = []
    state = {"abstract": False, "refs": False}

    def render(text):
        return esc(text, source_url)

    def flush_para():
        nonlocal para
        if not para:
            return
        text = " ".join(para)
        para = []
        if state["refs"]:
            m = re.match(r"^\[([A-Za-z0-9_]+)\]\s*(.+)$", text.strip(), re.S)
            if m:
                clean = re.sub(r"\(`%s`\)$" % re.escape(m.group(1)), "",
                               m.group(2)).strip()
                yr = re.search(r"\b(19\d\d|20\d\d)\b", clean)
                yr = yr.group(1) if yr else "n.d."
                first = re.split(r",| and ", clean)[0].strip()
                surname = first.split()[-1] if first.split() else "Anon"
                many = "," in clean.split(str(yr))[0]
                label = "%s%s(%s)" % (surname, " et al." if many else "", yr)
                body.append(r"\bibitem[%s]{%s} %s"
                            % (esc(label), m.group(1), render(clean)))
            return
        body.append(render(text))
        body.append("")

    def flush_bullets():
        nonlocal bullets
        if bullets:
            body.append(r"\begin{itemize}")
            for b in bullets:
                body.append(r"\item " + render(b))
            body.append(r"\end{itemize}")

    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if s.startswith("# ") and not s.startswith("## "):
            title = s[2:].split("(")[0].strip()
            i += 1
            continue
        if working_draft and s == "System paper working draft, December 2026":
            i += 1
            continue
        if s.startswith("## "):
            flush_para(); flush_bullets()
            name = s[3:].strip()
            if state["abstract"]:
                body.append(r"\end{abstract}")
                state["abstract"] = False
            low = name.lower()
            if low == "abstract":
                body.append(r"\begin{abstract}")
                state["abstract"] = True
            elif low.startswith("references"):
                state["refs"] = True
                if working_draft:
                    body.append(r"\balance")
                body.append(r"\begin{thebibliography}{99}")
                body.append(r"\small")
            else:
                if state["refs"]:
                    body.append(r"\end{thebibliography}")
                    body.append("")
                    state["refs"] = False
                body.append(r"\section*{%s}" % esc(name))
            i += 1
            continue
        if s.startswith("### "):
            flush_para(); flush_bullets()
            if state["refs"]:
                body.append(r"\end{thebibliography}")
                body.append("")
                state["refs"] = False
            body.append(r"\subsection*{%s}" % esc(s[4:].strip()))
            i += 1
            continue
        if s.startswith(">"):
            i += 1
            continue
        if s.startswith("|"):
            flush_para(); flush_bullets()
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                if not re.match(r"^[\s:\-|]+$", lines[i].strip()):
                    rows.append(lines[i].strip().strip("|").split("|"))
                i += 1
            body.append(table(rows, render, working_draft))
            body.append("")
            continue
        if s.startswith("- "):
            flush_para()
            bullets.append(s[2:].strip())
            i += 1
            continue
        if not s:
            flush_para(); flush_bullets()
            i += 1
            continue
        para.append(s)
        i += 1
    flush_para(); flush_bullets()
    if state["abstract"]:
        body.append(r"\end{abstract}")
    if state["refs"]:
        body.append(r"\end{thebibliography}")
    preamble = PRE
    if working_draft:
        preamble = preamble.replace(r"\usepackage[review]{acl}", r"\usepackage[preprint]{acl}")
        preamble = preamble.replace(r"\author{Author Name \\ Affiliation \\ \texttt{email@example.org}}",
                                    r"\author{System paper working draft \\ December 2026}")
        preamble = preamble.replace(r"\usepackage[htt]{hyphenat}" + "\n", "")
        preamble = preamble.replace(r"\usepackage{graphicx}", r"\usepackage{graphicx,tabularx,float,balance}")
        preamble = preamble.replace(r"\date{}", r"\date{}" + "\n" +
                                    r"\hypersetup{colorlinks=true,urlcolor=blue,pdftitle={%(title)s}}")
    return preamble % {"title": esc(title)} + "\n".join(body) + "\n\\end{document}\n"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path, nargs="?", default=Path("docs/PAPER_4PAGE.md"))
    cli.add_argument("output", type=Path, nargs="?", default=Path("paper/main.tex"))
    cli.add_argument("--source-url", help="Resolve Markdown links against a public source revision")
    cli.add_argument("--working-draft", action="store_true", help="Render the current manuscript in ACL preprint style")
    args = cli.parse_args()
    tex = convert(args.source.read_text(encoding="utf-8"), source_url=args.source_url,
                  working_draft=args.working_draft)
    args.output.write_text(tex, encoding="utf-8")
    print("wrote", args.output, len(tex), "chars")
