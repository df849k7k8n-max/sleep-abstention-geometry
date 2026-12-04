# -*- coding: utf-8 -*-
"""把 paper/METHOD_three_step_test.md 渲染成 A4 技术笔记 HTML（再用 Edge 打印 PDF）。

支持子集：标题、段落、无序/有序列表、引用、表格（支持 `<!--w:..-->` 列宽提示）、
围栏代码块、分隔线、**粗体**、`代码`。数学用 Unicode 纯文本，不依赖 MathJax。
"""
import html
import os
import re

SRC = "paper/METHOD_three_step_test.md"
OUT = "paper/method_note.html"
FONT = 8.0
LH = 1.40

CSS = """
@page { size: A4; margin: 11mm 14mm 9mm 14mm; }
* { box-sizing: border-box; }
body {
  font-family: "Segoe UI", "Microsoft YaHei", "PingFang SC", sans-serif;
  font-size: %(font)spt; line-height: %(lh)s; color: #1B1A17;
  margin: 0 auto; padding: 0; max-width: 182mm;
  text-align: left; hyphens: none; overflow-wrap: break-word;
}
h1 { font-size: 15pt; line-height: 1.28; margin: 0 0 1.6mm 0; color: #111; font-weight: 700; }
h2 { font-size: 9.9pt; margin: 2.6mm 0 1.1mm 0; padding-bottom: .8mm;
     border-bottom: .6pt solid #D8D4CB; color: #111; font-weight: 700; }
h3 { font-size: 9.3pt; margin: 2.4mm 0 1.0mm 0; color: #1B1A17; font-weight: 700; }
p { margin: 0 0 1.5mm 0; }
strong { font-weight: 700; color: #000; }
code { font-family: "Cascadia Mono", Consolas, monospace; font-size: 7.5pt;
       background: #F3F1EA; padding: 0 1pt; border-radius: 1.5pt;
       overflow-wrap: anywhere; word-break: break-word; }
pre { font-family: "Cascadia Mono", Consolas, monospace; font-size: 8.2pt;
      line-height: 1.45; background: #F7F5EF; border-left: 2.2pt solid #C8BEA6;
      margin: 1.2mm 0 2.0mm 0; padding: 1.6mm 3mm; white-space: pre-wrap; }
pre code { background: none; padding: 0; font-size: 8.2pt; word-break: normal; }
blockquote { margin: 0 0 2.4mm 0; padding: 1.8mm 3.2mm; background: #F7F5EF;
             border-left: 2.2pt solid #B9AE97; color: #2E2C27; }
blockquote p { margin: 0 0 1.1mm 0; }
blockquote p:last-child { margin: 0; }
hr { border: 0; border-top: .6pt solid #D8D4CB; margin: 2.8mm 0; }
ul, ol { margin: 0 0 1.4mm 0; padding-left: 5mm; }
li { margin: 0 0 .6mm 0; }
table { width: 100%%; table-layout: fixed; border-collapse: collapse;
        margin: 1.2mm 0 2.0mm 0; font-size: 7.6pt; line-height: 1.30; }
thead { display: table-header-group; }
tr { page-break-inside: avoid; }
th { background: #EFEBE1; font-weight: 700; text-align: left;
     border-top: .9pt solid #8C8371; border-bottom: .6pt solid #B9AE97;
     padding: 1.0mm 1.3mm; color: #111; }
td { border-bottom: .4pt solid #DED9CE; padding: .95mm 1.3mm; vertical-align: top;
     overflow-wrap: break-word; }
tr:last-child td { border-bottom: .9pt solid #8C8371; }
td:first-child { font-weight: 600; }
""" % {"font": FONT, "lh": LH}


def inline(t):
    t = html.escape(t)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    t = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", t)
    return t.replace("->", "→")


TBL_START = ("|", ">", "#", "---", "```", "<!--")


def convert(md):
    lines = md.splitlines()
    out, i, widths = [], 0, None
    while i < len(lines):
        s = lines[i].strip()

        if not s:
            i += 1
            continue

        # 列宽提示
        m = re.match(r"^<!--w:([\d,]+)-->$", s)
        if m:
            widths = [float(x) for x in m.group(1).split(",")]
            i += 1
            continue

        # 围栏代码块
        if s.startswith("```"):
            i += 1
            buf = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                buf.append(lines[i])
                i += 1
            i += 1
            out.append("<pre><code>%s</code></pre>" % html.escape("\n".join(buf)))
            continue

        if s == "---":
            out.append("<hr>")
            i += 1
            continue

        m = re.match(r"^(#{1,3})\s+(.*)$", s)
        if m:
            lvl = len(m.group(1))
            out.append("<h%d>%s</h%d>" % (lvl, inline(m.group(2)), lvl))
            i += 1
            continue

        # 表格
        if s.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:\-|]+\|$", lines[i + 1].strip()):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(lines[i].strip())
                i += 1
            cells = [[c.strip() for c in r.strip("|").split("|")] for r in rows]
            head, body = cells[0], cells[2:]
            t = ["<table>"]
            if widths and len(widths) == len(head):
                t.append("<colgroup>" + "".join('<col style="width:%g%%">' % w for w in widths) + "</colgroup>")
            t.append("<thead><tr>" + "".join("<th>%s</th>" % inline(c) for c in head) + "</tr></thead><tbody>")
            for r in body:
                t.append("<tr>" + "".join("<td>%s</td>" % inline(c) for c in r) + "</tr>")
            t.append("</tbody></table>")
            out.append("".join(t))
            widths = None
            continue

        # 引用
        if s.startswith(">"):
            buf = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                buf.append(lines[i].strip().lstrip(">").strip())
                i += 1
            paras = [p for p in buf if p.strip()]
            out.append("<blockquote>%s</blockquote>" % "".join("<p>%s</p>" % inline(p) for p in paras))
            continue

        # 列表
        if re.match(r"^[-*]\s+", s) or re.match(r"^\d+\.\s+", s):
            ordered = bool(re.match(r"^\d+\.\s+", s))
            tag = "ol" if ordered else "ul"
            items = []
            while i < len(lines):
                cur = lines[i].strip()
                if ordered and re.match(r"^\d+\.\s+", cur):
                    items.append(re.sub(r"^\d+\.\s+", "", cur))
                elif not ordered and re.match(r"^[-*]\s+", cur):
                    items.append(re.sub(r"^[-*]\s+", "", cur))
                else:
                    break
                i += 1
            out.append("<%s>%s</%s>" % (tag, "".join("<li>%s</li>" % inline(x) for x in items), tag))
            continue

        # 段落
        buf = []
        while i < len(lines):
            cur = lines[i].strip()
            if not cur or cur.startswith(TBL_START) or re.match(r"^[-*]\s+", cur) or re.match(r"^\d+\.\s+", cur):
                break
            buf.append(cur)
            i += 1
        if buf:
            out.append("<p>%s</p>" % inline(" ".join(buf)))
        else:
            i += 1
    return "\n".join(out)


def main():
    md = open(SRC, encoding="utf-8").read()
    body = convert(md)
    doc = ('<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">'
           '<title>τ 恒等式与 FCE/RCE 归约：三步条件检验</title>'
           "<style>%s</style></head><body>%s</body></html>" % (CSS, body))
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(doc)
    leftover = body.count("```") + body.count("<!--w:")
    print("wrote %s %.1f KB | tables %d | h2 %d | h3 %d | pre %d | leftover %d"
          % (OUT, os.path.getsize(OUT) / 1024, body.count("<table"),
             body.count("<h2"), body.count("<h3"), body.count("<pre"), leftover))


if __name__ == "__main__":
    main()
