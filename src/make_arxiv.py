"""Build an arXiv-ready (pdflatex-compatible) copy of the paper.

arXiv compiles with pdfLaTeX, which cannot typeset Urdu with fontspec. We render
each \\ur{...} snippet to a tiny cropped PDF with Tectonic (XeTeX) and replace it
by \\includegraphics in the arXiv copy.

Usage: python -I src/make_arxiv.py paper arxiv
"""
import re
import shutil
import subprocess
import sys
from pathlib import Path

TECTONIC = str(Path.home() / ".local/bin/tectonic")
UR = re.compile(r"\\ur\{([^{}]*)\}")

SNIP = r"""\documentclass[11pt,border=0.4pt]{standalone}
\usepackage{fontspec}
\newfontfamily\urdufont[Script=Arabic]{Noto Naskh Arabic}
\TeXXeTstate=1
\begin{document}
{\urdufont\beginR %s\endR}
\end{document}
"""


def main(src_dir, out_dir):
    src, out = Path(src_dir), Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    (out / "urdu").mkdir(parents=True)
    tex = (src / "main.tex").read_text(encoding="utf-8")
    snippets = []

    def repl(m):
        text = m.group(1)
        if text not in snippets:
            snippets.append(text)
        i = snippets.index(text)
        return r"\urimg{ur%02d}" % i

    body = UR.sub(repl, tex)
    tables = {f.name: UR.sub(repl, f.read_text(encoding="utf-8")) for f in sorted((src / "tables").glob("*.tex"))}
    for i, text in enumerate(snippets):
        f = out / "urdu" / f"ur{i:02d}.tex"
        f.write_text(SNIP % text, encoding="utf-8")
        subprocess.run([TECTONIC, "-X", "compile", "--outdir", str(f.parent), str(f)],
                       check=True, capture_output=True)
        f.unlink()
    # preamble: drop XeTeX-only lines, add pdflatex font setup + image macro
    body = re.sub(r"% FONTS-BEGIN.*?% FONTS-END\n",
                  lambda m: "\\usepackage[T1]{fontenc}\n\\usepackage[utf8]{inputenc}\n\\usepackage{times}\n"
                            "\\usepackage{inconsolata}\n", body, flags=re.S)
    body = re.sub(r"\\newfontfamily\\urdufont.*\n", "", body)
    body = body.replace("\\TeXXeTstate=1\n", "")
    body = re.sub(r"\\newcommand\{\\ur\}.*\n",
                  "\\\\newcommand{\\\\urimg}[1]{\\\\raisebox{-0.3ex}{\\\\includegraphics{urdu/#1}}}\n",
                  body)
    body = body.replace("% Compile with: tectonic main.tex   (XeTeX engine, needed for Urdu script)",
                        "% arXiv copy: compile with pdflatex; Urdu snippets are pre-rendered PDFs in urdu/")
    # named version for arXiv
    body = "\\def\\NAMED{1}\n" + body
    (out / "main.tex").write_text(body, encoding="utf-8")
    for f in ["acl.sty", "acl_natbib.bst", "references.bib"]:
        shutil.copy(src / f, out / f)
    (out / "tables").mkdir()
    for name, t in tables.items():
        (out / "tables" / name).write_text(t, encoding="utf-8")
    # arXiv recommends shipping the .bbl: compile once and keep it
    subprocess.run([TECTONIC, "-X", "compile", "--keep-intermediates", str(out / "main.tex")], check=True,
                   capture_output=True)
    for f in out.iterdir():
        if f.suffix in {".aux", ".log", ".out", ".blg"}:
            f.unlink()
    for extra in ["figures"]:
        if (src / extra).exists():
            shutil.copytree(src / extra, out / extra)
    print(f"{len(snippets)} Urdu snippets rendered; arXiv source in {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
