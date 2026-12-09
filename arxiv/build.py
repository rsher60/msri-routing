"""Build the arXiv LaTeX source from ../msri_paper.md.

msri_paper.md stays the single source of truth; this script regenerates body.tex.
Output is pure ASCII so it compiles under arXiv's pdflatex.

Run: python arxiv/build.py [SOURCE.md OUT_DIR]   (needs pandoc)
Defaults: ../msri_paper.md -> arxiv/ (full report).
"""
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).parent
SRC = HERE.parent / "msri_paper.md"

CITES = {
    "[Cohen, 1960; Cohen, 1968]": r"\citep{cohen1960,cohen1968}",
    "(Bai et al., 2025)": r"\citep{bai2025qwen}",
    "[Flesch, 1948]": r"\citep{flesch1948}",
    "[Ong et al., 2024]": r"\citep{ong2024routellm}",
    "[Chen et al., 2023]": r"\citep{chen2023frugalgpt}",
    "[Zhong et al., 2019]": r"\citep{zhong2019publaynet}",
    "[Li et al., 2020]": r"\citep{li2020docbank}",
    "[Pfitzmann et al., 2022]": r"\citep{pfitzmann2022doclaynet}",
    "[Xu et al., 2020]": r"\citep{xu2020layoutlm}",
    "[Auer et al., 2024]": r"\citep{auer2024docling}",
    "[Wang et al., 2024]": r"\citep{wang2024mineru}",
    "[Blecher et al., 2023]": r"\citep{blecher2023nougat}",
    "[Cohen, 1960]": r"\citep{cohen1960}",
    "[Cohen, 1968]": r"\citep{cohen1968}",
    "[Spearman, 1904]": r"\citep{spearman1904}",
    "Landis and Koch [1977]": r"\citet{landis1977}",
    "(Efron, 1979)": r"\citep{efron1979}",
    "(Chen & Guestrin, 2016)": r"\citep{chen2016xgboost}",
    "Bai et al., 2025": r"\citealp{bai2025qwen}",
}

UNICODE = {
    "—": "---", "–": "--", "−": r"\ensuremath{-}", "×": r"\ensuremath{\times}",
    "≈": r"\ensuremath{\approx}", "±": r"\ensuremath{\pm}", "Δ": r"\ensuremath{\Delta}",
    "·": r"\ensuremath{\cdot}", "≤": r"\ensuremath{\le}", "≥": r"\ensuremath{\ge}",
    "…": r"\ldots{}", "ρ": r"\ensuremath{\rho}", "κ": r"\ensuremath{\kappa}",
}


def split_paper(md: str) -> tuple[str, str]:
    """Return (abstract, body) with front matter, title block and references removed."""
    abstract = re.search(r"## Abstract\n\n(.*?)\n\n---", md, re.S).group(1).strip()
    end = md.index("## References") if "## References" in md else len(md)
    body = md[md.index("## 1. Introduction"):end]
    body = re.sub(r"^---\s*$", "", body, flags=re.M)
    return abstract, body


def cite(text: str) -> str:
    for k, v in CITES.items():
        text = text.replace(k, v)
    left = re.findall(r"[A-Z][a-z]+(?: et al\.| & [A-Z][a-z]+)?,? \[?[12][0-9]{3}\]?\)?", text)
    left = [x for x in left if re.search(r"(et al\.|&|\[)", x) or x.endswith(")")]
    if left:
        raise ValueError(f"unconverted citations: {left}")
    return text


def to_latex(md: str) -> str:
    out = subprocess.run(["pandoc", "-f", "markdown+raw_tex-auto_identifiers", "-t", "latex", "--wrap=preserve"],
                         input=md, capture_output=True, text=True, check=True).stdout
    for k, v in UNICODE.items():
        out = out.replace(k, v)
    bad = sorted({c for c in out if ord(c) > 127})
    if bad:
        raise ValueError(f"unmapped non-ASCII characters: {bad}")
    return out


_TABLE = re.compile(
    r"^\\textbf\{(Table \d+\..*?)\}\n\n"          # bold caption paragraph
    r"(\\begin\{longtable\}\[\]\{.*?@\{\}\}\n)"   # column spec, ends with @{}}
    r"(\\toprule\\noalign\{\}\n.*?\\midrule\\noalign\{\}\n)"  # header rows
    r"\\endhead\n",
    re.M | re.S,
)


def caption_into_longtable(tex: str) -> str:
    """Put each table's caption inside its longtable's first head.

    A caption written as a separate paragraph before the longtable can be
    split from the table at a page break, and longtable then prints the
    header row above the caption as well as below it. Inside \\endfirsthead
    the caption and the header always stay together.
    """
    def repl(m: re.Match) -> str:
        cap, begin, head = m.groups()
        return (f"{begin}\\caption*{{\\textbf{{{cap}}}}}\\\\\n"
                f"{head}\\endfirsthead\n{head}\\endhead\n")
    return _TABLE.sub(repl, tex)


def main() -> None:
    import sys
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else SRC
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE
    md = src.read_text()
    abstract, body = split_paper(md)
    body = cite(body)
    (out / "abstract.tex").write_text(to_latex(abstract))
    parts = {"body": body}
    if "## Appendix" in body:
        i = body.index("## Appendix")
        parts = {"body": re.sub(r"\n-{3,}\s*$", "\n", body[:i].rstrip()) + "\n", "appendix": body[i:]}
    for name, part in parts.items():
        tex = caption_into_longtable(to_latex(part))
        tex = re.sub(r"^(\\textbf\{Table \d)", r"\\needspace{12\\baselineskip}\1", tex, flags=re.M)
        (out / f"{name}.tex").write_text(tex)
    print("wrote", ", ".join(f"{n}.tex" for n in ["abstract", *parts]))


if __name__ == "__main__":
    main()
