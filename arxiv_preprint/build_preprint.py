"""Build the preprint-format LaTeX source from ../msri_preprint.md.

The markdown is split at <!-- ABSTRACT -->, <!-- BODY --> and <!-- APPENDIX -->
markers. Citation and Unicode handling are shared with arxiv/build.py.

Run: python arxiv_preprint/build_preprint.py   (needs pandoc)
"""
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "arxiv"))
from build import cite, to_latex  # noqa: E402

SRC = HERE.parent / "msri_preprint.md"


def main() -> None:
    md = SRC.read_text()
    _, rest = md.split("<!-- ABSTRACT -->")
    abstract, rest = rest.split("<!-- BODY -->")
    body, appendix = rest.split("<!-- APPENDIX -->")
    for name, part in {"abstract": abstract, "body": body, "appendix": appendix}.items():
        (HERE / f"{name}.tex").write_text(to_latex(cite(part.strip()) + "\n"))
    print("wrote abstract.tex, body.tex, appendix.tex")


if __name__ == "__main__" and len(sys.argv) == 1:
    main()


def build_docx(out: Path) -> None:
    """Word copy for review, with the PDF's section numbers and appendix letters in the headings."""
    import re
    import subprocess
    md = SRC.read_text()
    head, rest = md.split("<!-- BODY -->")
    body, appendix = rest.split("<!-- APPENDIX -->")
    counters = [0, 0]

    def number(m: "re.Match") -> str:
        hashes, title = m.group(1), m.group(2)
        if "{-}" in title:
            return m.group(0)
        if hashes == "#":
            counters[0] += 1
            counters[1] = 0
            return f"# {counters[0]} {title}"
        counters[1] += 1
        return f"## {counters[0]}.{counters[1]} {title}"

    body = re.sub(r"^(#{1,2}) (.+)$", number, body, flags=re.M)
    letters = iter("ABCDEFGH")
    appendix = re.sub(r"^# (.+)$", lambda m: f"# {next(letters)} {m.group(1)}", appendix, flags=re.M)
    head = head.replace("<!-- ABSTRACT -->", "# Abstract {-}")
    n = iter(range(1, 100))
    body = re.sub(r"^Table: ", lambda m: f"Table: Table {next(n)}. ", body, flags=re.M)
    appendix = re.sub(r"^Table: ", lambda m: f"Table: Table {next(n)}. ", appendix, flags=re.M)
    text = head + body + "\n# References {-}\n\nSee the PDF for the formatted reference list.\n\n# Appendices {-}\n" + appendix
    subprocess.run(["pandoc", "-f", "markdown", "-t", "docx", "-o", str(out)],
                   input=text, text=True, check=True)
    print("wrote", out)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "docx":
    build_docx(HERE.parent / "review" / "msri_preprint_for_review.docx")
