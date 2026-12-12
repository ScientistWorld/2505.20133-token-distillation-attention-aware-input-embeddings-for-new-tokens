"""Extract title + abstract text from PubMed baseline XML files (stdlib only)."""
from __future__ import annotations

import gzip
import html
import json
import re
import sys
from pathlib import Path

TITLE = re.compile(r"<ArticleTitle>(.*?)</ArticleTitle>")
ABSTRACT = re.compile(r"<AbstractText[^>]*>(.*?)</AbstractText>")
PMID = re.compile(r'<PMID Version="\d+">(\d+)</PMID>')
TAG = re.compile(r"<[^>]+>")


def clean(text: str) -> str:
    return " ".join(html.unescape(TAG.sub("", text)).split())


def main() -> None:
    src = Path(sys.argv[1])
    out = Path(sys.argv[2])
    n = 0
    with out.open("w", encoding="utf-8") as f:
        for path in sorted(src.glob("pubmed26n*.xml.gz")):
            pmid, title, parts, in_article = None, "", [], False
            with gzip.open(path, "rt", encoding="utf-8") as g:
                for line in g:
                    if "<PubmedArticle>" in line:
                        pmid, title, parts, in_article = None, "", [], True
                    elif in_article and pmid is None and "<PMID" in line:
                        m = PMID.search(line)
                        pmid = m.group(1) if m else None
                    elif "<ArticleTitle>" in line:
                        m = TITLE.search(line)
                        title = clean(m.group(1)) if m else ""
                    elif "<AbstractText" in line:
                        m = ABSTRACT.search(line)
                        if m:
                            parts.append(clean(m.group(1)))
                    elif "</PubmedArticle>" in line:
                        in_article = False
                        if parts:
                            text = (title + " " + " ".join(parts)).strip()
                            f.write(json.dumps({"id": f"pmid{pmid}", "text": text}, ensure_ascii=False) + "\n")
                            n += 1
            print(f"{path.name}: total {n}", flush=True)


if __name__ == "__main__":
    main()
