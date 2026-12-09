#!/bin/sh
# Builds main.tex once, so every cross reference resolves, then splits it into the two files
# IEEE asks for: the paper through its references, and the supplementary material.
set -e
latexmk -pdf -interaction=nonstopmode main.tex
last=$(python3 -c "
import pypdfium2 as p
d=p.PdfDocument('main.pdf')
print(next(i for i in range(len(d)) if 'Supplementary Material for' in d[i].get_textpage().get_text_range()[:400]))")
qpdf main.pdf --pages . 1-$last -- submission_main.pdf
qpdf main.pdf --pages . $((last+1))-z -- submission_supplement.pdf
echo "main: $last pages; supplement: $(qpdf --show-npages submission_supplement.pdf) pages"
