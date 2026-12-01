# Paper build. Every number in the paper is a macro from paper/generated/,
# built by scripts/build_paper_*.py from the committed results in results/pilot.
# Nothing is typed into the prose.

PY      := uv run python
TEX     := tectonic -X compile
PAPERS  := paper/tmlr/main.tex

.PHONY: all numbers tmlr appendix paper test clean

all: numbers paper

numbers: tmlr appendix
	$(PY) scripts/build_paper_numbers.py

# numbers_tmlr.tex, the tables and the figures. Needs the `paper` extra.
tmlr:
	$(PY) scripts/build_paper_tmlr.py

# Prompts, phrasings, parsing rules and the item list, read from the files the
# run used.
appendix:
	$(PY) scripts/build_paper_appendix.py

# tectonic ignores TEXINPUTS, so the style files go on its search path
# explicitly. SOURCE_DATE_EPOCH fixes the PDF's timestamps to the last commit,
# so two builds at the same commit are byte-identical.
TEXFLAGS := -Z search-path=paper/shared -Z search-path=paper/generated \
            -Z search-path=paper/figures --keep-intermediates --synctex

paper: numbers
	SOURCE_DATE_EPOCH=$$(git log -1 --format=%ct) $(TEX) $(TEXFLAGS) $(PAPERS)

test:
	uv run pytest -q

clean:
	rm -f paper/tmlr/main.pdf paper/tmlr/main.aux paper/tmlr/main.bbl \
	      paper/tmlr/main.blg paper/tmlr/main.log paper/tmlr/main.out \
	      paper/tmlr/main.synctex.gz paper/tmlr/main.fdb_latexmk
